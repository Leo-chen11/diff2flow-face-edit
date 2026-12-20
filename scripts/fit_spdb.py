"""Fit an optional selector on a completed training-split SPDB audit (CPU only)."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from common.spdb import load_local as _load


def _split(faces, seed):
    """Hold out 20% (rounded up) of unique training image indices for calibration."""
    ids = faces.unique(sorted=True)
    order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed))
    return torch.isin(faces, ids[order[:(len(ids) + 4) // 5]])


def _check_inputs(x, valid):
    if (x.ndim != 3 or x.size(1) != 3 or x.size(2) == 0 or not x.is_floating_point()
            or valid.shape != x.shape[:2] or valid.dtype != torch.bool):
        raise ValueError('Expected float features [N,3,F] and bool valid [N,3]')


def _network(width):
    return nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, 1))


def _top(net, x, valid, mean, std):
    scores = net((x - mean) / std).squeeze(-1).sigmoid()
    scores = scores.masked_fill(~valid | ~scores.isfinite(), -1.)
    return scores.max(dim=1)


def _calibrate(scores, groups, labels, gain, min_selected, min_precision):
    """Choose maximum empirical coverage; include all ties at the boundary."""
    idx = torch.arange(len(scores))
    order = scores.argsort(descending=True)
    ordered = scores[order]
    hits = labels[idx, groups][order].long().cumsum(0)
    total_gain = gain[idx, groups][order].double().cumsum(0)
    n = idx + 1
    boundary = ordered != torch.cat((ordered[1:], ordered.new_tensor([-2.])))
    eligible = (boundary & (ordered >= 0) & (n >= min_selected)
                & (hits.double() / n >= min_precision) & (total_gain > 0))
    if not eligible.any():
        return dict(threshold=None, selected=0, reason='No eligible calibration threshold')
    i = eligible.nonzero()[-1].item()
    return dict(threshold=ordered[i].item(), selected=i + 1,
                precision=hits[i].item() / (i + 1), mean_gain=total_gain[i].item() / (i + 1))


def fit(audit_dir, seed=1, epochs=100, min_selected=20, min_precision=0.8):
    if epochs < 1 or min_selected < 1 or not 0 < min_precision <= 1:
        raise ValueError('Need positive epochs, min_selected and min_precision in (0,1]')
    root = Path(audit_dir)
    dest = root / 'selector.pt'
    if dest.exists():
        raise FileExistsError(dest)
    run = json.loads((root / 'run.json').read_text())
    if (run.get('split') != 'train' or run.get('complete') is not True
            or not isinstance(run.get('signature'), dict)):
        raise ValueError('Expected a complete training audit with a signature')
    data = _load(root / 'samples.pt')
    x, valid, labels, gain, faces = (data[k] for k in ('features', 'valid', 'labels', 'gain', 'faces'))
    _check_inputs(x, valid)
    if (faces.shape != (len(x),) or faces.dtype != torch.long or (faces < 0).any()
            or labels.shape != valid.shape or labels.dtype != torch.bool
            or gain.shape != valid.shape or not gain.is_floating_point()):
        raise ValueError('Expected long faces [N], bool labels and float gain [N,3]')
    x = x.float()
    if not x[valid].isfinite().all() or not gain[valid].isfinite().all():
        raise ValueError('Nonfinite features or gain on valid candidates')

    cal = _split(faces, seed)
    mask = valid & ~cal[:, None]
    train_x, train_y = x[mask], labels[mask].float()
    summary = dict(seed=seed, epochs=epochs, min_selected=min_selected, min_precision=min_precision,
                   fit_faces=faces[~cal].unique().numel(), calibration_faces=faces[cal].unique().numel(),
                   fit_candidates=len(train_y), calibration_requests=int(cal.sum()))
    payload = dict(version=1, signature=run['signature'], width=x.size(-1), summary=summary)
    if len(train_y.unique()) < 2 or int(valid[cal].any(1).sum()) < min_selected:
        summary.update(threshold=None, selected=0, reason='Insufficient fit classes or calibration requests')
    else:
        mean = train_x.mean(0)
        std = train_x.std(0, unbiased=False).clamp_min(1e-6)
        train_x = (train_x - mean) / std
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            net = _network(x.size(-1))
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(epochs):
            loss = nn.functional.binary_cross_entropy_with_logits(net(train_x).squeeze(-1), train_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            scores, groups = _top(net.eval(), x[cal], valid[cal], mean, std)
            summary.update(_calibrate(scores, groups, labels[cal], gain[cal], min_selected, min_precision))
        payload.update(state=net.state_dict(), mean=mean, std=std)
    with dest.open('xb') as f:
        torch.save(payload, f)
    return summary


class Selector:
    def __init__(self, payload, device):
        self.device = device
        self.width = payload['width']
        self.summary = payload['summary']
        self.threshold = self.summary['threshold']
        if self.threshold is not None:
            with torch.random.fork_rng(devices=[]):
                net = _network(self.width)
            net.load_state_dict(payload['state'])
            self.net = net.to(device).eval()
            self.mean, self.std = payload['mean'].to(device), payload['std'].to(device)

    @torch.no_grad()
    def choose(self, features, valid):
        """Return group index (-1 keeps B0) and top model score, not a probability guarantee."""
        _check_inputs(features, valid)
        if features.size(-1) != self.width:
            raise ValueError('Feature width differs from the training audit')
        if self.threshold is None:
            return (torch.full((len(features),), -1, dtype=torch.long, device=self.device),
                    torch.zeros(len(features), device=self.device))
        scores, groups = _top(self.net, features.to(self.device, dtype=torch.float32),
                              valid.to(self.device), self.mean, self.std)
        return groups.masked_fill(scores < self.threshold, -1), scores.clamp_min(0.)


def load_selector(path, signature, device):
    payload = _load(path)
    if payload.get('version') != 1 or payload.get('signature') != json.loads(json.dumps(signature)):
        raise ValueError('Selector version or audit signature mismatch')
    return Selector(payload, device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit_dir', type=Path, required=True)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--min_selected', type=int, default=20, help='Minimum selected calibration requests')
    p.add_argument('--min_precision', type=float, default=0.8, help='Minimum empirical calibration precision')
    torch.set_num_threads(1)
    print(json.dumps(fit(**vars(p.parse_args())), indent=2))


if __name__ == '__main__':
    main()
