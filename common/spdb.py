"""SPDB candidates, leakage-free selector features and offline supervision."""
from dataclasses import dataclass
import inspect

import torch
import torch.nn.functional as F

from common.spdb_geometry import GROUPS, perturb


def load_local(path):
    # PyTorch 1.11 lacks weights_only. Use only trusted local artifacts.
    kwargs = {'weights_only': True} if 'weights_only' in inspect.signature(torch.load).parameters else {}
    return torch.load(path, map_location='cpu', **kwargs)


def candidates(bank, flow, a, k, sign, scale, angle):
    """Make all group proposals BEFORE any scoring. Only source-side data here."""
    direction, slots = bank.route(a, k, sign)
    plus, minus, cosine, active = perturb(flow, direction, angle)
    b = len(a)
    attr = F.one_hot(torch.full((b,), k, device=a.device), a.size(1)).float()
    fractions = torch.stack([active[:, i:j].float().mean(1) for i, j in GROUPS], 1)
    context = torch.cat((a, attr, sign[:, None], a.new_full((b, 1), scale),
                         flow.norm(dim=-1), cosine), dim=1)
    group_ids = torch.eye(len(GROUPS), device=a.device)
    features = torch.cat((context[:, None].expand(-1, len(GROUPS), -1),
                          group_ids.expand(b, -1, -1), fractions[:, :, None]), dim=-1)
    return plus, minus, slots, features, fractions > 0


def splice(flow, rotated, choice):
    """One group per request, or -1 for a bitwise unchanged baseline."""
    if (choice.shape != (len(flow),) or choice.dtype != torch.long
            or ((choice < -1) | (choice >= len(GROUPS))).any()):
        raise ValueError('Invalid SPDB group')
    result = flow.clone()
    for g, (lo, hi) in enumerate(GROUPS):
        take = choice == g
        result[take, lo:hi] = rotated[take, lo:hi]
    return result


@dataclass
class Reading:
    # logits are [B, teachers, attrs], id features [B, embedding]
    logits: torch.Tensor
    identity: torch.Tensor

    def __post_init__(self):
        if (not torch.isfinite(self.logits).all() or not torch.isfinite(self.identity).all()
                or (self.identity.norm(dim=1) < 1e-8).any()):
            raise ValueError('Non-finite teacher response or invalid identity embedding')


def metrics(src, edit, k, sign):
    """Per-teacher signed steps in logit space, not probability or latent distance."""
    z0, z = src.logits[:, :, k], edit.logits[:, :, k]
    other = [i for i in range(src.logits.size(2)) if i != k]
    diff = edit.logits[:, :, other].sigmoid() - src.logits[:, :, other].sigmoid()
    return dict(progress=sign[:, None] * (z - z0),
                source_ok=(sign[:, None] * z0 < 0).all(1),
                target_ok=(sign[:, None] * z > 0).all(1),
                identity=F.cosine_similarity(src.identity, edit.identity),
                drift=diff.abs().mean((1, 2)))


def compare(base, pos, neg, valid, tolerance, id_margin, drift_tol):
    """Label a group only if it beats BOTH controls with comparable target responses."""
    p = base['progress']
    gap = torch.maximum((pos['progress'] - p).abs(), (neg['progress'] - p).abs())
    gain = pos['identity'] - base['identity']
    mirror_gain = pos['identity'] - neg['identity']
    # Exclusive first-failure reason. Keep raw values even for rejected proposals.
    checks = [
        ('no_geometry', valid),
        ('source_disagreement', base['source_ok']),
        ('b0_failed', base['target_ok']),
        ('plus_failed', pos['target_ok']),
        ('minus_failed', neg['target_ok']),
        ('progress_gap', (gap <= tolerance).all(1)),
        ('id_vs_b0', gain > id_margin),
        ('id_vs_mirror', mirror_gain > id_margin),
        ('drift', pos['drift'] <= base['drift'] + drift_tol),
    ]
    passed = torch.stack([ok for _, ok in checks], dim=1)
    reasons = [name for name, _ in checks] + ['accept']
    first = passed.long().cumprod(1).sum(1).tolist()
    return dict(accept=passed.all(1), reason=[reasons[i] for i in first],
                gain=gain, mirror_gain=mirror_gain, gap=gap.amax(1))


def oracle(labels, gains):
    """Optimistic gain, counting every abstention as zero, once per request."""
    best, group = gains.masked_fill(~labels, -torch.inf).max(1)
    use = labels.any(1)
    return group.masked_fill(~use, -1), best.masked_fill(~use, 0)
