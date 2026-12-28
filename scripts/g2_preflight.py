"""G2 feasibility, not G2 training. Frozen G1, split=0 only, no evaluation judges.

python -m scripts.g2_preflight --self-test
python -u -m scripts.g2_preflight --checkpoint_dir output/SDFlow/g1_layer_gate --step 100000

Predict whether the *lower* edit would already give target-side r34 > .99.
The small ridge probe is cross-fitted by source image, never exported as a head.
Geometry control: can a higher-strength W+ edit rescaled to the true lower
edit length reproduce a lower-strength flow solve? No rescaling at deployment
is assumed. Train-only features and targets remain in a local cache.
"""
import csv
import hashlib
import json
import os
import random
import sys
import zipfile
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
import torch.nn.functional as F

ATTRS = {15: 'Eyeglasses', 20: 'Male', 39: 'Young', 31: 'Smiling', 5: 'Bangs'}
SCALES = (.6, .8, 1.)
THRESHOLD = .99
SEED = 1


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def sample(train, n):
    if not 1 <= n <= len(train):
        raise ValueError(f'Need 1..{len(train)} training images')
    # Invariant to CSV row order; no ranking by labels or ease of editing.
    return sorted(range(len(train)), key=lambda i: hashlib.sha256(
        f'g2/{SEED}/{train[i]}'.encode()).digest())[:n]


def auc(y, score):
    """Mann-Whitney AUC with exact half-credit for ties."""
    neg = np.sort(score[~y])
    if not y.any() or not len(neg):
        return None
    a = np.searchsorted(neg, score[y], side='left')
    b = np.searchsorted(neg, score[y], side='right')
    return float(np.mean(a + b) / (2 * len(neg)))


def crossfit(x, y, fold):
    """Fixed ridge pilot. Statistics, intercept and weights fit on other folds only."""
    pred = np.full(len(y), np.nan)
    for f in np.unique(fold):
        test = fold == f
        fit = ~test
        if fit.sum() < 5 or len(np.unique(y[fit])) != 2:
            return None
        mu = x[fit].mean(0)
        std = x[fit].std(0).clip(min=1e-6)
        z = (x - mu) / std
        rate = y[fit].mean()
        design = z[fit]
        beta = np.linalg.solve(design.T @ design + np.eye(x.shape[1]) * (0.1 * fit.sum()),
                               design.T @ (y[fit] - rate))
        pred[test] = rate + z[test] @ beta
    return pred


def average(a):
    return float(np.mean(a)) if len(a) else None


def write_rows(path, rows):
    with path.open('w', newline='', encoding='utf8') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarise(data, out):
    # Feature set available before any flow calls. No edited image, gate or teacher logits.
    x = np.concatenate((data['condition'], data['w_summary']), 1).astype(np.float64)
    rows = []
    for i, name in enumerate(ATTRS.values()):
        for d in (1, -1):
            mask = data['direction'][:, i] == d
            for j, low in enumerate(SCALES[:-1]):
                q = data['q'][mask, i]
                sim = data['facenet'][mask, i]
                hit = q[:, j] > THRESHOLD
                n = len(hit)
                fold = data['fold'][mask]
                # Compare against the source condition alone on the same folds.
                eligible = min(int(hit.sum()), int((~hit).sum())) >= 5 and len(np.unique(fold)) == 5
                pred = crossfit(x[mask], hit, fold) if eligible else None
                src = crossfit(x[mask, i:i+1], hit, fold) if eligible else None
                chosen = pred >= .5 if pred is not None else None
                diff = sim[:, j] - sim[:, j+1]
                cosine = data['cosine'][mask, i, j]
                valid = data['nonzero'][mask, i, j]
                radial = data['radial_q'][mask, i, j]
                rows.append(dict(attribute=name, direction='add' if d == 1 else 'remove',
                    low=low, high=SCALES[j+1], n=n, teacher_lower_count=int(hit.sum()),
                    teacher_lower_rate=average(hit), facenet_gain_on_teacher_lower=average(diff[hit]),
                    higher_q_below_lower=average(q[:, j+1] < q[:, j]),
                    source_auc=auc(hit, src) if src is not None else None,
                    probe_auc=auc(hit, pred) if pred is not None else None,
                    probe_lower_count=int(chosen.sum()) if chosen is not None else None,
                    probe_precision=average(hit[chosen]) if chosen is not None else None,
                    probe_recall=average(chosen[hit]) if chosen is not None else None,
                    probe_facenet_gain=average(chosen * diff) if chosen is not None else None,
                    probe_lost_r34=int((chosen & (q[:, j+1] > .5) & (q[:, j] <= .5)).sum())
                    if chosen is not None else None,
                    geometry_n=int(valid.sum()), cosine_mean=average(cosine[valid]),
                    cosine_p05=float(np.percentile(cosine[valid], 5)) if valid.any() else None,
                    radial_target_mae=average(np.abs(radial[valid] - q[valid, j])),
                    radial_label_disagreement=average((radial[valid] > THRESHOLD) != hit[valid]),
                    radial_facenet_mae=average(np.abs(data['radial_id'][mask, i, j][valid] - sim[valid, j]))))
    write_rows(out / 'directions.csv', rows)
    for j, low in enumerate(SCALES[:-1]):
        part = [r for r in rows if r['low'] == low]
        count = sum(r['teacher_lower_count'] for r in part)
        usable = sum(r['probe_auc'] is not None for r in part)
        print(f'{SCALES[j+1]} -> {low}: r34 lower candidates {count}/{sum(r["n"] for r in part)}, '
              f'probe evaluated in {usable}/10 directions')
    return rows


def rescale(low, high):
    a = low.double().flatten(1)
    b = high.double().flatten(1)
    na, nb = a.norm(dim=1), b.norm(dim=1)
    valid = (na > 1e-8) & (nb > 1e-8)
    scale = torch.where(valid, na / nb.clamp_min(1e-8), torch.zeros_like(nb))
    radial = high * scale.to(high.dtype)[:, None, None]
    return radial, F.cosine_similarity(a, b, dim=1), valid


def get_edit(E, prior, conditioner, G, identity, img, w, a, h, i, g, strength, direction):
    saved = []

    def capture(module, inputs, weights):
        saved.append(E.cap_delta_norm(inputs[1] * weights, E._FINAL_DELTA_MAX_NORM))

    handle = prior.layer_gate.register_forward_hook(capture)
    try:
        torch.manual_seed(SEED)
        y = E.edit_single_attribute(prior, conditioner, G, identity, img, w, a, h, i, strength,
                                    direction_bank=None, attr_global_idx=g, direction=direction)
    finally:
        handle.remove()
    if len(saved) != 1:
        raise RuntimeError('Expected one G1 gate invocation')
    return E.resize_for_judge(y, (256, 256)), saved[0]


@torch.no_grad()
def collect(args, E, train, indices):
    import torchvision.transforms as T
    from torch.utils.data import DataLoader, Subset
    from models.dataset import SDFlowDataset

    E._RESIZE_MODE = args.eval_resize
    prior, cond, G, identity, teacher, _, bank = E.load_models(args)
    if bank is not None or getattr(prior, 'layer_gate', None) is None:
        raise ValueError('Use frozen G1 with no bank')
    for model in (prior, cond, G, identity, teacher):
        model.eval()
    tf = T.Compose([T.ToTensor(), T.Resize((args.img_size, args.img_size)), T.Normalize(mean=.5, std=.5)])
    ds = SDFlowDataset(index_file=args.index_file, image_root=args.image_root, latents_file=args.latent_file,
                       preds_file=args.preds_file, train=True, transform=tf)
    if list(ds.image_list) != train:
        raise ValueError('Dataset and checked split=0 path list disagree')
    loader = DataLoader(Subset(ds, indices), batch_size=args.batch, num_workers=0, shuffle=False)

    def render(z):
        y = G([z], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        return E.resize_for_judge(y, (256, 256))

    def features(y):
        return F.normalize(identity.extract_features(y), dim=1)

    batches, done = [], 0
    for img, w, _ in loader:
        img, w = img.cuda(), w.cuda()
        _, h, a = cond.make_condition(img, w, identity)
        recon = render(w)
        src_id = features(recon)
        p = teacher(recon)[0][:, list(ATTRS)].sigmoid()
        # Training source only. No R50, R18, ArcFace or held-out decisions.
        direction = 1 - 2 * (p > .5).float()
        stats = torch.cat([w.mean(-1), w.std(-1)], dim=1)
        batch = dict(condition=a, w_summary=stats, source_r34=p, direction=direction)
        fields = {k: [] for k in ('q', 'facenet', 'length', 'cosine', 'nonzero', 'radial_q', 'radial_id')}
        for i, g in enumerate(ATTRS):
            d = direction[:, i]

            def measure(y):
                score = teacher(y)[0][:, g].sigmoid()
                return torch.where(d > 0, score, 1 - score), (features(y) * src_id).sum(1)

            last = None
            for s in SCALES:
                y, delta = get_edit(E, prior, cond, G, identity, img, w, a, h, i, g, s, d)
                q, sim = measure(y)
                fields['q'].append(q)
                fields['facenet'].append(sim)
                fields['length'].append(delta.double().flatten(1).norm(dim=1))
                if last is not None:
                    radial, cosine, good = rescale(last, delta)
                    rq, rid = measure(render(w + radial))
                    for key, value in zip(('cosine', 'nonzero', 'radial_q', 'radial_id'), (cosine, good, rq, rid)):
                        fields[key].append(value)
                last = delta
        for key, values in fields.items():
            batch[key] = torch.stack(values, 1).reshape(len(w), len(ATTRS), -1)
        part = {k: val.cpu().numpy() for k, val in batch.items()}
        if not all(np.isfinite(x).all() for x in part.values()):
            raise RuntimeError(f'Non-finite value at row {done}')
        batches.append(part)
        done += len(w)
        print(f'[G2] {done}/{len(indices)}', flush=True)
    data = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    data['fold'] = np.arange(done) % 5
    data['train_index'] = np.asarray(indices)
    return data


def self_test():
    train = [f'{i}.png' for i in range(100)]
    assert [train[i] for i in sample(train, 50)] == [train[::-1][i] for i in sample(train[::-1], 50)]
    x = np.arange(100)[:, None].astype(float)
    fold = np.arange(100) % 5
    y = x[:, 0] > 49
    p = crossfit(x, y, fold)
    flipped = y.copy()
    flipped[fold == 2] = ~flipped[fold == 2]
    np.testing.assert_array_equal(crossfit(x, flipped, fold)[fold == 2], p[fold == 2])
    assert auc(y, p) > .99 and auc(y, np.zeros(100)) == .5
    assert crossfit(x, np.ones(100), fold) is None
    a = torch.tensor([[[3., 4.]], [[0., 0.]], [[3., 4.]]])
    b = torch.tensor([[[0., 2.]], [[4., 2.]], [[0., 0.]]])
    scaled, cos, good = rescale(a, b)
    np.testing.assert_allclose(scaled.numpy(), [[[0., 5.]], [[0., 0.]], [[0., 0.]]])
    np.testing.assert_allclose(cos.numpy(), [.8, 0., 0.])
    assert good.tolist() == [True, False, False]
    print('PASS: sampling, out-of-fold isolation, AUC, sparse labels and radial control')


def main():
    if sys.argv[1:] == ['--self-test']:
        return self_test()
    from common.bank_data import read_split, manifest
    from scripts.phase1_5 import reserve_output
    import evaluation.evaluate_sdflow as E
    p = E.build_parser()
    p.set_defaults(num_samples=512, step=100000, batch=4, eval_resize='nearest')
    args = E.apply_run_config(p.parse_args())
    if (list(map(int, args.attribute_index)) != list(ATTRS) or args.direction_bank_path
            or not getattr(args, 'adaptive_layer_gate', False)):
        p.error('Expected G1 config.json with 15 20 39 31 5, adaptive_layer_gate and no bank')
    if (args.sample_offset or args.batch < 1 or args.preserve_boundaries or args.id_project_gamma
            or args.no_train_caps or args.clamp_edit_target or args.eval_resize != 'nearest'):
        p.error('Use offset 0, positive batch, original caps, nearest and no additional projections')
    train, heldout = read_split(args.index_file)
    indices = sample(train, args.num_samples)
    selected = [train[i] for i in indices]
    meta = dict(split=manifest(train, heldout), selected_sha256=manifest(selected, [])['train_sha256'],
                seed=SEED, n=len(indices), batch=args.batch, step=args.step, torch=str(torch.__version__),
                attrs=list(ATTRS), strengths=SCALES, ema=args.ema_weights, resize=args.eval_resize,
                candidate_threshold=THRESHOLD, teacher='r34 on recon and edits', identity='FaceNet vs recon',
                order='face, attribute, increasing strength. Radial controls use each adjacent pair.',
                notes=['All probe folds are inside split=0. Each image stays in one fold for every edit.',
                       'Probe inputs: five source conditions and per-layer W+ means and standard deviations.',
                       'Probe predicts lower-strength r34 target probability > .99. Blanks mean unavailable.',
                       'Radial uses the true lower edit length for diagnostics only. No deployable head is saved.',
                       'All metrics are training proxies, not independent evaluation scores.'])
    print('Train-only pilot:', meta['split'], flush=True)
    for module in ('prior', 'conditioner'):
        path = Path(E._ckpt_path(args.checkpoint_dir, module, args.step))
        if not path.is_file():
            p.error(f'Missing checkpoint: {path}')
        meta[module + '_sha256'] = digest(path)
    if not torch.cuda.is_available():
        p.error('CUDA required for the frozen G1 pilot')
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    out = reserve_output(Path(args.checkpoint_dir) / f'g2_preflight_s{args.step}_n{len(indices)}')
    print('Output:', out, flush=True)
    data = collect(args, E, train, indices)
    meta['cap'] = E._FINAL_DELTA_MAX_NORM
    np.savez_compressed(out / 'train_cache.npz', **data)
    summarise(data, out)
    (out / 'run.json').write_text(json.dumps(meta, indent=2, allow_nan=False), encoding='utf8')
    with zipfile.ZipFile(out / 'g2_report.zip', 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for name in ('run.json', 'directions.csv'):
            z.write(out / name, name)
    print('Upload:', out / 'g2_report.zip', flush=True)


if __name__ == '__main__':
    main()
