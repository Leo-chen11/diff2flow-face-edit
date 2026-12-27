"""Frozen G1, Full vs per-face norm-matched Uniform. No training or checkpoint writes.

python -u -m scripts.g1_uniform --checkpoint_dir output/SDFlow/g1_layer_gate --step 100000
python -m scripts.g1_uniform --self-test

One forward/reverse edit per request. Full goes through the original evaluator.
A read-only gate hook captures the same raw flow displacement for Uniform.
The paired observations, curve estimates and intervals go into results.zip.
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

ATTRS = {15: 'Eyeglasses', 20: 'Male', 39: 'Young', 31: 'Smiling', 5: 'Bangs'}
SCALES = (.2, .4, .6, .8, 1., 1.25, 1.5)
METHODS = ('full', 'uniform')
METRICS = ('r50_pct', 'r18_pct', 'arc_recon', 'drift39_pp', 'earring_pp', 'lip_a', 'overred_pct')
TARGETS = ((0, 90.), (1, 80.))
SEED = 1


def norm(x):
    # Accumulate all 9216 terms in FP64, including the independent norm audit.
    return x.double().flatten(1).norm(dim=1)


def uniform_delta(raw, weights):
    """Scalar per face, attribute and strength, computed before the final W+ cap."""
    if raw.shape[1:] != (18, 512) or weights.shape != raw.shape[:2] + (1,):
        raise ValueError('Expected [B,18,512] displacement and [B,18,1] weights')
    length = norm(raw)
    scalar = norm(raw * weights) / torch.where(length > 0, length, torch.ones_like(length))
    return raw * scalar.to(raw.dtype)[:, None, None]


def paired_edit(E, prior, conditioner, G, id_net, img, w, a, h, li, g, scale, direction):
    saved = []

    def capture(module, inputs, weights):
        saved.append((inputs[1], weights))

    handle = prior.layer_gate.register_forward_hook(capture)
    try:
        torch.manual_seed(SEED)
        full = E.edit_single_attribute(prior, conditioner, G, id_net, img, w, a, h, li, scale,
                                       direction_bank=None, attr_global_idx=g, direction=direction)
    finally:
        handle.remove()
    if len(saved) != 1:
        raise RuntimeError(f'Expected one G1 gate call, got {len(saved)}')
    raw, gate = saved[0]
    df, du = raw * gate, uniform_delta(raw, gate)
    cap = E._FINAL_DELTA_MAX_NORM
    cf, cu = E.cap_delta_norm(df, cap), E.cap_delta_norm(du, cap)
    audit = torch.stack([norm(df), norm(du), norm(cf), norm(cu), norm(cf - cu)], dim=1)
    uniform = G([w + cu], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
    return full, uniform, audit


def check_norms(audit):
    if not np.isfinite(audit).all():
        raise RuntimeError('Non-finite displacement')
    for i in (0, 2):
        if not np.allclose(audit[..., i], audit[..., i + 1], rtol=1e-5, atol=1e-6):
            raise RuntimeError(f'Norm matching failed at column {i}')


@torch.no_grad()
def collect(args, E):
    import torchvision.transforms as T
    from torch.utils.data import DataLoader, Subset
    from common.face_parser import FaceParser
    from models.arcface import ArcFaceJudge
    from models.dataset import SDFlowDataset
    from scripts.editing_curves import parse_seg
    from scripts.shortcut_budget_audit import region
    from scripts.shortcut_guard import lab

    E._RESIZE_MODE = args.eval_resize
    prior, cond, G, id_net, _, _, bank = E.load_models(args)
    if bank is not None or getattr(prior, 'layer_gate', None) is None:
        raise ValueError('Expected a trained G1 prior without a direction bank')
    r50 = E.AttributeClassifier(backbone='r50')
    r50.load_state_dict(E.load_network(args.independent_attr_weights))
    r50.cuda().eval()
    r18 = E.CelebAAttrClassifierJudge(args.celeba_attr_judge_weights, 'cuda')
    arc = ArcFaceJudge(args.arcface_weights)
    parser = FaceParser(weights_path=args.face_parser_weights).cuda().eval()
    tf = T.Compose([T.ToTensor(), T.Resize((args.img_size, args.img_size)), T.Normalize(mean=.5, std=.5)])
    ds = SDFlowDataset(index_file=args.index_file, image_root=args.image_root, latents_file=args.latent_file,
                       preds_file=args.preds_file, train=False, transform=tf)
    n = args.num_samples
    files = [str(f) for f in ds.image_list[:n]]
    if len(set(files)) != n:
        raise ValueError('Incomplete or duplicated development face list')
    loader = DataLoader(Subset(ds, range(n)), batch_size=args.batch, num_workers=args.workers, shuffle=False)

    def small(x):
        return E.resize_for_judge(x, (256, 256))

    def scores(x):
        return torch.stack((r50(x)[0][:, :40].sigmoid(), r18.scores(x)[:, :40]), dim=1)

    def redness(x):
        seg = parse_seg(parser, x)[:, 0]
        return region(lab(x), (seg == 12) | (seg == 13))[0][:, 1]

    pieces = []
    done = 0
    for img, w, _ in loader:
        img, w = img.cuda(), w.cuda()
        _, h, a = cond.make_condition(img, w, id_net)
        src = small(G([w], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1))
        s, id0, lip0 = scores(src), arc.extract(src), redness(src)
        both = s[:, :, list(ATTRS)]
        direction = 1 - 2 * (both[:, 0] > .5).float()
        valid = (both > .65).all(1) | (both < .35).all(1)
        observations, audits = [], []
        for li, g in enumerate(ATTRS):
            d = direction[:, li]
            for scale in SCALES:
                full, uniform, audit = paired_edit(E, prior, cond, G, id_net, img, w, a, h, li, g, scale, d)
                audits.append(audit)
                for face in (full, uniform):
                    x = small(face)
                    p = scores(x)
                    ok = ((p[:, :, g] - .5) * d[:, None] > 0).float() * 100
                    change = (p - s).mean(1) * 100
                    drift = (change.abs().sum(1) - change[:, g].abs()) / 39
                    sim = (arc.extract(x) * id0).sum(1)
                    lip = redness(x) if g == 20 else torch.full_like(sim, float('nan'))
                    observations.append(torch.stack([ok[:, 0], ok[:, 1], sim, drift, change[:, 34], lip], 1))
                del full, uniform, face
        def grid(parts):
            return torch.stack(parts, 1).reshape(len(w), len(ATTRS), len(SCALES), -1)
        part = dict(valid=valid, direction=direction, lip0=lip0, source=s, norms=grid(audits),
                    obs=grid(observations).reshape(len(w), len(ATTRS), len(SCALES), 2, 6))
        part = {k: v.cpu().numpy() for k, v in part.items()}
        check_norms(part['norms'])
        if not np.isfinite(part['obs'][..., :5]).all() or not np.isfinite(part['source']).all():
            raise RuntimeError('Non-finite evaluation score')
        pieces.append(part)
        done += len(w)
        print(f'[G1 pair] {done}/{n}', flush=True)
    data = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    data['face_id'] = np.asarray([hashlib.sha256(f.encode()).hexdigest() for f in files])
    return data


def at_target(curves, judge, target):
    """[replicate,scale,method,metric]. First crossing, linear interpolation, no extrapolation."""
    acc = curves[..., judge]
    hit = acc >= target - 1e-10
    j = hit.argmax(axis=1)
    i = np.maximum(j - 1, 0)
    r, m = np.indices(j.shape)
    left, right = curves[r, i, m], curves[r, j, m]
    gap = right[..., judge] - left[..., judge]
    alpha = np.divide(target - left[..., judge], gap, out=np.zeros_like(gap), where=gap != 0)
    result = left + np.clip(alpha, 0., 1.)[..., None] * (right - left)
    result[~hit.any(axis=1) | (acc[:, 0] > target + 1e-10)] = np.nan
    return result


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: (round(float(v), 7) if np.isfinite(v) else '') if isinstance(v, (float, np.floating))
                        else v for k, v in row.items()})


def report(data, out, boot=5000):
    n = len(data['valid'])
    rng = np.random.default_rng(SEED)
    counts = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=boot)])
    summary, curves = [], []
    macro = {t: [] for t in TARGETS}
    male = list(ATTRS).index(20)
    ref = data['valid'][:, male] & (data['direction'][:, male] == 1)
    ref_lips = data['lip0'][ref & np.isfinite(data['lip0'])]
    p95 = float(np.percentile(ref_lips, 95)) if len(ref_lips) else np.nan

    def record(name, size, key, paired, labels):
        for k, label in enumerate(labels):
            full, uniform = paired[0, :, k]
            diff = paired[:, 0, k] - paired[:, 1, k]
            good = diff[1:][np.isfinite(diff[1:])]
            ci = (np.nan, np.nan)
            if len(good) >= .95 * boot and np.isfinite(diff[0]):
                ci = np.percentile(good, [2.5, 97.5])
            summary.append(dict(group=name, n=size, matched=METRICS[key[0]], target=key[1], metric=label,
                                full=full, uniform=uniform, full_minus_uniform=diff[0], ci_low=ci[0], ci_high=ci[1],
                                valid_pairs=len(good), boot=boot))

    for li, (g, name) in enumerate(ATTRS.items()):
        keep = data['valid'][:, li]
        groups = [(name, keep, False)]
        if g == 20:
            groups.append(('Male_remove', keep & (data['direction'][:, li] == -1), True))
        for group, mask, special in groups:
            x = data['obs'][mask, li].astype(np.float64)
            labels = list(METRICS[:4])
            if special:
                labels.append(METRICS[4])
                # Keep ArcFace and both judges on exactly the original consensus group.
                # If parsing failed, leave the lip metrics blank instead of counting NaN as normal.
                if np.isfinite(p95) and np.isfinite(x[..., 5]).all():
                    labels.extend(METRICS[5:])
                    x = np.concatenate((x, (x[..., 5:] > p95) * 100.), axis=3)
            x = x[..., :len(labels)]
            w = counts[:, mask]
            totals = w.sum(axis=1, keepdims=True)
            avg = w @ x.reshape(len(x), int(np.prod(x.shape[1:]))) / np.where(totals > 0, totals, np.nan)
            avg = avg.reshape((len(counts),) + x.shape[1:])
            for j, scale in enumerate(SCALES):
                for m, method in enumerate(METHODS):
                    row = dict(group=group, n=len(x), scale=scale, method=method)
                    row.update(dict.fromkeys(METRICS, np.nan))
                    row.update(zip(labels, avg[0, j, m]))
                    curves.append(row)
            scales = np.broadcast_to(np.asarray(SCALES)[None, :, None, None], avg.shape[:-1] + (1,))
            with_scale = np.concatenate((avg, scales), axis=-1)
            for key in TARGETS:
                at = at_target(with_scale, *key)
                record(group, len(x), key, at, labels + ['strength'])
                if not special:
                    macro[key].append(at[..., :4])
    for key, values in macro.items():
        record('Macro5', n, key, np.mean(values, axis=0), METRICS[:4])
    write_csv(out / 'summary.csv', summary)
    write_csv(out / 'curves.csv', curves)
    norms = data['norms']
    rm = data['valid'][:, male] & (data['direction'][:, male] == -1)
    audit = dict(max_error_before_cap=float(np.abs(norms[..., 0]-norms[..., 1]).max()),
                 max_error_after_cap=float(np.abs(norms[..., 2]-norms[..., 3]).max()),
                 mean_vector_difference=float(norms[..., 4].mean()), lip_ref_n=len(ref_lips),
                 lip_p95=p95 if np.isfinite(p95) else None,
                 missing_lip_readings=int((~np.isfinite(data['obs'][rm, male, :, :, 5])).sum()))
    for row in summary:
        if row['group'] == 'Macro5' and row['metric'] in ('arc_recon', 'drift39_pp'):
            print(f"{row['matched']}={row['target']} {row['metric']} Full={row['full']:.6f} "
                  f"Uniform={row['uniform']:.6f} diff={row['full_minus_uniform']:+.6f} "
                  f"95% CI [{row['ci_low']:.6f}, {row['ci_high']:.6f}]")
    return audit


def self_test():
    raw = torch.zeros(3, 18, 512)
    raw[1, :2, 0] = torch.tensor([3., 4.])
    raw[2] = 1.
    gate = torch.full((3, 18, 1), .5)
    gate[1, 0, 0], gate[1, 1, 0] = 0., 1.
    u = uniform_delta(raw, gate)
    torch.testing.assert_close(u[0], raw[0])
    torch.testing.assert_close(u[1], raw[1] * .8)
    torch.testing.assert_close(u[2], raw[2] * .5)
    torch.testing.assert_close(norm(raw * gate), norm(u))
    example = np.array([[[[70., .94], [70., .94]], [[90., .82], [75., .90]]]])
    point = at_target(example, 0, 80.)
    np.testing.assert_allclose(point[0, 0], [80., .88])
    assert np.isnan(point[0, 1]).all()
    print('PASS: zero, per-face weighted norm, constant gate, interpolation and unreachable target')


def main():
    if sys.argv[1:] == ['--self-test']:
        return self_test()
    import evaluation.evaluate_sdflow as E
    from scripts.phase1_5 import reserve_output
    p = E.build_parser()
    p.set_defaults(step=100000, num_samples=500, batch=4, independent_attr_weights='./data/r50_celebahq_eval.pth',
                   independent_attr_backbone='r50', eval_resize='nearest')
    p.add_argument('--arcface_weights', default='./data/model_ir_se50.pth')
    p.add_argument('--workers', type=int, default=2)
    args = E.apply_run_config(p.parse_args())
    if list(map(int, args.attribute_index)) != list(ATTRS) or args.direction_bank_path:
        p.error('Expected G1 config with [15,20,39,31,5] and no bank')
    if args.preserve_boundaries or args.id_project_gamma > 0 or args.no_train_caps:
        p.error('Use the original cap, without preservation or ID projection')
    if args.independent_attr_backbone != 'r50' or args.sample_offset or not 1 <= args.num_samples <= 500:
        p.error('Expected R50, offset 0 and 1 to 500 development faces')
    if args.batch < 1 or args.workers < 0:
        p.error('Expected a positive batch and non-negative worker count')
    hashes = {}
    for name in ('prior', 'conditioner'):
        path = Path(E._ckpt_path(args.checkpoint_dir, name, args.step))
        if not path.is_file():
            p.error(f'Missing checkpoint: {path}')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        hashes[name] = digest.hexdigest()
    if not torch.cuda.is_available():
        p.error('GPU evaluation requires CUDA')
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    out = reserve_output(Path(args.checkpoint_dir) / f'g1_uniform_s{args.step}')
    print('Output:', out, flush=True)
    data = collect(args, E)
    np.savez_compressed(out / 'paired.npz', **data)
    audit = report(data, out)
    meta = dict(checkpoint_dir=str(args.checkpoint_dir), step=args.step, checkpoint_sha256=hashes,
                samples=args.num_samples, batch=args.batch, seed=SEED, attrs=list(ATTRS), scales=SCALES,
                eval_resize=args.eval_resize, cap=E._FINAL_DELTA_MAX_NORM, direction='R50 on reconstruction, toward opposite endpoint',
                clamp_target=bool(args.clamp_edit_target),
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), methods=METHODS,
                judges=[args.independent_attr_weights, args.celeba_attr_judge_weights],
                arcface=args.arcface_weights, parser=args.face_parser_weights, **audit,
                obs_axes=['face', 'attribute', 'scale', 'method', 'metric'], obs_metrics=METRICS[:6],
                norm_columns=['full_raw_gated', 'uniform_raw_gated', 'full_capped', 'uniform_capped', 'gap_capped'],
                notes=['Same raw flow and per-face Frobenius length before and after cap.',
                       'ArcFace versus reconstruction. Drift is mean absolute change of the mean judge score over 39 non-target attributes.',
                       'Macro5 averages five pooled attribute groups equally. Male_remove is separate.',
                       'First crossing on mean success curves. Blank means unavailable, no extrapolation.',
                       'Paired face bootstrap re-matches strengths. CI requires >=95% paired coverage. Lip P95 fixed from reference reconstructions.'])
    (out / 'run.json').write_text(json.dumps(meta, indent=2, allow_nan=False, default=str), encoding='utf8')
    with zipfile.ZipFile(out / 'results.zip', 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for f in ('summary.csv', 'curves.csv', 'paired.npz', 'run.json'):
            z.write(out / f, f)
    print('Upload:', out / 'results.zip', flush=True)


if __name__ == '__main__':
    main()
