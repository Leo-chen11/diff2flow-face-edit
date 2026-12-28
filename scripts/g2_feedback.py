"""Dev-only G2. One G1 edit (one encode/decode pair) per face/attribute.
Run: python -u -m scripts.g2_feedback --checkpoint_dir output/SDFlow/g1_layer_gate
For paired evaluation we render all three candidates. This is not a latency benchmark.
"""
import csv
import hashlib
import json
import os
import random
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from scripts.g2_preflight import ATTRS, SEED, THRESHOLD, digest, get_edit

# Fixed offline calibration. Each row is [add, remove], each pair approximates
# [0.6, 0.8] using only the 1.0 gated and capped displacement at inference.
# Source: G1 s100000, g2_preflight --num_samples 512, split=0, seed 1.
CACHE_SHA = "edb874c564abab6cdda0f264cde458df2713772f24aaa2bf65e42a16bb339b09"
FIT_HASHES = {"prior": "2e477123f7563efc56b072dfb1d5cf8d56ca792ea8d084057466e3bfe3bab13a",
              "conditioner": "078769ccffb474b9a6115729fc326dd3f2ad6657703bba8dee6765e47a663cee"}
RADII = np.array([
    [[.62813925, .81983426], [.60967101, .80675959]],
    [[.66806394, .84833252], [.67694365, .85576642]],
    [[.67871256, .85463833], [.67137472, .85058119]],
    [[.60472378, .80372048], [.61355690, .80908606]],
    [[.62689359, .81835157], [.60705233, .80529891]],
])
METRICS = ['q34', 'r50', 'r18', 'arc_recon', 'drift39_pp', 'earring_pp', 'lip_a']
LEVELS = ['radial06', 'radial08', 'G1']
POLICIES = {'pair_08_06': (0, 1), 'pair_10_08': (1, 2), 'cascade': (0, 1, 2)}


def calibration(cache):
    table = []
    for i in range(len(ATTRS)):
        rows = []
        for d in (1, -1):
            lengths = cache['length'][cache['direction'][:, i] == d, i]
            rows.append(np.median(lengths[:, :2] / lengths[:, 2:], axis=0))
        table.append(rows)
    return np.round(table, 8)


def choose(q, levels):
    """q contains only R34 target-side confidence. Final candidate is unconditional."""
    selected = np.full(q.shape[:-1], levels[-1], dtype=np.int64)
    for level in reversed(levels[:-1]):
        selected[q[..., level] > THRESHOLD] = level
    return selected


def target(p, direction):
    return torch.where(direction > 0, p, 1 - p)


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
    prior, cond, G, identity, teacher, _, bank = E.load_models(args)
    if bank is not None or getattr(prior, 'layer_gate', None) is None:
        raise ValueError('Expected G1 layer gate without a direction bank')
    for model in (prior, cond, G, identity, teacher):
        model.eval()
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
        raise ValueError('Missing or duplicate development faces')
    loader = DataLoader(Subset(ds, range(n)), batch_size=args.batch, num_workers=0, shuffle=False)

    def render(w):
        y = G([w], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        return E.resize_for_judge(y, (256, 256))

    def scores(x):
        return torch.stack((r50(x)[0][:, :40].sigmoid(), r18.scores(x)[:, :40]), dim=1)

    def redness(x):
        seg = parse_seg(parser, x)[:, 0]
        return region(lab(x), (seg == 12) | (seg == 13))[0][:, 1]

    parts, done = [], 0
    for img, w, _ in loader:
        img, w = img.cuda(), w.cuda()
        _, h, a = cond.make_condition(img, w, identity)
        src = render(w)
        s, id0 = scores(src), arc.extract(src)
        both = s[:, :, list(ATTRS)]
        direction = 1 - 2 * (both[:, 0] > .5).float()
        valid = (both > .65).all(1) | (both < .35).all(1)
        observations, lengths = [], []
        for i, g in enumerate(ATTRS):
            d = direction[:, i]
            full, delta = get_edit(E, prior, cond, G, identity, img, w, a, h, i, g, 1., d)
            lengths.append(delta.double().flatten(1).norm(dim=1))
            factors = w.new_tensor(RADII[i])[(d < 0).long()]
            for j in range(3):
                x = full if j == 2 else render(w + delta * factors[:, j, None, None])
                q = target(teacher(x)[0][:, g].sigmoid(), d)
                p = scores(x)
                ok = ((p[:, :, g] - .5) * d[:, None] > 0).float()
                change = (p - s).mean(1) * 100
                drift = (change.abs().sum(1) - change[:, g].abs()) / 39
                sim = (arc.extract(x) * id0).sum(1)
                lip = redness(x) if g == 20 else torch.full_like(sim, float('nan'))
                observations.append(torch.stack((q, ok[:, 0], ok[:, 1], sim, drift, change[:, 34], lip), 1))
        obs = torch.stack(observations, dim=1).reshape(len(w), len(ATTRS), 3, len(METRICS))
        part = dict(valid=valid, direction=direction, source=s, lip0=redness(src),
                    length=torch.stack(lengths, dim=1), obs=obs)
        part = {k: v.cpu().numpy() for k, v in part.items()}
        for key in ('source', 'obs', 'length'):
            values = part[key][..., :-1] if key == 'obs' else part[key]
            if not np.isfinite(values).all():
                raise ValueError(f'Non-finite {key} in batch starting at {done}')
        parts.append(part)
        done += len(w)
        print(f'[G2 feedback] {done}/{n}', flush=True)
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    data['face_id'] = np.array([hashlib.sha256(f.encode()).hexdigest() for f in files])
    return data


def mean(x):
    return float(np.mean(x, dtype=np.float64)) if len(x) else None


def summarize(data):
    valid, direction, obs = (data[k] for k in ('valid', 'direction', 'obs'))
    ref = data['lip0'][valid[:, 1] & (direction[:, 1] == 1)]
    ref = ref[np.isfinite(ref)]
    cutoff = float(np.percentile(ref, 95)) if len(ref) else None
    groups = [('ALL', valid)]
    for i, name in enumerate(ATTRS.values()):
        mask = valid & (np.arange(len(ATTRS)) == i)
        groups.extend([(name, mask), (name + '_add', mask & (direction > 0)),
                       (name + '_remove', mask & (direction < 0))])
    rows = []
    picks = {k: choose(obs[..., 0], levels) for k, levels in POLICIES.items()}
    for policy, levels in POLICIES.items():
        high = levels[-1]
        pick = picks[policy]
        chosen = np.take_along_axis(obs, pick[..., None, None], axis=2).squeeze(2)
        for label, mask in groups:
            if not mask.any():
                continue
            base = obs[:, :, high][mask]
            test = chosen[mask]
            joint0 = (base[:, 1:3] > .5).all(1)
            joint1 = (test[:, 1:3] > .5).all(1)
            counts = np.bincount(pick[mask], minlength=3)
            row = dict(policy=policy, group=label, n=len(base), baseline=LEVELS[high],
                       select06=int(counts[0]), select08=int(counts[1]), select10=int(counts[2]),
                       lost=int((joint0 & ~joint1).sum()), recovered=int((~joint0 & joint1).sum()))
            for key, col, scale in [('r50_pct', 1, 100), ('r18_pct', 2, 100),
                                    ('joint_pct', None, 100), ('arc_recon', 3, 1),
                                    ('drift39_pp', 4, 1), ('earring_pp', 5, 1)]:
                u, v = (joint0, joint1) if col is None else (base[:, col], test[:, col])
                row['base_' + key] = mean(u) * scale
                row['feedback_' + key] = mean(v) * scale
                row['delta_' + key] = row['feedback_' + key] - row['base_' + key]
            paired = np.isfinite(base[:, 6]) & np.isfinite(test[:, 6])
            row['lip_pairs'] = int(paired.sum())
            for prefix, x in [('base', base), ('feedback', test)]:
                lip = x[paired, 6]
                row[prefix + '_lip_a'] = mean(lip)
                row[prefix + '_overred_pct'] = (100 * mean(lip > cutoff)
                                                if len(lip) and cutoff is not None else None)
            rows.append(row)
    return rows, picks, cutoff


def save(data, out, meta):
    rows, picks, cutoff = summarize(data)
    if not rows:
        raise ValueError('No source consensus in this sample')
    meta['lip_p95'] = cutoff
    meta['valid_counts'] = data['valid'].sum(0).tolist()
    with (out / 'summary.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (out / 'run.json').write_text(json.dumps(meta, indent=2, allow_nan=False), encoding='utf8')
    np.savez_compressed(out / 'paired.npz', **data, **picks)
    archive = out / 'g2_feedback.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        for name in ('run.json', 'summary.csv', 'paired.npz'):
            z.writestr(zipfile.ZipInfo(name), (out / name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    for row in rows:
        if row['group'] == 'ALL':
            print('{policy} vs {baseline} n={n} picks={select06}/{select08}/{select10} '
                  'lost={lost} recovered={recovered} joint={delta_joint_pct:+.3f} pp '
                  'ArcFace={delta_arc_recon:+.6f} drift={delta_drift39_pp:+.4f} pp'.format(**row))
    print('Upload:', archive, flush=True)


def self_test():
    q = np.array([[.991, .999, .5], [.99, .999, .4], [.3, .99, .2], [.999, .2, .1]])
    np.testing.assert_array_equal(choose(q, POLICIES['cascade']), [0, 1, 2, 0])
    np.testing.assert_array_equal(choose(q, POLICIES['pair_10_08']), [1, 1, 2, 2])
    np.testing.assert_array_equal(choose(q, POLICIES['pair_08_06']), [0, 1, 1, 0])
    torch.testing.assert_close(target(torch.tensor([.999, .001]), torch.tensor([1., -1.])),
                               torch.tensor([.999, .999]))
    assert np.all((RADII[..., 0] > 0) & (RADII[..., 0] < RADII[..., 1]) & (RADII[..., 1] < 1))
    obs = np.zeros((4, 5, 3, len(METRICS)))
    obs[..., 0] = q[:, None, :]
    obs[..., 1:3] = 1
    obs[0, 0, 0, 1] = 0
    obs[1, 0, 2, 2] = 0
    obs[..., -1] = np.nan
    data = dict(obs=obs, valid=np.zeros((4, 5), bool), direction=np.ones((4, 5)), lip0=np.zeros(4))
    data['valid'][:3, 0] = True
    rows, picks, cutoff = summarize(data)
    last = next(r for r in rows if r['policy'] == 'cascade' and r['group'] == 'ALL')
    assert last['lost'] == last['recovered'] == 1 and last['n'] == 3 and cutoff is None
    obs[..., 1:] = 0
    for name, pick in summarize(data)[1].items():
        np.testing.assert_array_equal(pick, picks[name])
    print('PASS: add/remove, strict threshold, fallback, first hit, consensus and judge isolation')


def main():
    if sys.argv[1:] == ['--self-test']:
        return self_test()
    import evaluation.evaluate_sdflow as E
    from scripts.phase1_5 import reserve_output
    p = E.build_parser()
    p.set_defaults(step=100000, num_samples=500, batch=4, independent_attr_weights='./data/r50_celebahq_eval.pth',
                   independent_attr_backbone='r50', eval_resize='nearest')
    p.add_argument('--arcface_weights', default='./data/model_ir_se50.pth')
    p.add_argument('--train_cache', help='Optional original train_cache.npz to verify the frozen radii')
    args = E.apply_run_config(p.parse_args())
    if (list(map(int, args.attribute_index)) != list(ATTRS) or args.direction_bank_path
            or not getattr(args, 'adaptive_layer_gate', False)):
        p.error('Use G1 config.json with [15,20,39,31,5], adaptive_layer_gate and no bank')
    if (args.preserve_boundaries or args.id_project_gamma or args.no_train_caps or args.clamp_edit_target
            or args.eval_resize != 'nearest' or args.independent_attr_backbone != 'r50' or args.ema_weights):
        p.error('Use G1 defaults: nearest, R50, non-EMA, original caps, no clamp/projection')
    if args.sample_offset or not 1 <= args.num_samples <= 500 or args.batch < 1:
        p.error('Expected offset 0, 1..500 development faces and a positive batch')
    if args.train_cache:
        with np.load(args.train_cache, allow_pickle=False) as cache:
            np.testing.assert_array_equal(calibration(cache), RADII)
        print('Verified frozen radii against train cache')
    hashes = {}
    for module in FIT_HASHES:
        path = Path(E._ckpt_path(args.checkpoint_dir, module, args.step))
        if not path.is_file():
            p.error(f'Missing checkpoint: {path}')
        hashes[module] = digest(path)
    if hashes != FIT_HASHES:
        print('WARNING: checkpoint differs from the frozen 100k calibration. Treat as a transfer run.')
    if not torch.cuda.is_available():
        p.error('CUDA required for G1 evaluation')
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    out = reserve_output(Path(args.checkpoint_dir) / f'g2_feedback_s{args.step}_n{args.num_samples}')
    print('Output:', out, flush=True)
    data = collect(args, E)
    meta = dict(step=args.step, checkpoint_sha256=hashes, calibration_match=hashes == FIT_HASHES,
                calibration_cache_sha256=CACHE_SHA, calibration='median of per-face length ratios, 512 train faces',
                radii_add_remove=RADII.tolist(), attrs=ATTRS, seed=SEED, n=args.num_samples, batch=args.batch,
                cap=E._FINAL_DELTA_MAX_NORM, eval_resize=args.eval_resize, torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(), threshold=THRESHOLD, paths=POLICIES,
                levels=LEVELS, obs_axes=['face', 'attribute', 'candidate', 'metric'], metrics=METRICS,
                teacher=args.attribute_weights, judges=[args.independent_attr_weights, args.celeba_attr_judge_weights],
                arcface=args.arcface_weights, parser=args.face_parser_weights,
                notes=['First development faces. Source R50 sets direction, R50/R18 source consensus at .35/.65.',
                       'R34 alone selects the first target probability > .99, otherwise last level.',
                       'One G1 encode/decode at 1.0 per attribute. All candidates rendered for paired scoring.',
                       '06 and 08 approximate lower scales. Only level 2 is an exact G1 solve.',
                       'ALL pools valid requests. ArcFace vs reconstruction. No matched-rate adjustment.',
                       'Lip metrics only on paired valid Male masks. P95 from reference reconstructions.'])
    save(data, out, meta)


if __name__ == '__main__':
    main()
