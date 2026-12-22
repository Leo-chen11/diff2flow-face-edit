"""Build the B1 direction bank and compare it with the old bank and with the no-bank B0. No training.

B1 keeps each stratum's own LDA direction: no averaging for Young, no intra-attribute
orthogonalization for the others. Each bank direction is searched for the strength at which both
training teachers move as far as they do under B0 on the same face, then identity and drift are
compared there.

Two things decide the result, in this order:
  win_vs_b0   share of the usable requests on which the bank edit reaches B0's progress AND keeps more
              identity (ArcFace, never used in training) AND drifts no more. A bank can only add
              something to the Flow where it beats the Flow; beating the old bank is not enough.
  new_vs_old  paired difference on the faces both banks match.

--min_conf (default 0.5): a face counts as "has the attribute" only if its score is on that side.
The top 20% by rank alone is mostly faces WITHOUT the attribute where it is rare (FFHQ training split:
12% real positives for Bangs in old men, 47% for Eyeglasses in young women; 39% real "old" faces for
Young in women without glasses), and the direction then follows whatever else ranks those faces.
--min_conf 0 reproduces the rank-only selection.

    CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \\
        python -u -m scripts.b1_pair

Options of scripts/spdb.py (--checkpoint_dir, --step, --bank, --batch, --per_direction ...) pass through.
--build_only makes the bank and strata.csv / geometry.csv on the CPU and stops.
"""
import argparse
import json
import random
import time
from argparse import Namespace
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import torch
import torch.nn.functional as F

from common.bank_data import manifest, save_bank, training_inputs
from common.spdb import load_local, metrics
from scripts import precompute_directions_stratified as lda
from scripts import spdb

GRID = (.125, .25, .5, .75, 1., 1.25, 1.5, 1.75, 2., 2.5, 3.)
BISECT = 10
YOUNG_LABELS = ['male_glasses', 'male_noglasses', 'female_glasses', 'female_noglasses']
# Steps of the old build that change its directions and that B1 does not repeat: with any of them on,
# old vs B1 would not isolate the strata / orthogonalization change.
UNSUPPORTED = ('decorrelate_cross_attr', 'decorrelate_age_color', 'residual_age')


def groups(g):
    """The two conditioning attributes (global indices) of attribute g, in the builder's order."""
    return {20: (39, 15), 39: (20, 15)}.get(g, (20, 39))


def check_old(old):
    """The old bank's build settings; B1 inherits every one that shapes a single direction."""
    p = Namespace(**old['build_history'][-1])
    on = [k for k in UNSUPPORTED if getattr(p, k, False)]
    if getattr(p, 'substyle_k', 1) != 1:
        on.append('substyle_k')
    if len(old['build_history']) != 1:
        on.append('several build steps')
    if p.direction_method != 'lda' or p.extreme_pct != 20.:
        on.append('direction_method/extreme_pct')
    if on:
        raise ValueError(f'The old bank was built with settings B1 does not repeat: {on}')
    return p


def build(path, old, split, min_conf=.5):
    """Save the B1 bank; returns one row per stratum (faces, real share of each side, fallback)."""
    p = check_old(old)
    p.output, p.age_k, p.intra_orth = path.name, 4, False
    p.extreme_min_conf = max(min_conf, getattr(p, 'extreme_min_conf', 0.) or 0.)
    x, _, z, _, cross, info = training_inputs(p)
    if info != manifest(*split):
        raise ValueError('Training split differs from the run')
    kw = dict(method='lda', shrinkage=getattr(p, 'shrinkage', None),
              group_center=getattr(p, 'group_center', 'mean'),
              group_trim_frac=getattr(p, 'group_trim_frac', .1))
    margin = getattr(p, 'strata_margin', 0.) or 0.
    vectors, report = [], []
    for g in old['attribute_index']:
        u, v = groups(g)
        c = cross.get(g)
        for label, mask in lda.confident_strata_masks(z[:, u], z[:, v], margin=margin):
            s, cs = z[mask, g], None if c is None else c[mask]
            rank_hi, rank_lo = lda.extreme_masks(s, pct=20.)
            high, low = lda.extreme_masks(s, pct=20., cross_scores=cs, min_conf=p.extreme_min_conf)
            d, nh, nl = lda.compute_direction(x[mask], high, low, p.min_samples, **kw)
            fallback = d is None
            if fallback:      # too few real examples in this stratum: the direction over all faces
                d = lda._fallback_direction(x, z[:, g], pct=20., cross_scores=c,
                                            min_conf=p.extreme_min_conf, **kw)
                if d is None:
                    raise ValueError(f'Too few examples of attribute {g} even without strata')
            vectors.append(d)
            report.append(dict(attr=spdb.NAMES[g], stratum=label, faces=int(mask.sum()), high=nh, low=nl,
                               rank_high_real=round(float((s[rank_hi] >= .5).float().mean()), 3),
                               rank_low_real=round(float((s[rank_lo] <= .5).float().mean()), 3),
                               fallback=fallback))
            print(report[-1], flush=True)
    d = torch.stack(vectors).reshape(len(old['attribute_index']), 4, 18, 512)
    if not torch.isfinite(d).all() or (d.flatten(2).norm(dim=2) == 0).any():
        raise ValueError('Invalid B1 vectors')
    labels = {int(k): v for k, v in dict(old['stratification']).items()}
    labels[39] = YOUNG_LABELS
    save_bank(dict(direction_units=F.normalize(d, dim=-1), layer_norms=d.norm(dim=-1), num_k=4, age_k=4,
                   intra_orth=False, attribute_index=old['attribute_index'], stratification=labels,
                   direction_method='lda', extreme_pct=20., extreme_min_conf=p.extreme_min_conf,
                   decorrelate_cross_attr=False), path, info, p)
    return report


def axes(bank):
    """Each slot's whole 18 x 512 displacement, layer lengths restored, normalized once."""
    d = bank['direction_units'] * bank['layer_norms'][..., None]
    return F.normalize(d.flatten(2), dim=2).reshape_as(d)


def geometry(old, new, attrs):
    """How different the directions are, before any GPU time: cosine old vs B1 per slot, and between
    B1's own slots. Close to 1 against the old bank = the comparison cannot show a difference."""
    rows = []
    for k, g in enumerate(attrs):
        o, n = old[k].flatten(1), new[k].flatten(1)
        within = (n @ n.t())[~torch.eye(len(n), dtype=torch.bool)]
        rows.append(dict(attr=spdb.NAMES[g], **{f'old_new_slot{i}': round(float(o[i] @ n[i]), 3) for i in range(4)},
                         new_slots_mean_cos=round(float(within.mean()), 3)))
    return rows


def first_crossing(progress, target, limit):
    """First sampled strength at which neither teacher trails B0, refined by bisection.

    Only target progress enters this search, never identity or drift. On a path that is not
    monotone, a failure means no crossing seen in this bounded scan, not that there is none."""
    lo = torch.zeros_like(limit)
    hi = limit.clone()
    found = torch.zeros_like(limit, dtype=torch.bool)
    for r in GRID:
        point = limit.clamp(max=r)
        ok = (progress(point) >= target).all(1)
        hi = torch.where(~found & ok, point, hi)
        found = found | ok
        lo = torch.where(found, lo, point)
        if found.all():
            break
    if found.any():
        for _ in range(BISECT):
            mid = (lo + hi) / 2
            ok = (progress(mid) >= target).all(1)
            hi = torch.where(found & ok, mid, hi)
            lo = torch.where(found & ~ok, mid, lo)
    return hi, found


def compare(c, arc, banks, ids, k, s, tol):
    photo, w, _ = zip(*(c.ds[i] for i in ids))
    w = torch.stack(w).to(c.device)
    h, a = c.condition(torch.stack(photo).to(c.device), w)
    g = c.attrs[k]
    u, v = groups(g)
    slot = 2 * (a[:, c.attrs.index(u)] < .5).long() + (a[:, c.attrs.index(v)] < .5).long()
    sign = a.new_full((len(ids),), s)
    flow = c.flow(w, h, a, k, sign)
    length = flow.flatten(1).norm(dim=1)
    limit = torch.full_like(length, GRID[-1])
    if c.cap:
        limit = torch.minimum(limit, c.cap / length.clamp_min(1e-8))
    src_img = c.render(w)
    src, src_arc = c.read(src_img), arc(src_img)

    def score(img):
        m = metrics(src, c.read(img), k, sign)
        m['arc'] = F.cosine_similarity(src_arc, arc(img))
        return m

    base = score(c.render(w + flow))
    ok = base['source_ok'] & base['target_ok'] & (length > 1e-8)
    rows = [dict(attr=spdb.NAMES[g], scale=c.scale, direction='add' if s > 0 else 'remove', face=i,
                 slot=int(slot[j]), b0_ok=bool(ok[j]), b0_arc=float(base['arc'][j]),
                 b0_id=float(base['identity'][j]), b0_drift=float(base['drift'][j]))
            for j, i in enumerate(ids)]
    for name, bank in banks.items():
        axis = bank[k, slot]      # the bank's direction only: B0 gives the length scale and the target

        def image(r):
            delta = (s * r * length)[:, None, None] * axis
            return c.render(w + c.E.cap_delta_norm(delta, c.cap))

        def progress(r):
            im = image(r)
            return s * (torch.stack([t(im)[0][:, g] for t in c.teachers], 1) - src.logits[:, :, k])

        r, found = first_crossing(progress, base['progress'], limit)
        b = score(image(r))
        gap = b['progress'] - base['progress']
        match = ok & found & b['target_ok'] & ((gap >= 0) & (gap <= tol)).all(1)
        for j, row in enumerate(rows):
            for key, value in dict(match=bool(match[j]), radius=float(r[j]), arc=float(b['arc'][j]),
                                   id=float(b['identity'][j]), drift=float(b['drift'][j]),
                                   dq0=float(gap[j, 0]), dq1=float(gap[j, 1])).items():
                row[name + '_' + key] = value
    return rows


def paired(pairs, seed=1, n=2000):
    """Mean of the paired differences and its 95% bootstrap interval; None without data."""
    if not pairs:
        return None, None, None
    x = np.asarray(pairs, dtype=np.float64)
    pick = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    lo, hi = np.percentile(x[pick].mean(1), [2.5, 97.5])
    return round(float(x.mean()), 4), round(float(lo), 4), round(float(hi), 4)


def summary(rows, attr, scale, margin):
    """win_* over every request B0 can serve (an unmatched one is not a win); vs_b0 on each bank's own
    matched faces; new_vs_old on the faces both match."""
    a = [x for x in rows if x['scale'] == scale and (attr == 'ALL' or x['attr'] == attr)]
    valid = [x for x in a if x['b0_ok']]
    both = [x for x in valid if x['old_match'] and x['new_match']]
    out = dict(attr=attr, scale=scale, total=len(a), valid=len(valid))
    for name in ('old', 'new'):
        m = [x for x in valid if x[name + '_match']]
        win = sum(x[name + '_arc'] > x['b0_arc'] + margin and x[name + '_drift'] <= x['b0_drift'] for x in m)
        out[name + '_matched'] = len(m)
        out[name + '_win_vs_b0'] = round(win / len(valid), 3) if valid else None
        for key in ('arc', 'drift'):
            d, lo, hi = paired([x[f'{name}_{key}'] - x[f'b0_{key}'] for x in m])
            out.update({f'{name}_vs_b0_{key}': d, f'{name}_vs_b0_{key}_lo': lo, f'{name}_vs_b0_{key}_hi': hi})
    out['common'] = len(both)
    for key in ('arc', 'id', 'drift'):
        d, lo, hi = paired([x['new_' + key] - x['old_' + key] for x in both])
        out.update({f'new_vs_old_{key}': d, f'new_vs_old_{key}_lo': lo, f'new_vs_old_{key}_hi': hi})
    return out


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scales', nargs='+', type=float, default=[1., .5],
                   help='B0 edit strengths to match. 1.0 is a strong edit, where a straight line has to go '
                        'far; 0.5 is a milder one.')
    p.add_argument('--min_conf', type=float, default=.5, help='See above. 0 = rank only.')
    p.add_argument('--arcface_weights', default='./data/model_ir_se50.pth')
    p.add_argument('--build_only', action='store_true', help='CPU only: bank, strata.csv, geometry.csv.')
    mine, rest = p.parse_known_args(argv)
    args = spdb.parse_args(['--per_direction', '50', *rest])
    if args.selector or args.tolerances:
        p.error('--selector and --tolerances are not used here')
    if not 0 <= mine.min_conf < 1 or not all(0 < s <= 1.5 for s in mine.scales):
        p.error('Use 0 <= min_conf < 1 and 0 < scale <= 1.5')
    return mine, args


@torch.no_grad()
def main(argv=None):
    mine, args = parse(argv)
    cfg, split, bank, sig = spdb.inputs(args)
    old = load_local(args.bank)
    out = spdb.reserve_output(args.out_dir or args.checkpoint_dir / 'b1_pair')
    path = out / 'direction_bank_b1.pth'
    print('B1 output:', out, flush=True)
    spdb.write_rows(out / 'strata.csv', build(path, old, split, mine.min_conf))
    axis = dict(old=axes(old), new=axes(load_local(path)))
    geo = geometry(axis['old'], axis['new'], old['attribute_index'])
    spdb.write_rows(out / 'geometry.csv', geo)
    for row in geo:
        print(row)
    if mine.build_only:
        print('Built only:', path)
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    from models.arcface import ArcFaceJudge
    from models.flows.flow import configure_inference
    c = spdb.Editor(args, cfg, split[0], bank)
    if len(c.teachers) != 2:
        raise ValueError('Expected two training teachers')
    configure_inference(c.prior.eval(), skip_divergence=True)
    arc = ArcFaceJudge(mine.arcface_weights, device=c.device).extract
    banks = {name: d.to(c.device) for name, d in axis.items()}
    req = spdb.balanced_requests(c.ds, c.attrs, args.per_direction, args.seed)
    rows, done, start_time = [], 0, time.time()
    total = len(mine.scales) * len(c.attrs) * 2 * args.per_direction
    for scale in mine.scales:
        c.scale = scale
        for k, g in enumerate(c.attrs):
            for s in (1, -1):
                for start in range(0, args.per_direction, c.batch):
                    ids = req[k, s][start:start + c.batch]
                    b = compare(c, arc, banks, ids, k, s, args.logit_tol)
                    if start == 0 and b != compare(c, arc, banks, ids, k, s, args.logit_tol):
                        raise RuntimeError('Replay mismatch: the same batch gave different numbers')
                    rows.extend(b)
                    done += len(ids)
                left = (time.time() - start_time) / done * (total - done) / 60
                print(f'{done} / {total}  about {left:.0f} min left', flush=True)
            spdb.write_rows(out / 'cases.csv', rows)      # kept if a later attribute fails
            print(summary(rows, spdb.NAMES[g], scale, args.id_margin), flush=True)
    names = [spdb.NAMES[g] for g in c.attrs] + ['ALL']
    spdb.write_rows(out / 'summary.csv',
                    [summary(rows, n, scale, args.id_margin) for scale in mine.scales for n in names])
    for key in ('angle', 'scale'):
        sig.pop(key, None)
    meta = dict(reference=sig, split='train', seed=args.seed, batch=c.batch, scales=mine.scales,
                min_conf=mine.min_conf, tol=args.logit_tol, id_margin=args.id_margin, grid=GRID,
                torch_version=str(torch.__version__), b1=spdb.sha256(path), cases=spdb.sha256(out / 'cases.csv'))
    (out / 'run.json').write_text(json.dumps(meta, indent=2))
    with ZipFile(out / 'b1_pair.zip', 'x') as z:
        for name in ('summary.csv', 'cases.csv', 'strata.csv', 'geometry.csv', 'run.json',
                     'direction_bank_b1_meta.json'):
            z.writestr(ZipInfo(name), (out / name).read_bytes(), compress_type=ZIP_DEFLATED)
    print(out / 'b1_pair.zip')


if __name__ == '__main__':
    main()
