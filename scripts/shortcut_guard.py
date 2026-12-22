"""Do the edits of the five attributes get cleaner when the directions they should NOT move along are taken
out? A test on a trained model, no retraining.

The linear directions are used as a guard, not as an editor: the Flow makes the edit, then its component
along the linear boundaries of the protected attributes is removed. Variants of the SAME Flow edit (--variants picks some; base is always run):

  base   the Flow's edit, unchanged
  core   protects the other four edited attributes + Heavy_Makeup, Wearing_Lipstick, Wearing_Earrings, Pale_Skin
  all    protects all 40 attributes except the edited one and what belongs to the edit
         (common.attr_tables.PRESERVE40_ALLOW). Unlike --preserve_boundaries, makeup, lipstick and earrings
         are protected for Male too: that allowance is the shortcut this tests.
  b2_full  one-sided: the smallest change of the edit after which the linear scores of makeup, lipstick,
         earrings and pale skin do not INCREASE; a decrease is left alone. All four solved together.
         Stricter than core where one of them is tied to the edited attribute: the tied part has to be
         made up for as well, so watch the `corr` column (size of the correction / size of the edit)
  b2_half  half of that correction
  bank     the direction bank's own edit (no Flow), at the strength and magnitude it learned
  cut<L>   the Flow's edit in W+ layers below L only (cut8: layers 0-7); the rest stays the source's
  swap<L>  the Flow's edit below L, the bank's from L on. StyleGAN2's later layers carry colour: this asks
           whether the Flow's bright red lips and pale skin come from there, and whether the bank's
           natural colours can replace them while the Flow keeps the shape

In core and all, every protected direction first loses its component along the edited attribute's own direction, so the
edited attribute's linear score still moves as far as before (true for b2 too). The edits differ in size, so the variants
are compared at the same accuracy, never at the same strength.

    python -m scripts.fit_attr_boundaries --preds_file ./data/ffhq_e4e_preds_continuous.pth   # once
    python -u -m scripts.shortcut_guard --checkpoint_dir <run> --step 130000
    python -u -m scripts.shortcut_guard --checkpoint_dir <run> --step 130000 --only_attrs 20 \\
        --variants bank cut8 cut10 swap8 swap10

The judges only say whether there IS lipstick, not how red it is, so colour is measured on the image:
lip a* = mean redness (CIELAB) of the lips BiSeNet finds; vivid % = share of edits redder than 95% of the
real women's reconstructions (5% would be natural); skin L* = change of the skin's lightness.

R50 accuracy is matched over add and remove together, then the side effects are shown per direction. For
bank / cut / swap on Male use scripts/shortcut_budget_audit.py, which matches each direction separately.

Default faces: the 500 development faces (the variant is chosen on them); confirm the chosen one with
--sample_offset 500. Writes into <run>/shortcut_guard_*:
  report.md     per attribute at R50 80 / 90%: ArcFace, r18 accuracy, side effects, beards removed
  <variant>.csv the curves, readable by scripts/accuracy_ladder.py
  side40.csv    change of all 40 attributes, per direction, strength and judge
  <attribute>.png  the first faces of each direction, every variant at the same strength
"""
import argparse
import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from common.attr_tables import CELEBA_ALL_ATTRS as NAMES40
from common.attr_tables import PRESERVE40_ALLOW

EDITED = (15, 20, 39, 31, 5)
MAKEUP, NO_BEARD, PALE, EARRINGS, LIPSTICK = 18, 24, 26, 34, 36
COSMETIC = (MAKEUP, LIPSTICK, EARRINGS, PALE)
VARIANTS = ('base', 'core', 'all', 'b2_half', 'b2_full')
B2 = {'b2_half': .5, 'b2_full': 1.}
SKIN, LIPS = (1,), (12, 13)           # BiSeNet classes
CLEAR_LO, CLEAR_HI = .35, .65         # as scripts/editing_curves.py


def variant_name(x):
    if x in VARIANTS or x == 'bank' or (re.fullmatch(r'(cut|swap)\d+', x) and 0 < int(re.sub(r'\D', '', x)) < 18):
        return x
    raise argparse.ArgumentTypeError(f'unknown variant {x}: {", ".join(VARIANTS)}, bank, cut<1-17>, swap<1-17>')


def by_layer(variant, flow, bank):
    """bank, cut<L> and swap<L>."""
    if variant == 'bank':
        return bank
    at = int(re.sub(r'\D', '', variant))
    late = bank[:, at:] if variant.startswith('swap') else torch.zeros_like(flow[:, at:])
    return torch.cat((flow[:, :at], late), 1)


def lab(img):
    """CIELAB (D65) of [-1, 1] sRGB images, (B, 3, H, W)."""
    c = ((img.float() + 1) / 2).clamp(0, 1)
    c = torch.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    m = c.new_tensor([[.4124564, .3575761, .1804375], [.2126729, .7151522, .0721750], [.0193339, .1191920, .9503041]])
    x = torch.einsum('ij,bjhw->bihw', m, c) / c.new_tensor([.95047, 1., 1.08883])[None, :, None, None]
    f = torch.where(x > .008856, x.clamp_min(1e-9) ** (1 / 3), 7.787 * x + 16 / 116)
    return torch.stack((116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])), 1)


def region_mean(channel, seg, classes, min_pixels=30):
    """Mean of a (B, H, W) channel over the parsed classes; NaN where they are hardly visible."""
    m = torch.isin(seg, torch.tensor(classes, device=seg.device, dtype=seg.dtype)).float()
    n = m.sum((1, 2))
    return torch.where(n >= min_pixels, (channel * m).sum((1, 2)) / n.clamp_min(1), torch.full_like(n, float('nan')))


def protected(variant, g, usable):
    """Global indices of the attributes an edit of g must leave alone."""
    if variant == 'base':
        return []
    if variant == 'core':
        keep = set(EDITED) | set(COSMETIC)
    else:
        allow = set(PRESERVE40_ALLOW.get(g, []))
        if g == 20:
            allow -= {MAKEUP, LIPSTICK, EARRINGS}
        keep = set(range(40)) - allow
    return sorted(a for a in keep - {g} if a in usable)


def guard_basis(normals, g, protect):
    """Orthonormal basis (D, m) of the protected normals after removing the edited one's direction."""
    if not protect:
        return None
    e = normals[g] / normals[g].norm()
    p = normals[protect].t()
    p = p / p.norm(dim=0, keepdim=True)
    p = p - e[:, None] * (e @ p)[None]
    u, s, _ = torch.linalg.svd(p, full_matrices=False)
    return u[:, s > 1e-3 * s.max()]


def guard(delta, basis):
    if basis is None:
        return delta
    flat = delta.flatten(1)
    return (flat - (flat @ basis) @ basis.t()).view_as(delta)


def one_sided(normals, g, usable, min_free=.1):
    """(unit normals N, their parts U free of the edited direction) of the cosmetic attributes. One
    whose free part is shorter than min_free is the edited direction itself (|cos| > 0.995): dropped."""
    t = normals[g].double() / normals[g].norm().double()
    idx = [a for a in COSMETIC if a in usable and a != g]
    n = normals[idx].double()
    n = n / n.norm(dim=1, keepdim=True)
    u = n - (n @ t)[:, None] * t
    ok = u.norm(dim=1) > min_free
    return n[ok], u[ok]


def no_increase(delta, n, u, amount=1.):
    """The nearest edit d to delta with n_i . d <= 0 for every cosmetic direction and the edited
    attribute's score unchanged; amount moves that share of the way. d = delta - sum mu_i u_i with
    mu >= 0 (KKT), found exactly by trying every set of active constraints."""
    if not len(n):
        return delta
    x = delta.flatten(1).double()
    v, k = x @ n.t(), u @ u.t()                        # current scores; n_i . u_j = u_i . u_j
    mu, open_ = torch.zeros_like(v), torch.ones(len(x), dtype=torch.bool, device=x.device)
    for bits in range(2 ** len(n)):
        s = [i for i in range(len(n)) if bits >> i & 1]
        m = torch.zeros_like(v)
        if s:
            m[:, s] = torch.linalg.solve(k[s][:, s], v[:, s].t()).t()
        good = open_ & (m >= -1e-9).all(1) & (v - m @ k <= 1e-7 * (1 + v.abs().amax(1, keepdim=True))).all(1)
        mu[good] = m[good]
        open_ = open_ & ~good
    if open_.any():
        raise RuntimeError('No solution: the protected directions are linearly dependent')
    return (x - amount * mu @ u).to(delta.dtype).view_as(delta)


def curve_row(name, strength, r):
    """One row in the format of scripts/editing_curves.py."""
    return dict(attribute=name, strength=strength, target_success=float(np.mean(r['acc'])), n=len(r['acc']),
                celeb_success=float(np.mean(r['celeb'])), n_celeb=len(r['celeb']), id_arc=float(np.mean(r['arc'])),
                correction=float(np.mean(r['corr'])))


def add_all(rows, n_attrs):
    out = list(rows)
    for s in sorted({r['strength'] for r in rows}):
        per = [r for r in rows if r['strength'] == s]
        if len(per) == n_attrs:
            out.append(dict(attribute='All', strength=s, n=sum(r['n'] for r in per),
                            n_celeb=sum(r['n_celeb'] for r in per),
                            **{k: float(np.mean([r[k] for r in per])) for k in ('target_success', 'celeb_success', 'id_arc', 'correction')}))
    return out


def strength_at(rows, target):
    """First strength whose accuracy reaches target, between two measured ones; None if it never does."""
    pts = sorted((r['strength'], r['target_success']) for r in rows)
    if not pts or pts[0][1] > target:
        return None
    for (s0, a0), (s1, a1) in zip(pts, pts[1:]):
        if a0 <= target <= a1:
            return s0 if a1 == a0 else s0 + (target - a0) / (a1 - a0) * (s1 - s0)
    return None


def report(curves, side, beard, attrs, name, usable, targets=(.8, .9), look=None, vivid=None):
    """side: {(variant, g, direction, strength): (n, 40) mean of both judges' changes}; beard: the same
    keys, share of bearded sources left without a beard (both judges). look: the same keys, (n, 2) lip a*
    of the edit and change of skin L*; vivid: the lip a* only 5% of the real women exceed."""
    def at(values, s):
        xs = sorted(values)
        return float(np.interp(s, xs, [values[x] for x in xs])) if xs else float('nan')

    lines = ['# Shortcut guard', '',
             'Every variant is read at the strength where ITS curve reaches the R50 accuracy in the first column. '
             'Changes are in probability points (mean of R50 and r18). "others" = mean absolute change of the '
             'attributes the `all` variant protects. corr = length of the correction / length of the edit. '
             '`--` = the accuracy is not reached.', '']
    if look:
        lines += [f'Vivid = lips redder than 95% of the real women (a* > {vivid:.1f}).', '']
    more = 3 if look else 0
    for g in attrs:
        lines += [f'## {name(g)}', '',
                  '| R50 | variant | strength | corr | ArcFace | r18 % | edit | others | makeup | lipstick | earrings | pale |'
                  + (' lip a* | vivid % | skin L* |' if look else '') + (' beard gone % |' if g == 20 else ''),
                  '|' + '---|' * ((13 if g == 20 else 12) + more)]
        watch = protected('all', g, usable)
        for t in targets:
            for v in curves:
                rows = [r for r in curves[v] if r['attribute'] == name(g)]
                s = strength_at(rows, t)
                if s is None:
                    lines.append(f'| {t:.0%} | {v} | -- |' + ' |' * ((10 if g == 20 else 9) + more))
                    continue
                head = (f'| {t:.0%} | {v} | {s:.2f} | {at({r["strength"]: r["correction"] for r in rows}, s):.2f} | {at({r["strength"]: r["id_arc"] for r in rows}, s):.3f} | '
                        f'{at({r["strength"]: r["celeb_success"] for r in rows}, s) * 100:.1f} |')
                for d in ('add', 'remove'):
                    c = {k[3]: x for k, x in side.items() if k[:3] == (v, g, d)}
                    if not c:
                        continue
                    others = at({x: float(np.abs(m[:, watch]).mean()) for x, m in c.items()}, s)
                    cells = [at({x: float(m[:, a].mean()) for x, m in c.items()}, s)
                             for a in (MAKEUP, LIPSTICK, EARRINGS, PALE)]
                    row = f'{head} {d} | {others * 100:.1f} | ' + ' | '.join(f'{x * 100:+.1f}' for x in cells) + ' |'
                    if look:
                        k = {x[3]: m for x, m in look.items() if x[:3] == (v, g, d)}
                        row += (f' {at({x: float(np.nanmean(m[:, 0])) for x, m in k.items()}, s):.1f} |'
                                f' {at({x: float(np.mean(m[:, 0][~np.isnan(m[:, 0])] > vivid)) for x, m in k.items()}, s) * 100:.0f} |'
                                f' {at({x: float(np.nanmean(m[:, 1])) for x, m in k.items()}, s):+.1f} |')
                    if g == 20:
                        b = {k[3]: x for k, x in beard.items() if k[:3] == (v, g, d) and x == x}
                        row += f' {at(b, s) * 100:.0f} |' if b else ' |'
                    lines.append(row)
        lines.append('')
    return '\n'.join(lines)


def main():
    import torchvision.transforms as T
    from torch.utils import data
    from tqdm import tqdm
    import evaluation.evaluate_sdflow as E
    from models.arcface import ArcFaceJudge
    from common.face_parser import FaceParser
    from models.dataset import SDFlowDataset
    from scripts.editing_curves import parse_seg
    from scripts.phase1_5 import reserve_output, sheet

    p = E.build_parser()
    p.add_argument('--boundaries40', default='./data/attr_boundaries_wplus.pth', help='scripts/fit_attr_boundaries.py')
    p.add_argument('--min_auc', type=float, default=.8, help='Directions less reliable than this are not used.')
    p.add_argument('--scales', nargs='+', type=float, default=[.2, .4, .6, .8, 1., 1.25, 1.5])
    p.add_argument('--arcface_weights', default='./data/model_ir_se50.pth')
    p.add_argument('--preview_strength', type=float, default=.8, help='One of --scales.')
    p.add_argument('--preview_faces', type=int, default=3, help='Per attribute and direction.')
    p.add_argument('--variants', nargs='+', type=variant_name, default=list(VARIANTS))
    p.add_argument('--only_attrs', nargs='+', type=int, help='e.g. 20 for Male alone')
    p.add_argument('--out_dir', type=Path)
    p.set_defaults(independent_attr_weights='./data/r50_celebahq_eval.pth', independent_attr_backbone='r50')
    args = E.apply_run_config(p.parse_args())
    E._RESIZE_MODE = args.eval_resize
    if args.preserve_boundaries or args.id_project_gamma > 0:
        p.error('Run without --preserve_boundaries / --id_project_gamma: this script applies its own guard')
    if args.preview_strength not in args.scales:
        p.error('--preview_strength must be one of --scales')
    if not os.path.exists(args.boundaries40):
        raise SystemExit(f'No {args.boundaries40}. First run:\n  python -m scripts.fit_attr_boundaries '
                         '--preds_file ./data/ffhq_e4e_preds_continuous.pth')
    variants = list(dict.fromkeys(['base'] + args.variants))
    layered = [v for v in variants if v not in VARIANTS]
    if args.step is None:
        args.step = E._latest_step(args.checkpoint_dir)

    prior, conditioner, G, id_criterion, _, _, bank = E.load_models(args)
    _, _, _, r50, _, r18 = E.build_optional_judges(args, args.attribute_index, id_criterion)
    if r18 is None:
        raise SystemExit('Needs the CelebA r18 judge (--celeba_attr_judge_weights)')
    arc = ArcFaceJudge(args.arcface_weights)
    if bank is None and any(v == 'bank' or v.startswith('swap') for v in layered):
        raise SystemExit('bank / swap variants need a run that has a direction bank')
    parser = FaceParser(weights_path=args.face_parser_weights).cuda().eval()
    attrs, name = list(args.only_attrs or args.attribute_index), lambda g: E.ATTR_NAMES.get(g, f'attr{g}')
    b = torch.load(args.boundaries40, map_location='cpu')
    normals, auc = b['normals'].float().reshape(40, -1).cuda(), b['auc'].float()
    usable = {a for a in range(40) if float(auc[a]) >= args.min_auc}
    weak = [NAMES40[a] for a in COSMETIC + EDITED if a not in usable]
    if weak:
        print(f'[WARN] unreliable directions, not guarded: {weak}')
    bases = {(v, g): guard_basis(normals, g, protected(v, g, usable)) for v in ('base', 'core', 'all') for g in attrs}
    sided = {g: one_sided(normals, g, usable) for g in attrs}

    def bank_only(w, a, li, sc, g, d):
        new = a.clone()
        new[:, li] = E.edited_attr_value(a[:, li], sc, g, direction=d)
        mode, mix = bank.bank_mode, bank.bank_mix
        try:
            bank.set_mode('replace')            # with zero flow the orthogonal residual is exactly zero
            out = bank(torch.zeros_like(w), new - a, attr_idx=torch.full((len(w),), li, device=w.device, dtype=torch.long),
                       latent=w, route_scores=a)
        finally:
            bank.set_mode(mode)
            bank.set_mix(mix)
        return E.cap_delta_norm(out[0] if isinstance(out, tuple) else out, E._FINAL_DELTA_MAX_NORM)

    def apply(v, g, delta, proposal):
        if v in layered:
            return by_layer(v, delta, proposal)
        return no_increase(delta, *sided[g], B2[v]) if v in B2 else guard(delta, bases[v, g])
    for g in attrs:
        print(f'{name(g)}: core protects {[NAMES40[a] for a in protected("core", g, usable)]}; '
              f'all protects {len(protected("all", g, usable))}')
        t = normals[g] / normals[g].norm()
        print('   cos with it: ' + ', '.join(f'{NAMES40[a]} {float(normals[a] @ t / normals[a].norm()):+.2f}' for a in COSMETIC))

    out = reserve_output(args.out_dir or Path(args.checkpoint_dir) / f'shortcut_guard_off{args.sample_offset}')
    print('Output:', out, flush=True)
    tf = T.Compose([T.ToTensor(), T.Resize((args.img_size, args.img_size)), T.Normalize(mean=.5, std=.5)])
    ds = SDFlowDataset(index_file=args.index_file, image_root=args.image_root, latents_file=args.latent_file,
                       preds_file=args.preds_file, train=False, transform=tf)
    end = min(len(ds), args.sample_offset + args.num_samples)
    loader = data.DataLoader(data.Subset(ds, range(args.sample_offset, end)), batch_size=args.batch, num_workers=4)

    rec = {v: defaultdict(lambda: defaultdict(list)) for v in variants}
    side, bearded, look, women = defaultdict(list), defaultdict(list), defaultdict(list), []
    previews, seen = defaultdict(list), args.sample_offset

    def read(face):
        x = E.resize_for_judge(face, (256, 256))
        return torch.sigmoid(r50(x)[0])[:, :40], r18.scores(x)[:, :40], arc.extract(x)

    def colour(face):
        x = E.resize_for_judge(face, (256, 256))
        seg, c = parse_seg(parser, x)[:, 0], lab(x)
        return region_mean(c[:, 1], seg, LIPS), region_mean(c[:, 0], seg, SKIN)

    with torch.no_grad():
        for img, w, _ in tqdm(loader, desc='shortcut guard'):
            img, w = img.cuda(), w.cuda()
            _, h, a = conditioner.make_condition(img, w, id_criterion)
            src = G([w], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
            s50, s18, sarc = read(src)
            src_lip, src_skin = colour(src)
            women += src_lip[(s50[:, 20] < CLEAR_LO) & (s18[:, 20] < CLEAR_LO)].tolist()
            for g in attrs:
                li = args.attribute_index.index(g)
                clear = lambda x: (x > CLEAR_HI) | (x < CLEAR_LO)
                keep = clear(s50[:, g]) & clear(s18[:, g]) & ((s50[:, g] > .5) == (s18[:, g] > .5))
                if not keep.any():
                    continue
                d = torch.where(s50[:, g] > .5, -1., 1.)
                beard = (s50[:, NO_BEARD] < CLEAR_LO) & (s18[:, NO_BEARD] < CLEAR_LO)
                for sc in args.scales:
                    if bank is not None:
                        delta = E.bank_edit(prior, bank, w, a, h, li, sc, g, d)[0]
                    else:
                        pad = w.new_zeros(len(w), 18, 1)
                        z, _ = prior(w, torch.cat([h, a], 1), pad)
                        new = a.clone()
                        new[:, li] = E.edited_attr_value(a[:, li], sc, g, direction=d)
                        raw, _ = prior(z, torch.cat([h, new], 1), pad, reverse=True)
                        delta = E.cap_delta_norm(raw - w, E._FINAL_DELTA_MAX_NORM)
                    faces = {}
                    proposal = bank_only(w, a, li, sc, g, d) if bank is not None and layered else None
                    size = delta.flatten(1).norm(dim=1).clamp_min(1e-8)
                    for v in variants:
                        new_delta = apply(v, g, delta, proposal)
                        face = G([w + new_delta], input_is_latent=True,
                                 randomize_noise=False)[0].clamp(-1, 1)
                        faces[v] = face
                        e50, e18, earc = read(face)
                        lip, skin = colour(face)
                        looks = torch.stack((lip, skin - src_skin), 1)
                        r = rec[v][g, sc]
                        r['acc'] += (d * (e50[:, g] - .5) > 0)[keep].float().tolist()
                        r['celeb'] += (d * (e18[:, g] - .5) > 0)[keep].float().tolist()
                        r['arc'] += (sarc * earc).sum(1)[keep].tolist()
                        r['corr'] += ((new_delta - delta).flatten(1).norm(dim=1) / size)[keep].tolist()
                        change = ((e50 - s50) + (e18 - s18)) / 2
                        gone = (e50[:, NO_BEARD] > .5) & (e18[:, NO_BEARD] > .5)
                        for s, label in ((1., 'add'), (-1., 'remove')):
                            m = keep & (d == s)
                            if m.any():
                                side[v, g, label, sc].append(change[m].cpu().numpy())
                                look[v, g, label, sc].append(looks[m].cpu().numpy())
                                if g == 20:
                                    bearded[v, g, label, sc] += gone[m & beard].float().tolist()
                    if sc == args.preview_strength:
                        for s in (1., -1.):
                            for j in torch.nonzero(keep & (d == s)).flatten().tolist():
                                if len(previews[g, s]) < args.preview_faces:
                                    small = lambda x: E.resize_for_judge(x[j:j + 1], (256, 256))[0].cpu()
                                    previews[g, s].append((seen + j, dict(recon=small(src),
                                                                          **{v: small(faces[v]) for v in variants})))
            seen += len(w)

    side, look = ({k: np.concatenate(x) for k, x in t.items()} for t in (side, look))
    women = np.asarray(women)[~np.isnan(women)]
    vivid = float(np.percentile(women, 95))
    print(f'Real women ({len(women)} reconstructions): lip a* mean {women.mean():.1f}, 95th percentile {vivid:.1f}')
    beard = {k: float(np.mean(x)) if x else float('nan') for k, x in bearded.items()}
    curves = {v: add_all([curve_row(name(g), sc, rec[v][g, sc]) for g in attrs for sc in args.scales
                          if rec[v][g, sc]['acc']], len(attrs)) for v in variants}
    for v, rows in curves.items():
        with open(out / f'{v}.csv', 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    with open(out / 'side40.csv', 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['variant', 'attribute', 'direction', 'strength', 'n', 'beard_gone', 'n_beard', 'lip_a',
                     'vivid_lips', 'skin_L_change'] + NAMES40)
        for k, m in side.items():
            wr.writerow([k[0], name(k[1]), k[2], k[3], len(m), beard.get(k, ''), len(bearded.get(k, [])),
                         round(float(np.nanmean(look[k][:, 0])), 2),
                         round(float(np.mean(look[k][:, 0][~np.isnan(look[k][:, 0])] > vivid)), 4),
                         round(float(np.nanmean(look[k][:, 1])), 2)]
                        + [round(float(x), 4) for x in m.mean(0)])
    text = report(curves, side, beard, attrs, name, usable, look=look, vivid=vivid)
    (out / 'report.md').write_text(text + '\n')
    for g in attrs:
        shown = previews[g, 1.] + previews[g, -1.]
        if shown:
            sheet({key: [im[key] for _, im in shown] for key in shown[0][1]}, [i for i, _ in shown],
                  f'{name(g)}  strength {args.preview_strength:g}  first {len(previews[g, 1.])} add, then remove'
                  ).save(out / f'{name(g)}.png')
    (out / 'run.json').write_text(json.dumps(dict(
        checkpoint_dir=str(args.checkpoint_dir), step=args.step, sample_offset=args.sample_offset,
        num_samples=args.num_samples, scales=args.scales, boundaries=args.boundaries40, min_auc=args.min_auc,
        variants=variants, vivid_lip_a=vivid, women_lip_a=float(women.mean()), n_women=len(women),
        protected={v: {name(g): [NAMES40[a] for a in protected(v, g, usable)] for g in attrs} for v in ('core', 'all')}),
        indent=2))
    print(text)
    print('Finished:', out)


if __name__ == '__main__':
    main()
