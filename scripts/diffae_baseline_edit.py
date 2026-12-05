"""DiffAE's own attribute editing on the AttDiff-GAN test protocol, to check the measuring stick.

AttDiff-GAN's Table II has a DiffAE row (FID 34.06, Acc 91.60 on average). DiffAE has released weights and a
released editing rule, so that row does not depend on our re-implementation of AttDiff-GAN: if our split, judge and
FID give DiffAE the paper's numbers, the evaluation protocol matches the paper's, and any gap left between our
AttDiff-GAN and the paper's comes from the model, not from how it is measured.

DiffAE's editing rule (its manipulate notebook): z = (c - mean) / std; z' = z +/- scale * sqrt(512) * w / |w|, w the
classifier row of the attribute (+ to add, - to remove); c' = z' * std + mean; generate from the cDDIM inversion of
the image (conditioned on its own c) with c'. The paper does not say which scale it used (the notebook shows 0.3),
so several scales are run, and the paper's numbers are compared with ours AT THE PAPER'S ACCURACY: for each task,
our FID is read on our scale curve where our Acc equals the paper's (between the two scales around it). If the
protocol matches, that FID is close to the paper's FID.

Each test image is inverted once (its own c does not depend on the tag) and edited for its three tasks at every
scale. Output <out>/s<scale>/latent/<task>/<hq index>.png, the layout scripts/attdiff_gan_eval.py reads.

    python -m scripts.diffae_baseline_edit --diffae_dir ~/diffae                    # edit
    python -m scripts.diffae_baseline_edit --diffae_dir ~/diffae --summarize        # after scoring every scale
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from models.attdiff_gan import TAGS, TAG_TO_CELEBA, DiffAEAttrClassifier, ddim_generate, ddim_invert, load_diffae, \
    make_sampler
from scripts.attdiff_gan_edit import TASK_NAME, task_dir
from scripts.attdiff_gan_eval import ORDER, PAPER_DIFFAE
from training.train_attdiff_gan import FaceDataset, read_split


def summarize(out, scales, fid_ref):
    rows, pts = [], {}
    for s in scales:
        p = os.path.join(out, f's{s:g}', f'scores_{fid_ref}.json')
        if os.path.exists(p):
            pts[s] = json.load(open(p))['latent']
    if not pts:
        raise SystemExit(f'no {out}/s*/scores_{fid_ref}.json: score each scale first')
    lines = ['# DiffAE baseline: our protocol vs AttDiff-GAN Table II', '',
             '## Every scale (FID / Acc)', '',
             '| task | paper | ' + ' | '.join(f'scale {s:g}' for s in sorted(pts)) + ' |',
             '|---|---|' + '---|' * len(pts)]
    names = [TASK_NAME[o] for o in ORDER] + ['Average']
    for k, n in enumerate(names):
        pf, pa = PAPER_DIFFAE['latent'][k]
        cells = [f'{pts[s][n]["fid"]:.2f} / {pts[s][n]["acc"]:.2f}' if pts[s].get(n) else '--' for s in sorted(pts)]
        lines.append(f'| {n} | {pf:.2f} / {pa:.2f} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## At the paper\'s accuracy (our FID read on our scale curve, first crossing)', '',
              '| task | paper Acc | paper FID | our FID at that Acc | difference |', '|---|---|---|---|---|']
    diffs, per_task, need_smaller, need_larger = [], {}, False, False
    for k, n in enumerate(names[:-1]):
        pf, pa = PAPER_DIFFAE['latent'][k]
        curve = [(pts[s][n]['acc'], pts[s][n]['fid']) for s in sorted(pts) if pts[s].get(n)]
        val = None
        for (a0, f0), (a1, f1) in zip(curve, curve[1:]):
            if a0 <= pa <= a1 and a1 > a0:
                val = f0 + (pa - a0) / (a1 - a0) * (f1 - f0)
                break
        if val is None and curve and curve[0][0] >= pa:
            note, st = f'below our smallest scale (Acc {curve[0][0]:.1f} already): add a smaller scale', 'below'
            need_smaller = True
        elif val is None:
            note = f'not reached (our max Acc {max(a for a, _ in curve):.1f}): add a larger scale' if curve else 'no data'
            st = 'not_reached' if curve else 'no_data'
            need_larger = need_larger or bool(curve)
        else:
            diffs.append(val - pf)
            note, st = f'{val - pf:+.2f}', 'ok'
        per_task[n] = {'paper_acc': pa, 'paper_fid': pf, 'our_fid': val, 'status': st}
        lines.append(f'| {n} | {pa:.2f} | {pf:.2f} | {"--" if val is None else f"{val:.2f}"} | {note} |')
    if diffs:
        lines += ['', f'Mean FID difference over the {len(diffs)} tasks read: {sum(diffs) / len(diffs):+.2f} '
                  f'(mean |difference| {sum(abs(d) for d in diffs) / len(diffs):.2f}).']
    lines += ['', 'Close differences (a few FID points, no consistent sign) = our split, judge and FID measure like '
              'the paper\'s. A large consistent offset = the FID reference set or implementation differs '
              '(try scripts/attdiff_gan_eval.py --fid_ref all_test).']
    text = '\n'.join(lines) + '\n'
    print(text)
    open(os.path.join(out, f'calibration_{fid_ref}.md'), 'w').write(text)
    json.dump({'fid_ref': fid_ref, 'scales': sorted(pts), 'tasks': per_task, 'n_read': len(diffs),
               'mean_diff': sum(diffs) / len(diffs) if diffs else None,
               'mean_abs_diff': sum(abs(d) for d in diffs) / len(diffs) if diffs else None,
               'need_smaller': need_smaller, 'need_larger': need_larger},
              open(os.path.join(out, f'calibration_{fid_ref}.json'), 'w'), indent=1)
    print(f'saved {os.path.join(out, f"calibration_{fid_ref}.md")}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_root', default='./data/attdiff_celebahq')
    ap.add_argument('--diffae_dir', default='~/diffae')
    ap.add_argument('--diffae_ckpt', default=None)
    ap.add_argument('--cls_ckpt', default=None)
    ap.add_argument('--latent_pkl', default=None)
    ap.add_argument('--diffae_weights', default='ema', choices=['ema', 'model'])
    ap.add_argument('--scales', type=float, nargs='+', default=[0.2, 0.3, 0.4, 0.5])
    ap.add_argument('--steps', type=int, default=100, help='DDIM steps, inversion and generation')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--limit', type=int, default=None, help='first N test images (smoke test)')
    ap.add_argument('--fp16', action='store_true')
    ap.add_argument('--out', default='./output/attdiff_gan/diffae_baseline')
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--fid_ref', default='target_test')
    args = ap.parse_args()
    if args.summarize:
        return summarize(args.out, args.scales, args.fid_ref)
    dd = os.path.expanduser(args.diffae_dir)
    ckpt = os.path.expanduser(args.diffae_ckpt or os.path.join(dd, 'checkpoints/ffhq256_autoenc/last.ckpt'))
    cls = os.path.expanduser(args.cls_ckpt or os.path.join(dd, 'checkpoints/ffhq256_autoenc_cls/last.ckpt'))
    lat = os.path.expanduser(args.latent_pkl or os.path.join(dd, 'checkpoints/ffhq256_autoenc/latent.pkl'))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    unet, d = load_diffae(dd, ckpt, args.diffae_weights)
    unet = unet.to(device)
    C = DiffAEAttrClassifier(cls, lat).to(device)
    sampler = make_sampler(d, args.steps)
    dirs = {t: F.normalize(C.linear.weight[TAG_TO_CELEBA[t]], dim=0) for t in TAGS}

    paths, labels = read_split(args.data_root, 'test')
    ds = FaceDataset(paths, labels, flip=False)
    hq = [int(os.path.splitext(os.path.basename(p))[0]) for p in paths]
    ids_all = list(range(len(paths)))[:args.limit] if args.limit else list(range(len(paths)))
    json.dump({'scales': args.scales, 'steps': args.steps, 'diffae_weights': args.diffae_weights,
               'rule': 'z +/- scale*sqrt(512)*w/|w| (DiffAE manipulate notebook)', 'n_images': len(ids_all)},
              open(os.path.join(os.makedirs(args.out, exist_ok=True) or args.out, 'settings.json'), 'w'), indent=1)

    def target(k, s, tg):
        jt = 1 - int(labels[k, TAGS.index(tg)])
        return os.path.join(args.out, f's{s:g}', 'latent', task_dir(tg, jt), f'{hq[k]}.png'), jt

    t0, done = time.time(), 0
    print(f'{len(ids_all)} test images x 3 tasks x {len(args.scales)} scales, {args.steps} DDIM steps -> {args.out}')
    for b0 in range(0, len(ids_all), args.batch):
        ids = ids_all[b0:b0 + args.batch]
        if all(os.path.exists(target(k, s, tg)[0]) for k in ids for s in args.scales for tg in TAGS):
            continue
        x = torch.stack([ds[(k, 0, 0, 0)][0] for k in ids]).to(device)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=args.fp16 and device == 'cuda'):
            c0 = unet.encoder(x).float()
            xT = ddim_invert(sampler, unet, x, c0)
            z0 = (c0 - C.mean) / C.std
            for tg in TAGS:
                outs = [target(k, 0, tg) for k in ids]
                sign = torch.tensor([1.0 if jt == 1 else -1.0 for _, jt in outs], device=device)[:, None]
                for s in args.scales:
                    paths_s = [target(k, s, tg)[0] for k in ids]
                    if all(os.path.exists(p) for p in paths_s):
                        continue
                    c = (z0 + sign * s * math.sqrt(512) * dirs[tg][None]) * C.std + C.mean
                    img = ddim_generate(sampler, unet, xT, c)
                    for p, im in zip(paths_s, img.float()):
                        os.makedirs(os.path.dirname(p), exist_ok=True)
                        save_image((im.clamp(-1, 1) + 1) / 2, p)
        done += len(ids)
        print(f'  {b0 + len(ids)}/{len(ids_all)}  {(time.time() - t0) / done:.2f} s per image', flush=True)
    print(f'done: {args.out}')


if __name__ == '__main__':
    main()
