"""Why AttDiff-GAN's edits are weak on images although its training says the target is reached.

Training's acc_trg is DiffAE's LINEAR classifier C on the edited semantic code: crossing C's decision boundary is
enough to satisfy L_cls, but a code just past the boundary may hardly change the generated image. This measures,
on test images and without any diffusion sampling:

  * how far each edit moves the z-normalised code ALONG C's direction of the attribute, written as the equivalent
    DiffAE manipulation scale (DiffAE edits by z +/- scale * sqrt(512) * w/|w|; scripts/diffae_baseline_edit.py),
    next to the ResNet-18 accuracy our DiffAE baseline reached at that scale (its scores_<ref>.json files)
  * how much it moves the code in all other directions
  * C's probability of the target attribute before and after the edit
and saves a grid of the smoke edits (input | latent-guided | reference-guided) to look at.

    python -m scripts.attdiff_gan_diagnose --run output/attdiff_gan/paper
"""
import argparse
import glob
import json
import math
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.utils import make_grid
import torchvision.transforms.functional as TF

from models.attdiff_gan import TAGS, TAG_TO_CELEBA, AttDiffGAN, DiffAEAttrClassifier, blend, load_diffae
from scripts.attdiff_gan_edit import TASK_NAME, latest_weights, task_dir
from scripts.attdiff_gan_eval import ORDER
from training.train_attdiff_gan import FaceDataset, read_split


def diffae_curve(bdir, ref):
    """{task name: [(scale, judge acc %)]} from the DiffAE baseline's per-scale scores"""
    out = {}
    for d in glob.glob(os.path.join(bdir, 's*')):
        p = os.path.join(d, f'scores_{ref}.json')
        if not os.path.exists(p):
            continue
        s = float(os.path.basename(d)[1:])
        for t, v in json.load(open(p))['latent'].items():
            if v and t != 'Average':
                out.setdefault(t, []).append((s, v['acc']))
    return {t: sorted(v) for t, v in out.items()}


def interp(curve, x):
    if not curve:
        return None
    if x <= curve[0][0]:
        return curve[0][1] * max(x, 0) / curve[0][0]          # toward 0 % at scale 0 (a rough floor)
    for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
        if x0 <= x <= x1:
            return y0 + (x - x0) / (x1 - x0) * (y1 - y0)
    return curve[-1][1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True)
    ap.add_argument('--weights', default=None)
    ap.add_argument('--which', default='ema', choices=['ema', 'raw'])
    ap.add_argument('--alpha', type=float, default=0.9)
    ap.add_argument('--n', type=int, default=64, help='test images per task')
    ap.add_argument('--baseline', default='./output/attdiff_gan/diffae_baseline')
    ap.add_argument('--ref', default='all_test', help='which DiffAE scores to read the accuracy from')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    cfg = json.load(open(os.path.join(args.run, 'config.json')))
    mc = cfg['model_cfg']
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed); random.seed(args.seed)

    unet, _ = load_diffae(os.path.expanduser(cfg['diffae_dir']), os.path.expanduser(cfg['diffae_ckpt']),
                          cfg['diffae_weights'], img_size=mc['img_size'])
    enc = unet.encoder
    del unet
    net = AttDiffGAN(enc, img_size=mc['img_size'], style_dim=mc['style_dim'], d=mc['d'], heads=mc['heads'],
                     m_layers=mc['m_layers'], e_layers=mc['e_layers'], ff=mc['ff'], t_ch=mc['t_ch'],
                     t_blocks=mc['t_blocks'], cnn_ch=mc['cnn_ch']).to(device)
    wpath = args.weights or latest_weights(args.run)
    ck = torch.load(wpath, map_location='cpu', weights_only=False)
    net.load_trainable(ck['ema'] if args.which == 'ema' and ck.get('ema') else ck['net'])
    net.eval()
    C = DiffAEAttrClassifier(os.path.expanduser(cfg['cls_ckpt']), os.path.expanduser(cfg['latent_pkl']),
                             attr_idx=tuple(range(40))).to(device)
    paths, labels = read_split(cfg['data_root'], 'test')
    ds = FaceDataset(paths, labels, img_size=mc['img_size'], flip=False)
    curves = diffae_curve(args.baseline, args.ref)
    sq = math.sqrt(512)

    rows = []
    with torch.no_grad():
        for tg, jt in ORDER:
            i = TAGS.index(tg)
            k = TAG_TO_CELEBA[tg]
            sign = 1.0 if jt == 1 else -1.0
            w = F.normalize(C.linear.weight[k], dim=0)
            src = (labels[:, i] == 1 - jt).nonzero().flatten().tolist()[:args.n]
            refs = (labels[:, i] == jt).nonzero().flatten().tolist()
            x = torch.stack([ds[(j, 0, 0, 0)][0] for j in src]).to(device)
            f = net.F.features(x)
            c0 = net.F.head(f)
            u0 = (c0 - C.mean) / C.std
            res = {}
            for mode in ('latent', 'reference'):
                if mode == 'latent':
                    s = net.style_latent(x, i, jt)
                else:
                    y = torch.stack([ds[(random.choice(refs), 0, 0, 0)][0] for _ in src]).to(device)
                    s = net.style_ref(y, i)
                c = blend(net.F.head(net.F.translators[i](f, s)), c0, args.alpha)
                du = (c - C.mean) / C.std - u0
                along = sign * (du @ w)                                   # toward the target, in std units
                ortho = (du - (du @ w)[:, None] * w[None]).norm(dim=1)
                p0 = torch.sigmoid(C.linear(u0)[:, k]); p1 = torch.sigmoid(C.linear((c - C.mean) / C.std)[:, k])
                p0 = p0 if jt == 1 else 1 - p0
                p1 = p1 if jt == 1 else 1 - p1
                eq = (along / sq).median().item()
                res[mode] = dict(eq_scale=eq, eq_scale_mean=(along / sq).mean().item(),
                                 ortho=(ortho / sq).median().item(), p_before=p0.mean().item(),
                                 p_after=p1.mean().item(), c_acc=(p1 > 0.5).float().mean().item(),
                                 diffae_acc_at_eq=interp(curves.get(TASK_NAME[(tg, jt)]), eq))
            rows.append((TASK_NAME[(tg, jt)], res))

    L = ['# AttDiff-GAN diagnosis: how far the edits move the semantic code', '',
         f'weights `{wpath}` ({args.which}), alpha {args.alpha}, {args.n} test images per task. "scale" = movement along '
         'DiffAE classifier direction of the attribute, in the units of DiffAE own manipulation scale.', '',
         '| task | mode | equivalent DiffAE scale (median) | other directions | C prob before → after | C says reached | '
         'R18 acc of our DiffAE at that scale |', '|---|---|---|---|---|---|---|']
    for t, res in rows:
        for mode, r in res.items():
            da = '--' if r['diffae_acc_at_eq'] is None else f'{r["diffae_acc_at_eq"]:.0f}%'
            L.append(f'| {t} | {mode} | {r["eq_scale"]:.3f} | {r["ortho"]:.3f} | {r["p_before"]:.2f} → {r["p_after"]:.2f} | '
                     f'{r["c_acc"]:.0%} | {da} |')
    L += ['', 'Our DiffAE baseline reaches the paper\'s accuracy at about scale 0.15 to 0.3 (scores in ' + args.baseline +
          '). An equivalent scale well below that with C saying "reached" = the edits just cross the linear '
          'classifier\'s boundary: L_cls is satisfied without a visible change.']

    # grid of the smoke edits
    edirs = sorted(d for d in glob.glob(os.path.join(args.run, 'edits_*_ema_a0.9')) if os.path.isdir(d))
    if edirs:
        hq = {int(os.path.splitext(os.path.basename(p))[0]): j for j, p in enumerate(paths)}
        tiles = []
        for tg, jt in ORDER:
            ld = os.path.join(edirs[-1], 'latent', task_dir(tg, jt))
            fs = sorted(os.listdir(ld))[:4] if os.path.isdir(ld) else []
            for fn in fs:
                h = int(os.path.splitext(fn)[0])
                tiles.append((ds[(hq[h], 0, 0, 0)][0] + 1) / 2)
                for mode in ('latent', 'reference'):
                    p = os.path.join(edirs[-1], mode, task_dir(tg, jt), fn)
                    tiles.append(TF.to_tensor(Image.open(p).convert('RGB')) if os.path.exists(p)
                                 else torch.zeros_like(tiles[-1]))
        if tiles:
            gp = os.path.join(args.run, 'smoke_grid.jpg')
            g = make_grid(torch.stack(tiles), nrow=6, padding=4, pad_value=1.0)
            TF.to_pil_image(g.clamp(0, 1)).save(gp, quality=90)
            L += ['', f'Grid of the smoke edits: `{gp}`. Each row holds two images: input, latent-guided, reference-guided '
                  'side by side; rows in the order ' + ', '.join(TASK_NAME[o] for o in ORDER) + ' (two rows per task).']
    text = '\n'.join(L) + '\n'
    print(text)
    out = os.path.join(args.run, 'diagnosis.md')
    open(out, 'w').write(text)
    print(f'saved {out}')


if __name__ == '__main__':
    main()
