"""Edit the CelebA-HQ test split with a trained AttDiff-GAN (Algorithm 1) for the paper's six tasks:
+Smile -Smile +Young -Young +Male -Male, each on the test images that do not / do have the attribute.

Per image and tag: s_ij = E_i(x), c_ij = F_i(x, s_ij), x_T = cDDIM inversion with c_ij (eq. 1), done once and
shared by the two guidance modes:
  latent     s_ij' = M_ij'(z, x), z ~ N(0, I)            (Table II)
  reference  s_ij' = E_i(y), y a random test image with attribute j'   (Table III; the pairing is saved)
then c_ij' = F_i(x, s_ij') and generation from x_T with c_ij' (eq. 2).

Released-code settings, both default here: 100 DDIM steps (T_eval of its ffhq256 template), the codes blended
c0 + 0.9 (c - c0) toward DiffAE's unedited code c0 (--alpha; the paper writes 1.0), and the CelebAMask-HQ face mask
(on by default, --no_mask; outside the face -- background, eyeglasses, hat, clothes ... -- is reset to the
noised input at DDIM step indices 4 and 3, 0 being the last step).
Output: <out>/<mode>/<task>/<hq index>.png (256 x 256) and <out>/manifest.json. Resumable.

    python -m scripts.attdiff_gan_edit --run output/attdiff_gan/paper --limit 16    # smoke: 16 images per task
    python -m scripts.attdiff_gan_edit --run output/attdiff_gan/paper
"""
import argparse
import glob
import json
import os
import random
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image
from torchvision.utils import save_image

from models.attdiff_gan import (TAGS, AttDiffGAN, ddim_generate, ddim_invert, face_mask_from_labels, load_diffae,
                                make_sampler, semantic_codes)
from training.train_attdiff_gan import FaceDataset, read_split

TASK_NAME = {('Smiling', 1): '+Smile', ('Smiling', 0): '-Smile', ('Young', 1): '+Young', ('Young', 0): '-Young',
             ('Male', 1): '+Male', ('Male', 0): '-Male'}


def task_dir(tag, jt):
    return f'{"add" if jt == 1 else "remove"}_{tag}'


def latest_weights(run):
    w = sorted(glob.glob(os.path.join(run, 'weights_*.pt')))
    if not w:
        raise SystemExit(f'no weights_*.pt in {run}')
    return w[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True, help='training output folder')
    ap.add_argument('--weights', default=None, help='default: the latest <run>/weights_*.pt')
    ap.add_argument('--which', default='ema', choices=['ema', 'raw'])
    ap.add_argument('--data_root', default=None, help='default: the training run\'s')
    ap.add_argument('--diffae_dir', default=None)
    ap.add_argument('--diffae_ckpt', default=None)
    ap.add_argument('--diffae_weights', default=None, choices=['ema', 'model'])
    ap.add_argument('--steps', type=int, default=100, help='DDIM steps for inversion and for generation')
    ap.add_argument('--alpha', type=float, default=0.9, help='code blend toward c0 (released code 0.9, paper 1.0)')
    ap.add_argument('--no_mask', action='store_true', help='plain generation, without the face-mask step')
    ap.add_argument('--modes', nargs='+', default=['latent', 'reference'], choices=['latent', 'reference'])
    ap.add_argument('--tags', nargs='+', default=TAGS, choices=TAGS)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--limit', type=int, default=None, help='first N source images per task (smoke test)')
    ap.add_argument('--fp16', action='store_true', help='UNet in fp16 autocast (faster; not the released setting)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None, help='default <run>/edits_<weights>_<which>_a<alpha>[_nomask]')
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.run, 'config.json')))
    for k in ('data_root', 'diffae_dir', 'diffae_ckpt', 'diffae_weights'):
        if getattr(args, k) is None:
            setattr(args, k, cfg[k])
    wpath = args.weights or latest_weights(args.run)
    tag = os.path.splitext(os.path.basename(wpath))[0].replace('weights_', 's')
    out = args.out or os.path.join(args.run, f'edits_{tag}_{args.which}_a{args.alpha:g}' + ('_nomask' if args.no_mask else ''))
    os.makedirs(out, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    unet, d = load_diffae(os.path.expanduser(args.diffae_dir), os.path.expanduser(args.diffae_ckpt), args.diffae_weights,
                          img_size=cfg['model_cfg']['img_size'])
    unet = unet.to(device)
    mc = cfg['model_cfg']
    net = AttDiffGAN(unet.encoder, img_size=mc['img_size'], style_dim=mc['style_dim'], d=mc['d'], heads=mc['heads'],
                     m_layers=mc['m_layers'], e_layers=mc['e_layers'], ff=mc['ff'], t_ch=mc['t_ch'],
                     t_blocks=mc['t_blocks'], cnn_ch=mc['cnn_ch']).to(device)
    ck = torch.load(wpath, map_location='cpu', weights_only=False)
    sd = ck['ema'] if args.which == 'ema' else ck['net']
    if sd is None:
        raise SystemExit(f'{wpath} has no EMA weights: --which raw')
    net.load_trainable(sd)
    net.eval()
    sampler = make_sampler(d, args.steps)
    print(f'weights {wpath} ({args.which}, step {ck["step"]}), {args.steps} DDIM steps, alpha {args.alpha}, '
          f'mask {"off" if args.no_mask else "on"} -> {out}')

    paths, labels = read_split(args.data_root, 'test')
    ds = FaceDataset(paths, labels, img_size=mc['img_size'], flip=False)
    hq = [int(os.path.splitext(os.path.basename(p))[0]) for p in paths]
    mask_dir = os.path.join(args.data_root, 'test', 'masks')
    if not args.no_mask and not os.path.isdir(mask_dir):
        raise SystemExit(f'no {mask_dir} (scripts/attdiff_gan_prepare.py composes it; or --no_mask)')
    man_path = os.path.join(out, 'manifest.json')
    manifest = json.load(open(man_path)) if os.path.exists(man_path) else {}
    manifest['settings'] = {'weights': wpath, 'which': args.which, 'step': ck['step'], 'steps': args.steps,
                            'alpha': args.alpha, 'mask': not args.no_mask, 'seed': args.seed}

    def autocast():
        return torch.autocast('cuda', dtype=torch.float16, enabled=args.fp16 and device == 'cuda')

    t_start, n_done = time.time(), 0
    for tg in args.tags:
        i = TAGS.index(tg)
        for j in (0, 1):
            jt = 1 - j
            tname = task_dir(tg, jt)
            src = (labels[:, i] == j).nonzero().flatten().tolist()
            refs = (labels[:, i] == jt).nonzero().flatten().tolist()
            if args.limit:
                src = src[:args.limit]
            rng = random.Random(f'{args.seed}-{tname}')
            ref_of = {k: rng.choice(refs) for k in src}       # fixed pairing, saved
            manifest.setdefault('reference_pairs', {})[tname] = {str(hq[k]): hq[r] for k, r in ref_of.items()}
            for m in args.modes:
                os.makedirs(os.path.join(out, m, tname), exist_ok=True)
            print(f'{TASK_NAME[(tg, jt)]} ({tname}): {len(src)} images', flush=True)
            for b0 in range(0, len(src), args.batch):
                ids = src[b0:b0 + args.batch]
                todo = [m for m in args.modes
                        if not all(os.path.exists(os.path.join(out, m, tname, f'{hq[k]}.png')) for k in ids)]
                if not todo:
                    continue
                g = torch.Generator(device='cpu').manual_seed(zlib.crc32(f'{args.seed}-{tname}-{b0}'.encode()))
                x = torch.stack([ds[(k, 0, 0, 0)][0] for k in ids]).to(device)
                mask = None
                if not args.no_mask:
                    lab = torch.from_numpy(np.stack([np.array(Image.open(os.path.join(mask_dir, f'{hq[k]}.png')))
                                                     for k in ids])).to(device)
                    mask = face_mask_from_labels(lab, x.size(-1))
                with torch.no_grad(), autocast():
                    s_inv = net.style_ref(x, i)
                    c_inv, _ = semantic_codes(net, x, i, s_inv, s_inv, args.alpha)
                    xT = ddim_invert(sampler, unet, x, c_inv)
                    for m in todo:
                        if m == 'latent':
                            z = torch.randn(len(ids), 4, 32, generator=g).to(device)
                            s_trg = net.style_latent(x, i, jt, z=z)
                        else:
                            y = torch.stack([ds[(ref_of[k], 0, 0, 0)][0] for k in ids]).to(device)
                            s_trg = net.style_ref(y, i)
                        _, c_trg = semantic_codes(net, x, i, s_inv, s_trg, args.alpha)
                        torch.manual_seed(g.initial_seed())          # the mask step's noise
                        img = ddim_generate(sampler, unet, xT, c_trg, x0=x, mask=mask)
                        for k, im in zip(ids, img.float()):
                            save_image((im.clamp(-1, 1) + 1) / 2, os.path.join(out, m, tname, f'{hq[k]}.png'))
                n_done += len(ids)
                el = time.time() - t_start
                print(f'  {b0 + len(ids)}/{len(src)}  {el / n_done:.2f} s per image (all modes)', flush=True)
            json.dump(manifest, open(man_path, 'w'), indent=1)
    json.dump(manifest, open(man_path, 'w'), indent=1)
    print(f'done: {out}')


if __name__ == '__main__':
    main()
