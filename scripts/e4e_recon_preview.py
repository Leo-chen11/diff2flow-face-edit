"""A few photos next to their e4e reconstructions G(e4e(photo)): the image every editor in this project edits.

Two sources:
  --images_dir DIR     aligned face photos (e.g. data/FFHQ): e4e is run on them now (256 x 256 input, as e4e expects)
  --from_latents       the latents already stored for training / evaluation (data/ffhq_e4e_latents.pth), test split
                       of data/ffhq.txt, decoded with G; the photo beside it is read from --image_root

Output (--out, default ./output/e4e_recon):
  recon_grid.jpg                 one row per face: photo | reconstruction   (every image shown at --size)
  <name>_photo.png, <name>_recon.png   the two images alone (the reconstruction at G's 1024 x 1024)
  latents.pth                    the W+ codes (n, 18, 512) and the names, to reuse

    python -m scripts.e4e_recon_preview --images_dir ./data/FFHQ --n 8
    python -m scripts.e4e_recon_preview --from_latents --n 8
"""
import argparse
import os
import random
import sys
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'models', 'stylegan2'))
sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw

IMG_EXTS = ('.jpg', '.jpeg', '.png')


def load_models(args, device, need_e4e):
    """e4e encoder + latent average (only when e4e runs) and the StyleGAN2 generator"""
    from models.stylegan2.model import Generator
    G = Generator(size=1024, style_dim=512, n_mlp=8)
    G.load_state_dict(torch.load(args.stygan2_weights, map_location='cpu')['g_ema'])
    G.to(device).eval().requires_grad_(False)
    e4e = latent_avg = None
    if need_e4e:
        from models.e4e import Encoder4Editing
        e4e = Encoder4Editing(num_layers=50, mode='ir_se', stylegan_size=1024,
                              checkpoint_path=args.e4e_weights).to(device).eval().requires_grad_(False)
        latent_avg = torch.load(args.e4e_weights, map_location='cpu')['latent_avg'].to(device)
    return e4e, latent_avg, G


def pick_images(images_dir, n, seed, recursive):
    root = Path(images_dir).expanduser()
    pat = '**/*' if recursive else '*'
    files = sorted(p for p in root.glob(pat) if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not files:
        raise SystemExit(f'no images in {root}')
    random.Random(seed).shuffle(files)
    return files[:n]


def pick_stored(args):
    import pandas as pd
    lat = torch.load(args.latent_file, map_location='cpu')
    paths = list(lat['paths'])
    test = set(pd.read_csv(args.index_file)['path'][pd.read_csv(args.index_file)['split'] == 1])
    idx = [i for i, p in enumerate(paths) if p in test]
    if not idx:
        raise SystemExit(f'no test-split faces of {args.index_file} in {args.latent_file}')
    random.Random(args.seed).shuffle(idx)
    idx = idx[:args.n]
    return [paths[i] for i in idx], lat['values'][idx].float()


@torch.no_grad()
def decode(G, w):
    return G([w], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)      # (B, 3, 1024, 1024) in [-1, 1]


def to_pil(x, size=None):
    im = TF.to_pil_image(((x.detach().cpu().float().clamp(-1, 1) + 1) / 2))
    return im.resize((size, size), Image.LANCZOS) if size else im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--images_dir', help='aligned face photos to invert with e4e now')
    src.add_argument('--from_latents', action='store_true', help='decode the stored e4e latents of the test faces')
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--recursive', action='store_true')
    ap.add_argument('--size', type=int, default=384, help='each image in the grid')
    ap.add_argument('--out', default='./output/e4e_recon')
    ap.add_argument('--e4e_weights', default='./data/e4e_ffhq_encode.pt')
    ap.add_argument('--stygan2_weights', default='./data/stylegan2-ffhq-config-f.pt')
    ap.add_argument('--latent_file', default='./data/ffhq_e4e_latents.pth')
    ap.add_argument('--index_file', default='./data/ffhq.txt')
    ap.add_argument('--image_root', default='./data/FFHQ')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    device = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    e4e, latent_avg, G = load_models(args, device, need_e4e=not args.from_latents)

    names, photos, ws = [], [], []
    if args.images_dir:
        for p in pick_images(args.images_dir, args.n, args.seed, args.recursive):
            im = Image.open(p).convert('RGB')
            x256 = TF.to_tensor(im.resize((256, 256), Image.LANCZOS))[None].to(device) * 2 - 1
            w = e4e(x256)
            if w.shape != (1, 18, 512):
                raise SystemExit(f'e4e returned {tuple(w.shape)}, expected (1, 18, 512): the input must be 256 x 256')
            ws.append((w + latent_avg).cpu())
            names.append(p.stem)
            photos.append(im)
        w_all = torch.cat(ws)
    else:
        paths, w_all = pick_stored(args)
        for p in paths:
            names.append(os.path.splitext(os.path.basename(p))[0])
            photos.append(Image.open(os.path.join(args.image_root, p)).convert('RGB'))

    recons = torch.cat([decode(G, w_all[i:i + 1].to(device)).cpu() for i in range(len(w_all))])
    S, pad, head = args.size, 6, 28
    grid = Image.new('RGB', (2 * S + 3 * pad, head + len(names) * (S + pad) + pad), 'white')
    dr = ImageDraw.Draw(grid)
    dr.text((pad, 8), 'photo', fill='black')
    dr.text((2 * pad + S, 8), 'e4e reconstruction G(e4e(photo))', fill='black')
    for r, (nm, ph, rc) in enumerate(zip(names, photos, recons)):
        y = head + r * (S + pad)
        grid.paste(ph.resize((S, S), Image.LANCZOS), (pad, y))
        grid.paste(to_pil(rc, S), (2 * pad + S, y))
        ph.save(os.path.join(args.out, f'{nm}_photo.png'))
        to_pil(rc).save(os.path.join(args.out, f'{nm}_recon.png'))
    grid.save(os.path.join(args.out, 'recon_grid.jpg'), quality=92)
    torch.save({'names': names, 'w': w_all}, os.path.join(args.out, 'latents.pth'))
    print(f'{len(names)} faces -> {args.out}/recon_grid.jpg  (names: {", ".join(names)})')


if __name__ == '__main__':
    main()
