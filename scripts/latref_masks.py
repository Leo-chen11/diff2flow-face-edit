"""Face-parsing masks for LatRef-Diff (scripts/latref_run.py), in this project's environment.

LatRef-Diff's mask branch (the official default, manipulate.py use_mask = True) reads a 512 x 512 19-class label map
of the source in CelebAMask-HQ's label order -- diffusion/base.py get_face_mask_test keeps labels
1 skin, 2 nose, 4/5 eyes, 6/7 brows, 8/9 ears, 10 mouth, 11/12 lips, 13 hair, 17 neck -- like the example
imgs/10912.png the repository ships. This project's parser (common/face_parser.py, BiSeNet, ./data/parsing_bisenet.pth)
has the same 19 classes in face-parsing.PyTorch's order, so its argmax is relabelled with BISENET_TO_CELEBAMASK.

    python -m scripts.latref_masks --images_dir ./output/latref
        one <images_dir>/masks/<face>.png per exported source that LatRef-Diff edits (Male, Young, Smiling)
    python -m scripts.latref_masks --check ~/LatRef-Diff
        parse the repository's example photo imgs/10912.jpg and compare with its own mask imgs/10912.png:
        per-class IoU and the IoU of the region LatRef-Diff actually uses (the union above). This checks the
        relabelling; the example mask is CelebAMask-HQ's hand annotation, so a parser reaches a high IoU on the
        region, not 100%.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from common.face_parser import FaceParser

# face-parsing.PyTorch / facexlib BiSeNet: 0 bg, 1 skin, 2 l_brow, 3 r_brow, 4 l_eye, 5 r_eye, 6 eye_g, 7 l_ear,
# 8 r_ear, 9 ear_r, 10 nose, 11 mouth, 12 u_lip, 13 l_lip, 14 neck, 15 neck_l, 16 cloth, 17 hair, 18 hat
# CelebAMask-HQ (LatRef-Diff): 0 bg, 1 skin, 2 nose, 3 eye_g, 4 l_eye, 5 r_eye, 6 l_brow, 7 r_brow, 8 l_ear,
# 9 r_ear, 10 mouth, 11 u_lip, 12 l_lip, 13 hair, 14 hat, 15 ear_r, 16 neck_l, 17 neck, 18 cloth
BISENET_TO_CELEBAMASK = [0, 1, 6, 7, 4, 5, 3, 8, 9, 15, 2, 10, 11, 12, 17, 16, 18, 13, 14]
CELEBAMASK_NAMES = ['bg', 'skin', 'nose', 'eye_g', 'l_eye', 'r_eye', 'l_brow', 'r_brow', 'l_ear', 'r_ear', 'mouth',
                    'u_lip', 'l_lip', 'hair', 'hat', 'ear_r', 'neck_l', 'neck', 'cloth']
LATREF_FACE = [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 17]       # diffusion/base.py get_face_mask_test
LATREF_ATTRS = ('Male', 'Young', 'Smiling')


@torch.no_grad()
def parse_512(parser, img, device):
    """PIL RGB image -> 512 x 512 uint8 label map in CelebAMask-HQ order."""
    x = torch.from_numpy(np.array(img.convert('RGB'))).permute(2, 0, 1).float().div(255)[None].to(device)
    if x.shape[-1] != 512 or x.shape[-2] != 512:
        x = F.interpolate(x, (512, 512), mode='bilinear', align_corners=False, antialias=True)
    seg = parser.net((x - parser.mean) / parser.std).argmax(dim=1)[0]
    lut = torch.tensor(BISENET_TO_CELEBAMASK, device=seg.device)
    return lut[seg].to(torch.uint8).cpu().numpy()


def check(parser, latref_dir, device):
    photo = os.path.join(latref_dir, 'imgs', '10912.jpg')
    ref = np.array(Image.open(os.path.join(latref_dir, 'imgs', '10912.png')))
    ours = parse_512(parser, Image.open(photo), device)
    print(f'{photo}: our parsing vs the repository\'s mask (CelebAMask-HQ annotation), 512 x 512')
    print(f'  {"class":<8} {"IoU":>6}  pixels(theirs / ours)')
    for c in range(19):
        a, b = ref == c, ours == c
        if a.sum() == 0 and b.sum() == 0:
            continue
        iou = (a & b).sum() / max((a | b).sum(), 1)
        print(f'  {c:>2} {CELEBAMASK_NAMES[c]:<5} {iou:6.3f}  {a.sum()} / {b.sum()}')
    a, b = np.isin(ref, LATREF_FACE), np.isin(ours, LATREF_FACE)
    iou = (a & b).sum() / (a | b).sum()
    print(f'  region LatRef-Diff edits inside (labels {LATREF_FACE}): IoU {iou:.3f}')
    print('  PASS' if iou > 0.9 else '  CHECK: the region IoU is low -- send this printout')
    vis = np.concatenate([np.isin(ref, LATREF_FACE), np.isin(ours, LATREF_FACE)], axis=1).astype(np.uint8) * 255
    out = './output/latref_check/mask_region_theirs_ours.png'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    Image.fromarray(vis).save(out)
    print(f'  the two regions side by side: {out}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--images_dir', default='./output/latref')
    p.add_argument('--face_parser_weights', default='./data/parsing_bisenet.pth')
    p.add_argument('--check', default=None, metavar='LATREF_DIR', help='compare with the repository\'s example mask')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()

    if not os.path.exists(args.face_parser_weights):
        raise SystemExit(f'no {args.face_parser_weights} (the BiSeNet weights the evaluation already uses)')
    parser = FaceParser(weights_path=args.face_parser_weights).to(args.device).eval()
    if args.check:
        return check(parser, os.path.expanduser(args.check), args.device)

    man_path = os.path.join(args.images_dir, 'manifest.json')
    if not os.path.exists(man_path):
        raise SystemExit(f'no {man_path}: export the faces first (scripts/editing_curves.py --method images '
                         f'--images_export --only_attrs 20 39 31 --images_dir {args.images_dir})')
    faces = sorted({e['face'] for e in json.load(open(man_path))['entries'] if e['attribute'] in LATREF_ATTRS})
    out_dir = os.path.join(args.images_dir, 'masks')
    os.makedirs(out_dir, exist_ok=True)
    made, empty = 0, []
    for f in faces:
        fp = os.path.join(out_dir, f'{f}.png')
        if os.path.exists(fp) and not args.overwrite:
            continue
        lab = parse_512(parser, Image.open(os.path.join(args.images_dir, 'sources', f'{f}.png')), args.device)
        if not np.isin(lab, LATREF_FACE).any():
            empty.append(f)
        Image.fromarray(lab).save(fp)
        made += 1
    print(f'{len(faces)} sources, {made} masks written to {out_dir}')
    if empty:
        print(f'[note] {len(empty)} masks have no face label (LatRef-Diff then blends nothing back): {empty[:10]}')


if __name__ == '__main__':
    main()
