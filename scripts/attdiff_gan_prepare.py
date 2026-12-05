"""CelebA-HQ split, labels and parsing masks for the AttDiff-GAN reproduction (docs/attdiff_gan_reproduction.md).

AttDiff-GAN (like VecGAN++ / SDGAN / HiSD before it) trains on 27,176 CelebA-HQ images and tests on 2,824. That is
CelebA's official partition carried over to CelebA-HQ: train + val (24,183 + 2,993) for training, test (2,824) for
testing, through CelebAMask-HQ's CelebA-HQ-to-CelebA-mapping.txt. This script rebuilds it and checks the counts.

Input
  --celebamask_hq  the CelebAMask-HQ folder: CelebA-HQ-img/ (0.jpg ... 29999.jpg), CelebAMask-HQ-attribute-anno.txt,
                   CelebA-HQ-to-CelebA-mapping.txt, and (for the masked generation) CelebAMask-HQ-mask-anno/
  --partition      CelebA's list_eval_partition.txt ("000001.jpg 0") or the Kaggle list_eval_partition.csv
Output (--out, default ./data/attdiff_celebahq)
  train/images/ (links), train/attributes.txt      27,176 images, CelebAMask-HQ attribute layout
  test/images/  (links), test/attributes.txt       2,824 images
  test/masks/<idx>.png                             512 x 512 label maps composed from the part masks
                                                   (CelebAMask-HQ's own g_mask.py rule), for the masked generation
  split.json

The attribute layout is the one scripts/train_attr_classifier.py reads, so the ResNet-18 judge of the paper's Acc
column trains on exactly this train split:
    python -m scripts.train_attr_classifier --backbone r18 --train_dir data/attdiff_celebahq/train \
        --val_dir data/attdiff_celebahq/test --out data/attdiff_r18_judge.pth
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def read_partition(path):
    part = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            toks = line.strip().replace(',', ' ').split()
            if len(toks) != 2 or not toks[1].isdigit():
                continue                                  # header of the csv
            part[toks[0]] = int(toks[1])
    if not part:
        raise SystemExit(f'{path}: no "<file> <0|1|2>" rows')
    return part


def read_mapping(path):
    """CelebA-HQ index -> CelebA file name"""
    m = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            toks = line.split()
            if len(toks) >= 3 and toks[0].isdigit():
                m[int(toks[0])] = toks[2]
    if len(m) != 30000:
        raise SystemExit(f'{path}: {len(m)} rows (expected 30000)')
    return m


def link(src, dst, mode):
    if os.path.lexists(dst):
        return
    if mode == 'symlink':
        os.symlink(os.path.abspath(src), dst)
    else:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--celebamask_hq', required=True)
    ap.add_argument('--partition', required=True)
    ap.add_argument('--out', default='./data/attdiff_celebahq')
    ap.add_argument('--link', default='symlink', choices=['symlink', 'copy'])
    ap.add_argument('--no_masks', action='store_true', help='skip composing the test parsing masks')
    args = ap.parse_args()

    root = os.path.expanduser(args.celebamask_hq)
    img_dir = os.path.join(root, 'CelebA-HQ-img')
    anno = os.path.join(root, 'CelebAMask-HQ-attribute-anno.txt')
    for p in (img_dir, anno, os.path.join(root, 'CelebA-HQ-to-CelebA-mapping.txt')):
        if not os.path.exists(p):
            raise SystemExit(f'missing {p}')
    part = read_partition(os.path.expanduser(args.partition))
    mapping = read_mapping(os.path.join(root, 'CelebA-HQ-to-CelebA-mapping.txt'))

    lines = open(anno, encoding='utf-8').read().splitlines()
    header = lines[1]
    rows = {int(os.path.splitext(l.split()[0])[0]): l for l in lines[2:] if l.strip()}
    if len(rows) != 30000:
        raise SystemExit(f'{anno}: {len(rows)} rows (expected 30000)')

    split = {'train': [], 'test': []}
    for idx in range(30000):
        p = part.get(mapping[idx])
        if p is None:
            raise SystemExit(f'{mapping[idx]} (CelebA-HQ {idx}) is not in {args.partition}')
        split['test' if p == 2 else 'train'].append(idx)
    n_tr, n_te = len(split['train']), len(split['test'])
    print(f'train {n_tr} (paper 27,176), test {n_te} (paper 2,824)')
    if (n_tr, n_te) != (27176, 2824):
        print('!! the counts differ from the paper: check the partition file')

    out = os.path.expanduser(args.out)
    for name, ids in split.items():
        d = os.path.join(out, name, 'images')
        os.makedirs(d, exist_ok=True)
        for idx in ids:
            src = os.path.join(img_dir, f'{idx}.jpg')
            if not os.path.exists(src):
                raise SystemExit(f'missing {src}')
            link(src, os.path.join(d, f'{idx}.jpg'), args.link)
        with open(os.path.join(out, name, 'attributes.txt'), 'w', encoding='utf-8') as f:
            f.write(f'{len(ids)}\n{header}\n' + '\n'.join(rows[i] for i in ids) + '\n')
        print(f'  {name}: {len(ids)} images -> {os.path.join(out, name)}')

    mask_root = os.path.join(root, 'CelebAMask-HQ-mask-anno')
    if not args.no_masks:
        if not os.path.isdir(mask_root):
            print(f'no {mask_root}: masks skipped (the masked generation needs them)')
        else:
            import numpy as np
            from PIL import Image
            from models.attdiff_gan import mask_labels_from_parts
            md = os.path.join(out, 'test', 'masks')
            os.makedirs(md, exist_ok=True)
            for k, idx in enumerate(split['test']):
                p = os.path.join(md, f'{idx}.png')
                if not os.path.exists(p):
                    Image.fromarray(mask_labels_from_parts(mask_root, idx)).save(p)
                if (k + 1) % 500 == 0:
                    print(f'  masks {k + 1}/{n_te}')
            print(f'  test masks -> {md}')
    json.dump({'train': split['train'], 'test': split['test'], 'counts': {'train': n_tr, 'test': n_te}},
              open(os.path.join(out, 'split.json'), 'w'))
    print(f'saved {os.path.join(out, "split.json")}')


if __name__ == '__main__':
    main()
