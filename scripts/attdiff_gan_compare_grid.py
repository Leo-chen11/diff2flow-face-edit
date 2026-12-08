"""Side-by-side images of the AttDiff-GAN reproduction, one figure per task: the same test faces in rows, columns
input | DiffAE at two scales | each AttDiff-GAN run's latent- and reference-guided edit. All the images already
exist (the DiffAE baseline's edits, each run's smoke edits); nothing is generated here.

    python -m scripts.attdiff_gan_compare_grid
    python -m scripts.attdiff_gan_compare_grid --runs v1=output/attdiff_gan/v1_paper_literal v2=output/attdiff_gan/paper --k 4
Output: <out>/compare_<task>.jpg (default out: output/attdiff_gan/compare)
"""
import argparse
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw, ImageFont

from scripts.attdiff_gan_edit import TASK_NAME, task_dir
from scripts.attdiff_gan_eval import ORDER
from training.train_attdiff_gan import read_split


def font(size):
    for p in ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def edits_dir(run):
    c = sorted(d for d in glob.glob(os.path.join(run, 'edits_*_ema_a0.9')) if os.path.isdir(d))
    return c[-1] if c else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_root', default='./data/attdiff_celebahq')
    ap.add_argument('--baseline', default='./output/attdiff_gan/diffae_baseline')
    ap.add_argument('--scales', nargs='+', default=['0.2', '0.3'], help='DiffAE scales to show')
    ap.add_argument('--runs', nargs='+', default=['v1=output/attdiff_gan/v1_paper_literal', 'v2=output/attdiff_gan/paper'])
    ap.add_argument('--k', type=int, default=4, help='faces per task')
    ap.add_argument('--size', type=int, default=192)
    ap.add_argument('--out', default='./output/attdiff_gan/compare')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    paths, _ = read_split(args.data_root, 'test')
    photo = {os.path.splitext(os.path.basename(p))[0]: p for p in paths}
    runs = [(r.split('=', 1)[0], edits_dir(r.split('=', 1)[1])) for r in args.runs]
    for name, d in runs:
        print(f'{name}: {d or "no edits_*_ema_a0.9 folder (run its smoke edit first)"}')
    cols = [('input', None)] + [(f'DiffAE {s}', ('diffae', s)) for s in args.scales]
    for name, d in runs:
        if d:
            cols += [(f'{name} latent', (d, 'latent')), (f'{name} reference', (d, 'reference'))]
    S, pad, head = args.size, 6, 34
    f_head, f_title = font(17), font(22)
    for tg, jt in ORDER:
        td = task_dir(tg, jt)
        ref_d = runs[0][1] or (runs[-1][1] if runs else None)
        src = os.path.join(ref_d, 'latent', td) if ref_d else os.path.join(args.baseline, f's{args.scales[0]}', 'latent', td)
        if not os.path.isdir(src):
            print(f'skip {TASK_NAME[(tg, jt)]}: no {src}')
            continue
        names = sorted(os.listdir(src))[:args.k]
        W = len(cols) * (S + pad) + pad
        H = head + 40 + len(names) * (S + pad) + pad
        canvas = Image.new('RGB', (W, H), 'white')
        dr = ImageDraw.Draw(canvas)
        dr.text((pad, 6), f'{TASK_NAME[(tg, jt)]}   (each row: the same test face)', fill='black', font=f_title)
        for c, (label, _) in enumerate(cols):
            dr.text((pad + c * (S + pad), head + 10), label, fill='black', font=f_head)
        for r, fn in enumerate(names):
            hq = os.path.splitext(fn)[0]
            y = head + 40 + r * (S + pad)
            for c, (label, spec) in enumerate(cols):
                if spec is None:
                    p = photo.get(hq)
                elif spec[0] == 'diffae':
                    p = os.path.join(args.baseline, f's{spec[1]}', 'latent', td, fn)
                else:
                    p = os.path.join(spec[0], spec[1], td, fn)
                x = pad + c * (S + pad)
                if p and os.path.exists(p):
                    canvas.paste(Image.open(p).convert('RGB').resize((S, S), Image.LANCZOS), (x, y))
                else:
                    dr.rectangle([x, y, x + S, y + S], outline='gray')
                    dr.text((x + 10, y + S // 2), 'missing', fill='gray', font=f_head)
        out = os.path.join(args.out, f'compare_{td}.jpg')
        canvas.save(out, quality=90)
        print(f'saved {out}')


if __name__ == '__main__':
    main()
