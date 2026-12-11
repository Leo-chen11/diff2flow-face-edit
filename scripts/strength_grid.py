"""One picture of an image-space editor's trial (scripts/hedit_run.py, flowedit_run.py, latref_run.py,
fluxspace_run.py): a row per face x attribute x direction -- the exported source, then every strength the editor
made (s0, the floor, first) -- to choose the strengths of the full run. Several --images_dir stack their rows (a
variant beside the main run); a row is drawn when the folder has at least one edit of it.

    python scripts/strength_grid.py --images_dir ./output/fluxspace
    python scripts/strength_grid.py --images_dir ./output/fluxspace ./output/fluxspace_rc0 --directions remove

Plain python + Pillow: any of the environments runs it. Writes <Desktop>/<folder>_grid.jpg unless --out.
"""
import argparse
import json
import os
import subprocess

from PIL import Image, ImageDraw


def strengths_in(d):
    out = set()
    root = os.path.join(d, 'edits')
    for a in os.listdir(root) if os.path.isdir(root) else []:
        for s in os.listdir(os.path.join(root, a)):
            if s.startswith('s'):
                try:
                    out.add(float(s[1:]))
                except ValueError:
                    pass
    return sorted(out)


def desktop():
    try:
        d = subprocess.run(['xdg-user-dir', 'DESKTOP'], capture_output=True, text=True).stdout.strip()
    except OSError:
        d = ''
    for c in (d, os.path.expanduser('~/Desktop'), os.path.expanduser('~')):
        if c and os.path.isdir(c):
            return c
    return '.'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--images_dir', nargs='+', required=True)
    p.add_argument('--strengths', nargs='+', type=float, default=None, help='default: every s<x> folder found')
    p.add_argument('--per_dir', type=int, default=1, help='rows per attribute x direction and folder')
    p.add_argument('--attributes', nargs='+', default=None)
    p.add_argument('--directions', nargs='+', choices=['add', 'remove'], default=None)
    p.add_argument('--tile', type=int, default=160)
    p.add_argument('--out', default=None)
    args = p.parse_args()

    fmt = lambda s: f'{s:g}'   # noqa: E731  (the editors' folder names: s0, s1.5, s12)
    strengths = args.strengths or sorted(set().union(*(strengths_in(d) for d in args.images_dir)))
    cols = ['src'] + [fmt(s) for s in strengths]
    rows = []
    for d in args.images_dir:
        tag = os.path.basename(os.path.normpath(d))
        seen = {}
        for e in json.load(open(os.path.join(d, 'manifest.json')))['entries']:
            if args.attributes and e['attribute'] not in args.attributes:
                continue
            if args.directions and e['direction'] not in args.directions:
                continue
            paths = [os.path.join(d, 'sources', f'{e["face"]}.png')] + \
                    [os.path.join(d, 'edits', e['attribute'], f's{c}', f'{e["face"]}.png') for c in cols[1:]]
            k = (e['attribute'], e['direction'])
            if seen.get(k, 0) >= args.per_dir or not any(os.path.exists(x) for x in paths[1:]):
                continue
            seen[k] = seen.get(k, 0) + 1
            label = f'{tag} {e["attribute"]} {e["direction"]} #{e["face"]}' if len(args.images_dir) > 1 else \
                f'{e["attribute"]} {e["direction"]} #{e["face"]}'
            rows.append((label, paths))
    if not rows:
        raise SystemExit('no edited images found')
    T = args.tile
    grid = Image.new('RGB', (T * len(cols), T * len(rows)), 'white')
    dr = ImageDraw.Draw(grid)
    for r, (label, paths) in enumerate(rows):
        for c, (name, path) in enumerate(zip(cols, paths)):
            if os.path.exists(path):
                grid.paste(Image.open(path).convert('RGB').resize((T, T), Image.LANCZOS), (c * T, r * T))
            txt = label if c == 0 else ('s' + name)
            dr.rectangle([c * T, r * T, c * T + 7 * len(txt) + 6, r * T + 14], fill='black')
            dr.text((c * T + 3, r * T + 2), txt, fill='yellow')
    out = args.out or os.path.join(desktop(), os.path.basename(os.path.normpath(args.images_dir[0])) + '_grid.jpg')
    grid.save(out, quality=92)
    print(f'{len(rows)} rows x {len(cols)} columns -> {out}')


if __name__ == '__main__':
    main()
