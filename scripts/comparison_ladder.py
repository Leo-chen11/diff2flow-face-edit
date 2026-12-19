"""One table per metric of scripts/comparison_table.py's results: every method across the target
accuracies (e.g. R50 40 50 60 70 80 90 95%), from one or more of its output folders.

comparison_table.py writes one comparison_acc<target>.csv per --target_acc into its --out_dir, so
targets run at different times (e.g. 60 80 95 first, 40 50 70 90 later), or methods added later on the
same faces (e.g. one more baseline run on its own), sit in different folders; give all of them here.
They are merged per target and method: a method found at the same target in two folders is taken from
the last one given. Merge only runs on the same faces (same --face_set, --sample_offset,
--num_samples, --max_faces_per_attr): the folders' settings are printed and a mismatch is reported.

The default row is the mean over attributes, exactly as comparison_table.py's "Mean" table: a method
missing any attribute at a target (its curve does not reach it there, or it has no such attribute,
e.g. DeltaEdit's Young) gets "--". --attribute shows one attribute instead.

    python -m scripts.comparison_ladder output/comparison_orig_ours output/comparison_orig_ours_b
    python -m scripts.comparison_ladder output/comparison_orig_ours output/comparison_orig_ours_b --attribute Young
    python -m scripts.comparison_ladder ... --metrics id lpips fid clip_d --out comparison_ladder.md

Metrics (keys): acc acc_celeb id ssim lpips fid kid pres clip clip_d. No GPU, no model: it reads CSVs.
"""
import argparse
import ast
import csv
import glob
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def load_metrics():
    """METRICS of comparison_table.py (key, header, better, scale, decimals), read without importing it
    (that would load torch and every model)."""
    tree = ast.parse(open(os.path.join(HERE, 'comparison_table.py')).read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == 'METRICS' for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit('METRICS not found in scripts/comparison_table.py')


def read_folders(folders):
    """{target: {method: {attribute: {metric: value}}}}, the method order, the attributes."""
    data, methods, attrs, faces = {}, [], None, {}
    for d in folders:
        files = sorted(glob.glob(os.path.join(d, 'comparison_acc*.csv')))
        if not files:
            print(f'!! no comparison_acc*.csv in {d}')
        cfg = os.path.join(d, 'comparison.json')
        if os.path.exists(cfg):
            c = json.load(open(cfg))['config']
            print(f'{d}: model {c.get("checkpoint_dir")} @ {c.get("step")}, {c.get("num_faces")} faces, '
                  f'face set {c.get("face_set")}, targets {c.get("target_acc")}')
            attrs = attrs or c.get('attributes')
            faces[d] = (c.get('face_set'), c.get('sample_offset'), c.get('num_faces'), c.get('max_faces_per_attr'))
        for f in files:
            t = float(re.search(r'comparison_acc([0-9.]+)\.csv$', f).group(1))
            data.setdefault(t, {})
            for row in csv.DictReader(open(f)):
                m, a = row['method'], row['attribute']
                if m not in methods:
                    methods.append(m)
                data[t].setdefault(m, {})[a] = {k: v for k, v in row.items()}
    if len(set(faces.values())) > 1:
        print('!! the folders were not scored on the same faces (face set, offset, faces, cap): '
              + '; '.join(f'{d}: {v}' for d, v in faces.items()))
    return data, methods, attrs


def value(data, t, m, attr, attrs, key):
    """The metric at one target: one attribute, or the mean over attrs (None when any is missing)."""
    per = data.get(t, {}).get(m, {})
    names = [attr] if attr else attrs
    vals = []
    for a in names:
        v = per.get(a, {}).get(key, '')
        if v in ('', None):
            return None
        v = float(v)
        if math.isnan(v):
            return None
        vals.append(v)
    return sum(vals) / len(vals) if vals else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folders', nargs='+', help='comparison_table.py --out_dir folders')
    p.add_argument('--attribute', default=None, help='one attribute (e.g. Young) instead of the mean')
    p.add_argument('--metrics', nargs='+', default=['acc', 'id', 'ssim', 'lpips', 'fid', 'clip_d'])
    p.add_argument('--out', default=None, help='also write the tables to this .md file')
    args = p.parse_args()

    metrics = {k: (h, b, s, dec) for k, h, b, s, dec in load_metrics()}
    bad = [k for k in args.metrics if k not in metrics]
    if bad:
        raise SystemExit(f'unknown metrics {bad}; known: {" ".join(metrics)}')
    data, methods, attrs = read_folders(args.folders)
    if not data:
        raise SystemExit('nothing read')
    if attrs is None:   # no comparison.json: every attribute seen
        attrs = sorted({a for t in data.values() for m in t.values() for a in m})
    targets = sorted(data)
    scope = args.attribute or 'mean over ' + ', '.join(attrs)

    out = [f'# comparison_table.py results across target accuracies ({scope})', '',
           '`--` = not measured at that target (a missing attribute, or the curve does not reach it). '
           'Acc is the matched quantity: read the other metrics only where it is close to the target.', '']
    for k in args.metrics:
        h, better, scale, dec = metrics[k]
        arrow = {1: ' (higher is better)', -1: ' (lower is better)'}.get(better, '')
        out += [f'## {h}{arrow}', '',
                '| Method | ' + ' | '.join(f'R50 {t:g}%' for t in targets) + ' |',
                '|---|' + '---|' * len(targets)]
        for m in methods:
            cells = []
            for t in targets:
                v = value(data, t, m, args.attribute, attrs, k)
                cells.append('--' if v is None else f'{v * scale:.{dec}f}')
            out.append(f'| {m} | ' + ' | '.join(cells) + ' |')
        out.append('')
    text = '\n'.join(out)
    print('\n' + text)
    if args.out:
        with open(args.out, 'w') as f:
            f.write(text + '\n')
        print(f'saved {args.out}')


if __name__ == '__main__':
    main()
