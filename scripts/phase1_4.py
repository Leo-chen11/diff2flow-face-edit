"""Paired K=12 bank diagnostics on development faces. No training or checkpoint needed."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from common.bank_data import manifest, read_split, require_split
from scripts.compare_direction_banks import compare, directions

ATTRS = {15: 'Eyeglasses', 20: 'Male', 39: 'Young', 31: 'Smiling', 5: 'Bangs'}
SCALES = (0.5, 1., 1.5, 2.)


def geometry(old, new, split):
    require_split(new, split)
    for bank in (old, new):
        if (list(bank['attribute_index']) != list(ATTRS) or bank.get('num_k') != 12
                or bank.get('age_k') != 12 or bank['direction_units'].shape != (5, 12, 18, 512)
                or bank['layer_norms'].shape != (5, 12, 18)):
            raise ValueError('Expected [15,20,39,31,5], K=age_k=12, W+ [18,512]. Check Phase 1-3.')
        for a, x in directions(bank).items():
            if not torch.isfinite(x).all() or not x.norm(dim=1).all() or not x.mean(0).norm():
                raise ValueError(f'Invalid or zero direction for {a}')
    for key in ('direction_method', 'extreme_pct', 'decorrelate_cross_attr', 'stratification'):
        if old.get(key) != new.get(key):
            raise ValueError(f'Bank settings differ: {key}')
    result = compare(old, new)
    for a, x in directions(old).items():
        y = directions(new)[a]
        result[a]['representative_cosine'] = torch.cosine_similarity(x.mean(0), y.mean(0), dim=0).item()
        result[a]['representative_norm_ratio'] = (y.mean(0).norm() / x.mean(0).norm()).item()
    return result


def read_cases(path):
    cases = {}
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            key = (int(row['attr']), float(row['alpha']), int(row['face']), row['request'])
            if key in cases:
                raise ValueError(f'Duplicate case {key}')
            cases[key] = row
    return cases


def summarize(old, new):
    if old.keys() != new.keys() or not old:
        raise ValueError('Different faces or requests between banks, or no results')
    rng = np.random.default_rng(1)
    for a, name in ATTRS.items():
        for alpha in SCALES:
            keys = sorted(k for k in old if k[:2] == (a, alpha))
            for metric in ('success', 'r18', 'identity', 'drift'):
                selected = [k for k in keys if old[k][metric] != '']
                if selected != [k for k in keys if new[k][metric] != '']:
                    raise ValueError('Different judge masks')
                row = dict(attribute=name, alpha=alpha, metric=metric, n=len(selected),
                           old='', new='', delta='', low95='', high95='')
                if selected:
                    x, y = np.array([[b[k][metric] for k in selected] for b in (old, new)], float)
                    if not np.isfinite([x, y]).all():
                        raise ValueError(f'Non-finite {metric}')
                    d = y - x
                    row.update(old=x.mean(), new=y.mean(), delta=d.mean())
                    if len(d) > 1:
                        means = rng.choice(d, (2000, len(d))).mean(1)
                        row['low95'], row['high95'] = np.quantile(means, [.025, .975])
                yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--old', type=Path, default=Path('data/direction_bank_multi.pth'))
    p.add_argument('--new', type=Path, default=Path('data/direction_bank_trainonly_k12.pth'))
    p.add_argument('--index_file', default='data/ffhq.txt')
    p.add_argument('--num_samples', type=int, default=200)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--geometry_only', action='store_true')
    p.add_argument('--out', type=Path, default=Path('output/phase1_4') / datetime.now().strftime('%Y%m%d_%H%M%S'))
    args = p.parse_args()
    train, heldout = read_split(args.index_file)
    if not 1 <= args.num_samples <= min(500, len(heldout)) or args.batch < 1:
        p.error('Use 1 to 500 available development faces and a positive batch size')
    paths = [args.old, args.new]
    banks = [torch.load(path, map_location='cpu') for path in paths]
    split = manifest(train, heldout)
    geo = geometry(*banks, split)
    args.out.mkdir(parents=True, exist_ok=False)
    print('Results:', args.out, flush=True)
    info = dict(split=split, bank_sha256=[hashlib.sha256(path.read_bytes()).hexdigest() for path in paths],
                dev_paths=heldout[:args.num_samples], geometry=geo, args=vars(args))
    (args.out / 'geometry.json').write_text(json.dumps(info, default=str, indent=2, allow_nan=False))
    for a, g in geo.items():
        print(f"{ATTRS[a]}  matched={g['matched']}  mean_cos={g['mean_cosine']:.4f}  "
              f"representative_cos={g['representative_cosine']:.4f}  "
              f"norm_ratio={g['representative_norm_ratio']:.4f}", flush=True)
    if args.geometry_only:
        return
    for label, path in zip(('old', 'new'), paths):
        subprocess.run([sys.executable, '-u', '-m', 'scripts.validate_direction_bank',
                        '--direction_bank_path', str(path), '--index_file', args.index_file,
                        '--num_samples', str(args.num_samples), '--batch', str(args.batch),
                        '--alphas', *map(str, SCALES), '--recon_reference',
                        '--celeba_attr_judge_weights', 'data/celeba_attr_resnet18.pth',
                        '--cases_csv', str(args.out / f'{label}.csv')], check=True)
    rows = list(summarize(read_cases(args.out / 'old.csv'), read_cases(args.out / 'new.csv')))
    with (args.out / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('Paired results:', args.out / 'summary.csv')


if __name__ == '__main__':
    main()
