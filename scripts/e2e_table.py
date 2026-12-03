"""The two end-to-end checks of the image-space editor comparison (docs/hedit_baseline.md, section 6).

The main protocol (A) gives every method the same input, the e4e reconstruction, and compares each edit with
it: editing alone. Two questions it leaves open, answered from curves made with --id_reference photo (B), where
h-Edit is given the original photo and every edit is compared with the photo:

  1. Does the reconstruction input hurt h-Edit? h-Edit at every strength it ran, once from the reconstruction
     (A, compared with the reconstruction) and once from the photo (B, compared with the photo): each against
     its own input. Close numbers = the input choice is neutral for it.
  2. End to end (inversion included): every method at the same R50 accuracies as the main table (default 40 50
     60 70 80 90 95%), each read on its own measured curve exactly as scripts/accuracy_ladder.py reads it (first
     crossing, between the two measured strengths around it); a point a curve does not reach is left empty and
     explained under the table. With the e4e ceiling: the ArcFace of the e4e reconstruction itself to the photo,
     the most a method editing the e4e latent can keep.

    python -m scripts.e2e_table --a output/curves_consensus_cap100 --b output/curves_consensus_cap100_e2e
"""
import argparse
import math
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from scripts.accuracy_ladder import all_row, ladder, load, runs_for

TARGETS = [40, 50, 60, 70, 80, 90, 95]


def f(x, d=3):
    return '--' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.{d}f}'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--a', required=True, help='curves of the main protocol (recon input / recon reference)')
    ap.add_argument('--b', required=True, help='curves made with --id_reference photo')
    ap.add_argument('--hedit', default='hedit_off500.csv', help='h-Edit\'s CSV name in both folders')
    ap.add_argument('--targets', nargs='+', type=float, default=TARGETS)
    ap.add_argument('--out', default=None, help='default <b>/e2e_table.md')
    args = ap.parse_args()

    ha, hb = os.path.join(args.a, args.hedit), os.path.join(args.b, args.hedit)
    for p in (ha, hb):
        if not os.path.exists(p):
            raise SystemExit(f'no {p}')
    da, db = load(ha), load(hb)
    lines = ['# End-to-end checks of the h-Edit comparison', '']

    # 1. the input choice, h-Edit against its own input, at every strength both runs have
    common = sorted(set(da.get('All', {})) & set(db.get('All', {})))
    lines += ['## 1. h-Edit input: reconstruction vs photo (each compared with its own input)', '',
              '| w_edit | input | R50 acc % | r18 acc % | ArcFace to its input | region preserve | bg PSNR |',
              '|---|---|---|---|---|---|---|']
    for s in common:
        for lab, d in (('reconstruction (A)', da), ('photo (B)', db)):
            r = d['All'][s]
            lines.append(f'| {s:g}{" (VAE only)" if s == 0 else ""} | {lab} | {f(r["target_success"] * 100, 1)} | '
                         f'{f(r.get("celeb_success", float("nan")) * 100, 1)} | {f(r.get("id_arc"))} | '
                         f'{f(r.get("region_preserve"))} | {f(r.get("bg_psnr"), 2)} |')
    lines += ['', 'Close numbers in the two rows of each strength: giving h-Edit the reconstruction instead of the '
              'photo does not change how it edits.', '']

    # 2. end to end, the main table's accuracies, every method on its own measured curve
    head = ['Method', 'e4e ceiling'] + [f'R50 {t:g}%' for t in args.targets]
    lines += [f'## 2. End to end: ArcFace to the photo at the same R50 accuracy', '',
              '| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    notes = []
    for name, fn in runs_for('nocr'):
        p = os.path.join(args.b, fn)
        if not os.path.exists(p):
            lines.append(f'| {name} | (not run) |' + ' |' * len(args.targets))
            continue
        d = load(p)
        pts = all_row(d)
        c = [r['id_arc_ceiling'] for r in d.get('All', {}).values() if r.get('id_arc_ceiling') is not None]
        ceil = '-- (no inversion)' if name == 'h-Edit' else f(sum(c) / len(c) if c else None)
        if name == 'h-Edit' and sum(1 for q in pts if q[0] > 0) < 3:
            # only a few strengths measured (e.g. the default 7.5): a 7-point row would interpolate across the
            # gap between them and strength 0; it is read at its own points instead (section 3)
            lines.append(f'| {name} | {ceil} | ' + ' | '.join(['(see 3)'] * len(args.targets)) + ' |')
            continue
        cells = []
        for t in args.targets:
            st, s, r50, r18, arc, note = ladder(pts, t / 100, 1)
            if st == 'ok':
                cells.append(f'**{arc:.3f}**')
            else:
                cells.append('--')
                notes.append(f'- **{name}, {t:g}%**: {note}.')
        lines.append(f'| {name} | {ceil} | ' + ' | '.join(cells) + ' |')
    if notes:
        lines += ['', '**Why a cell is empty**', ''] + notes
    lines += ['', 'Every value is read on the method\'s own measured curve (first crossing, between the two measured '
              'strengths around it), exactly as in the main table. B compares every edit with the original photo, so '
              'a method editing the e4e latent cannot keep more identity than the e4e reconstruction itself (the '
              'ceiling column; the same faces for every method).']

    # 3. at h-Edit's own measured points (photo input): every method at the R50 accuracy h-Edit reaches there
    hpts = [q for q in all_row(db) if q[0] > 0]
    for hs, hacc, hr18, harc in hpts:
        lines += ['', f'## 3. At h-Edit\'s own point: w_edit {hs:g} from the photo, R50 {hacc * 100:.1f}%', '',
                  '| method | ArcFace to the photo (B) | e4e ceiling | ArcFace to the reconstruction (A) |',
                  '|---|---|---|---|', f'| h-Edit | **{harc:.3f}** | -- (no inversion) | -- |']
        for name, fn in runs_for('nocr'):
            if name == 'h-Edit':
                continue
            pb_, pa_ = os.path.join(args.b, fn), os.path.join(args.a, fn)
            if not os.path.exists(pb_):
                lines.append(f'| {name} | (not run) | | |')
                continue
            d = load(pb_)
            cb = ladder(all_row(d), hacc, 1)
            ca = ladder(all_row(load(pa_)), hacc, 1) if os.path.exists(pa_) else None
            c = [r['id_arc_ceiling'] for r in d.get('All', {}).values() if r.get('id_arc_ceiling') is not None]
            lines.append(f'| {name} | {f(cb[4]) if cb[0] == "ok" else "-- (" + cb[0] + ")"} | '
                         f'{f(sum(c) / len(c) if c else None)} | {f(ca[4]) if ca and ca[0] == "ok" else "--"} |')
    text = '\n'.join(lines) + '\n'
    print(text)
    out = args.out or os.path.join(args.b, 'e2e_table.md')
    open(out, 'w').write(text)
    print(f'saved {out}')


if __name__ == '__main__':
    main()
