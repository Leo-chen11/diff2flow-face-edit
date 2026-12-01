"""The two end-to-end checks of the image-space editor comparison (docs/hedit_baseline.md, section 6).

The main protocol (A) gives every method the same input, the e4e reconstruction, and compares each edit with
it: editing alone. Two questions it leaves open, answered here from curves made with --id_reference photo (B):

  1. Does the reconstruction input hurt h-Edit? h-Edit at its default strength, once with the reconstruction as
     input (A, compared with the reconstruction) and once with the original photo as input (B, compared with
     the photo): each against its own input. Close numbers = the input choice is neutral for it.
  2. End to end (inversion included): every method compared with the PHOTO, read at the R50 accuracy h-Edit
     reaches with the photo as input at its default strength; with the e4e ceiling (the ArcFace of the e4e
     reconstruction itself to the photo), the most a method editing the e4e latent can keep.

    python -m scripts.e2e_table --a output/curves_consensus_cap100 --b output/curves_consensus_cap100_e2e
"""
import argparse
import math
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from scripts.accuracy_ladder import all_row, ladder, load, runs_for


def at_strength(pts, s):
    for p in pts:
        if abs(p[0] - s) < 1e-9:
            return p
    return None


def f(x, d=3):
    return '--' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.{d}f}'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--a', required=True, help='curves of the main protocol (recon input / recon reference)')
    ap.add_argument('--b', required=True, help='curves made with --id_reference photo')
    ap.add_argument('--hedit_a', default='hedit_off500.csv', help='h-Edit, reconstruction input (in --a)')
    ap.add_argument('--hedit_b', default='hedit_off500.csv', help='h-Edit, photo input (in --b)')
    ap.add_argument('--strength', type=float, nargs='+', default=[7.5],
                    help='the w_edit values h-Edit ran on the photos (7.5 = its default); one table row / section each')
    ap.add_argument('--out', default=None, help='default <b>/e2e_table.md')
    args = ap.parse_args()

    ha, hb = os.path.join(args.a, args.hedit_a), os.path.join(args.b, args.hedit_b)
    for p in (ha, hb):
        if not os.path.exists(p):
            raise SystemExit(f'no {p}')
    pa, pb = all_row(load(ha)), all_row(load(hb))
    da, db = load(ha), load(hb)
    lines = ['# End-to-end checks of the h-Edit comparison', '']

    # 1. the input choice, h-Edit against its own input
    lines += ['## 1. h-Edit input: reconstruction vs photo (each compared with its own input)',
              '', '| input | strength | R50 acc % | r18 acc % | ArcFace to its input | region preserve | bg PSNR |',
              '|---|---|---|---|---|---|---|']
    for lab, d, pts in (('e4e reconstruction (A)', da, pa), ('original photo (B)', db, pb)):
        for s in [0.0] + list(args.strength):
            p = at_strength(pts, s)
            row = d.get('All', {}).get(s, {})
            lines.append(f'| {lab} | {s:g}{" (VAE only)" if s == 0 else ""} | '
                         f'{f(p[1] * 100, 1) if p else "--"} | {f(p[2] * 100, 1) if p else "--"} | '
                         f'{f(p[3]) if p else "--"} | {f(row.get("region_preserve"))} | {f(row.get("bg_psnr"), 2)} |')
    lines += ['', 'Close accuracy and ArcFace in the two rows of the same strength: giving h-Edit the reconstruction '
              'instead of the photo does not hurt it.', '']

    # 2. end to end at h-Edit's accuracy
    for st in args.strength:
      hp = at_strength(pb, st)
      if hp is None:
          raise SystemExit(f'{hb} has no strength {st:g}')
      target = hp[1]
      lines += [f'## 2. End to end, at the R50 accuracy h-Edit reaches from the photo at w_edit {st:g} ({target * 100:.1f}%)', '',
                '| method | ArcFace to the photo (B) | ArcFace to the reconstruction (A) | e4e ceiling | status |',
                '|---|---|---|---|---|']
      lines.append(f'| h-Edit (photo input, w_edit {st:g}) | {f(hp[3])} | -- | -- (no inversion) | its own point |')
      ceil = []
      for name, fn in runs_for('nocr'):
          if name == 'h-Edit':
              continue
          pbp, pap = os.path.join(args.b, fn), os.path.join(args.a, fn)
          if not os.path.exists(pbp):
              lines.append(f'| {name} | (not run) | | | |')
              continue
          dbm = load(pbp)
          cb = ladder(all_row(dbm), target, 1)
          ca = ladder(all_row(load(pap)), target, 1) if os.path.exists(pap) else None
          c = [r.get('id_arc_ceiling') for r in dbm.get('All', {}).values() if r.get('id_arc_ceiling') is not None]
          cv = sum(c) / len(c) if c else None
          if cv is not None:
              ceil.append(cv)
          lines.append(f'| {name} | {f(cb[4]) if cb[0] == "ok" else "--"} | '
                       f'{f(ca[4]) if ca and ca[0] == "ok" else "--"} | {f(cv)} | '
                       f'{cb[0]}{": " + cb[5] if cb[0] != "ok" else ""} |')
      lines.append('')
    lines += ['B compares every edit with the original photo, so a method editing the e4e latent cannot keep more '
              'identity than the e4e reconstruction itself (the ceiling column, the same faces for every method). '
              'A is the main protocol: editing alone, every method from the same reconstruction.']
    text = '\n'.join(lines) + '\n'
    print(text)
    out = args.out or os.path.join(args.b, 'e2e_table.md')
    open(out, 'w').write(text)
    print(f'saved {out}')


if __name__ == '__main__':
    main()
