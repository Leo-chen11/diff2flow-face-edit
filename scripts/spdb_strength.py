"""Training-split diagnostic: does the Young rotation help at B0 target strength?

Uses teacher feedback only for this offline comparison. No selector is trained.
Run from the repository root after the regular SPDB pilot.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import torch

from common.spdb import candidates, compare, metrics, splice
from scripts import spdb


def at_strength(evaluate, base, raw, iterations=9):
    """Bracket the crossing of min_j(q_j - q_B0,j) = 0 near unit radius.

    Evaluate actual images, never interpolate ID scores. The feasible end is
    always chosen. Non-monotone responses need not have a unique crossing.
    Unbracketed samples stay at unit radius and are excluded by 'bracket'.
    """
    def residual(reading):
        return (reading['progress'] - base['progress']).amin(1)

    gap = residual(raw)
    one = torch.ones_like(gap)
    edge = torch.where(gap < 0, one * 1.25, one * .75)
    far = residual(evaluate(edge))
    # If one teacher already binds at unit radius, return that exact point.
    bracket = torch.where(gap < 0, far >= 0, (far <= 0) | (gap == 0))
    search = bracket & (gap != 0)
    lo, hi = torch.minimum(edge, one), torch.maximum(edge, one)
    for _ in range(iterations):
        mid = (lo + hi) / 2
        feasible = residual(evaluate(mid)) >= 0
        lo, hi = torch.where(feasible, lo, mid), torch.where(feasible, mid, hi)
    radius = torch.where(search, hi, one)
    calibrated = evaluate(radius)
    return radius, calibrated, bracket & (residual(calibrated) >= 0)


def measure(ctx, w, src, k, sign, base, delta):
    def evaluate(radius):
        step = delta * radius[:, None, None]
        if ctx.cap is not None:
            step = ctx.E.cap_delta_norm(step, ctx.cap)
        return metrics(src, ctx.read(ctx.render(w + step)), k, sign)

    raw = metrics(src, ctx.read(ctx.render(w + delta)), k, sign)
    factor, edited, bracket = at_strength(evaluate, base, raw)
    return raw, edited, factor, bracket


def probe(ctx, ids, w, a, flow, k, sign, tol, args):
    pos, neg, _, _, active = candidates(ctx.bank, flow, a, k, sign, ctx.scale, ctx.angle)
    src = ctx.read(ctx.render(w))
    base = metrics(src, ctx.read(ctx.render(w + flow)), k, sign)
    rows = []
    for g in (1, 2):  # middle, fine
        arms = {}
        choice = torch.full((len(w),), g, device=w.device, dtype=torch.long)
        for name, rot in [('plus', pos), ('minus', neg)]:
            arms[name] = measure(ctx, w, src, k, sign, base, splice(flow, rot, choice))
        both = arms['plus'][3] & arms['minus'][3] & active[:, g]
        for name, other in [('plus', 'minus'), ('minus', 'plus')]:
            raw, fixed, factor, bracket = arms[name]
            result = compare(base, fixed, arms[other][1], both, tol, args.id_margin, args.drift_tol)
            # The exact same controls, with signs exchanged, for the mirror test.
            paired = (both & base['source_ok'] & base['target_ok'] &
                      fixed['target_ok'] & arms[other][1]['target_ok'] &
                      ((fixed['progress'] - base['progress']).abs() <= tol).all(1) &
                      ((arms[other][1]['progress'] - base['progress']).abs() <= tol).all(1))
            for i, face in enumerate(ids):
                row = dict(face=face, direction='add' if sign[i] > 0 else 'remove',
                           group=spdb.GROUP_NAMES[g], arm=name,
                           b0_ok=bool(base['source_ok'][i] & base['target_ok'][i]),
                           b0_id=float(base['identity'][i]), raw_id=float(raw['identity'][i]),
                           raw_gain=float(raw['identity'][i] - base['identity'][i]),
                           bracket=bool(bracket[i]), radius=float(factor[i]),
                           paired=bool(paired[i]), gain=float(result['gain'][i]),
                           vs_other=float(result['mirror_gain'][i]),
                           drift_change=float(fixed['drift'][i] - base['drift'][i]),
                           accept=bool(result['accept'][i]),
                           reason=result['reason'][i] if both[i] else 'no_paired_bracket')
                for j, q in enumerate(base['progress'][i]):
                    row[f'b0_q{j}'] = float(q)
                    row[f'raw_q{j}'] = float(raw['progress'][i, j])
                    row[f'dq{j}'] = float(fixed['progress'][i, j] - q)
                rows.append(row)
    return rows


def summarize(rows):
    for group in ('middle', 'fine'):
        for arm in ('plus', 'minus'):
            sub = [r for r in rows if r['group'] == group and r['arm'] == arm]
            paired = [r for r in sub if r['paired']]
            row = dict(group=group, arm=arm, requests=len(sub),
                       b0_ok=sum(r['b0_ok'] for r in sub), paired=len(paired),
                       accepted=sum(r['accept'] for r in paired))
            for f in ('raw_gain', 'gain', 'vs_other', 'drift_change', 'radius', 'dq0', 'dq1'):
                row[f] = mean(r[f] for r in paired) if paired else None
            yield row


def replay(ctx, args, tol, original):
    """Keep the pilot's minibatches and advance the CNF RNG in its original order."""
    requests = spdb.balanced_requests(ctx.ds, ctx.attrs, args.per_direction, args.seed)
    rows = []
    torch.manual_seed(args.seed)
    for k, attr in enumerate(ctx.attrs):
        for s in (1, -1):
            indices = requests[k, s]
            for start in range(0, len(indices), ctx.batch):
                ids = indices[start:start + ctx.batch]
                photo, w, _ = zip(*(ctx.ds[i] for i in ids))
                w = torch.stack(w).to(ctx.device)
                h, a = ctx.condition(torch.stack(photo).to(ctx.device), w)
                sign = a.new_full((len(ids),), s)
                flow = ctx.flow(w, h, a, k, sign)
                if attr == 39:
                    rows.extend(probe(ctx, ids, w, a, flow, k, sign, tol, args))
                    print(f'Young: {len(rows)//4}/{2*args.per_direction}', flush=True)
        if attr == 39:
            break
    # A different GPU or library version can affect the ODE. Expose replay
    # differences; all reported contrasts use freshly paired renders.
    for row in rows:
        old = original[row['face'], row['direction'], row['group']]
        row['replay_id_error'] = max(abs(row['b0_id'] - float(old['b0_identity'])),
                                     abs(row['raw_id'] - float(old[row['arm']+'_identity'])))
        row['replay_q_error'] = max(abs(row[f'{label}_q{j}'] - float(old[f'{key}_q{j}']))
                                    for j in (0, 1) for label, key in [('b0','b0'), ('raw',row['arm'])])
    return rows


@torch.no_grad()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit_dir', type=Path, default=spdb.parse_args([]).checkpoint_dir/'spdb_train_s100000')
    audit = parser.parse_args(argv).audit_dir
    meta = json.loads((audit/'run.json').read_text())
    if not meta['complete'] or meta['split'] != 'train' or len(meta['label_teachers']) != 2:
        raise ValueError('Expected a complete two-teacher SPDB training pilot')
    cfg = meta['args']
    args = spdb.parse_args([v for key in ('checkpoint_dir','step','bank','batch','seed','scale',
                                          'angle','per_direction','id_margin','drift_tol')
                            for v in ('--'+key, str(cfg[key]))])
    run, split, bank, signature = spdb.inputs(args)
    if signature != meta['signature'] or spdb.sha256(run['index_file']) != meta['index_sha256']:
        raise ValueError('Pilot inputs changed. Use the same B0, bank, and split.')
    with (audit/'cases.csv').open(newline='') as f:
        original = {(int(r['face']), r['direction'], r['group']):r for r in csv.DictReader(f)
                    if r['attribute'] == 'Young'}
    if not torch.cuda.is_available():
        raise RuntimeError('Model inference requires CUDA')
    ctx = spdb.Editor(args, run, split[0], bank)
    tol = torch.tensor(meta['tolerances']['39'], device=ctx.device)
    rows = replay(ctx, args, tol, original)
    out = spdb.reserve_output(audit/'young_strength')
    summary = list(summarize(rows))
    spdb.write_rows(out/'strength_cases.csv', rows)
    spdb.write_rows(out/'strength_summary.csv', summary)
    report = dict(code=spdb.code_version(), pilot_signature=signature, seed=args.seed, batch=args.batch,
                  torch_version=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                  max_replay_id_error=max(r['replay_id_error'] for r in rows),
                  max_replay_q_error=max(r['replay_q_error'] for r in rows), summary=summary)
    (out/'strength_report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, indent=2))
    print('Finished strength diagnostic:', out/'strength_report.json')


if __name__ == '__main__':
    main()
