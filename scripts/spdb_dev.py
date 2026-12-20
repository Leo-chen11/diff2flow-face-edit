"""Paired frozen B0 vs SPDB on the development prefix, at a single scale.

ALL uses the editing_curves macro average over scored attributes for each
metric. Coverage and harm rates pool the actual requests. Harm is loss of
a previously successful R50 edit. Undefined rates are left blank. Drift
and signed target progress use R50 probabilities, not the audit logits.
"""
import csv
from pathlib import Path
from statistics import mean

import torch
from torch.utils.data import DataLoader, Subset

from common.attr_tables import CELEBA_ALL_ATTRS

METRICS = ('r50_success', 'r18_success', 'id_arc', 'preserve_acc', 'drift', 'target_progress')


def _judges(device):
    from common.ops import load_network
    from evaluation.evaluate_sdflow import CelebAAttrClassifierJudge
    from models.arcface import ArcFaceJudge
    from models.attribute_estimator import AttributeClassifier

    class CheckedR18(CelebAAttrClassifierJudge):
        # The general-purpose loader only prints a warning on partial remapping.
        def load_state_dict(self, *args, **kwargs):
            result = super().load_state_dict(*args, **kwargs)
            missing = [k for k in result.missing_keys if not k.endswith('num_batches_tracked')]
            if missing:
                raise ValueError(f'Incomplete R18 judge weights: {missing[:3]}')
            return result

    r50 = AttributeClassifier(backbone='r50')
    r50.load_state_dict(load_network('./data/r50_celebahq_eval.pth'))
    r50.to(device).eval().requires_grad_(False)
    r18 = CheckedR18('./data/celeba_attr_resnet18.pth', device)
    arc = ArcFaceJudge('./data/model_ir_se50.pth', device)

    def read(face):
        result = r50(face)[0][:, :40].sigmoid(), r18.scores(face), arc.extract(face)
        if not all(torch.isfinite(x).all() for x in result):
            raise ValueError('Non-finite independent judge output')
        return result
    return read


def _clear(p):
    return (p < .35) | (p > .65)


def _requests(src, g):
    p, q = src[0][:, g], src[1][:, g]
    keep = _clear(p) & _clear(q) & ((p > .5) == (q > .5))
    return keep, torch.where(p > .5, -1., 1.)


def _metrics(src, edit, g, sign, attrs):
    p, _, ref = src
    x, y, emb = edit
    others = [j for j in attrs if j != g]
    a, b = p[:, others], x[:, others]
    clear = _clear(a)
    same = ((a > .5) == (b > .5)) & clear
    # Preserve the editing_curves denominator, including no clear others.
    return torch.stack(((x[:, g] - .5) * sign > 0,
                        (y[:, g] - .5) * sign > 0,
                        (ref * emb).sum(1),
                        same.float().sum(1) / clear.sum(1).clamp_min(1),
                        (a - b).abs().mean(1),
                        (x[:, g] - p[:, g]) * sign), dim=1)


def _summary(cases, name, scale):
    routed = [r for r in cases if r['choice'] >= 0]
    base = [r for r in cases if r['b0_r50_success']]
    at_risk = [r for r in base if r['choice'] >= 0]
    lost = sum(not r['spdb_r50_success'] for r in base)
    groups = {r['attribute'] for r in cases}
    row = dict(attribute=name, scale=scale, n=len(cases), n_attrs=len(groups),
               routed=len(routed), coverage=len(routed)/len(cases) if cases else None,
               b0_successes=len(base), routed_b0_successes=len(at_risk), lost=lost,
               rescued=sum(not r['b0_r50_success'] and bool(r['spdb_r50_success']) for r in cases),
               harm_rate=lost/len(base) if base else None,
               routed_harm_rate=lost/len(at_risk) if at_risk else None)
    for m in METRICS:
        for prefix in ('b0_', 'spdb_'):
            key = prefix + m
            row[key] = mean(mean(r[key] for r in cases if r['attribute'] == g)
                            for g in groups) if groups else None
        row['delta_' + m] = row['spdb_' + m] - row['b0_' + m] if groups else None
    return row


def _write(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def run_dev(ctx, selector, out: Path, n: int):
    """Use only the request sign from the judges. Neither branch can see scores."""
    if not 1 <= n <= min(200, len(ctx.ds)):
        raise ValueError('Expected 1 to 200 available development faces')
    read = _judges(ctx.device)
    loader = DataLoader(Subset(ctx.ds, range(n)), batch_size=ctx.batch, shuffle=False)
    cases = []
    for batch, (photo, w, _) in enumerate(loader):
        w = w.to(ctx.device)
        h, a = ctx.condition(photo.to(ctx.device), w)
        src = read(ctx.render(w))
        for k, g in enumerate(ctx.attrs):
            keep, sign = _requests(src, g)
            if not keep.any():
                continue
            # Preserve the solver batch and use a single Flow draw for both arms.
            flow = ctx.flow(w, h, a, k, sign)
            delta, choice, confidence = ctx.correct(flow, a, k, sign, selector)
            fallback = choice == -1
            if not torch.equal(delta[fallback], flow[fallback]):
                raise ValueError('SPDB fallback changed the B0 edit')
            b0 = _metrics(src, read(ctx.render(w + flow)), g, sign, ctx.attrs)
            edited = b0
            if (keep & ~fallback).any():
                edited = _metrics(src, read(ctx.render(w + delta)), g, sign, ctx.attrs)
                edited[fallback] = b0[fallback]
            if not torch.isfinite(confidence[keep]).all():
                raise ValueError('Non-finite selector confidence')
            for i in keep.nonzero().flatten().tolist():
                row = dict(face=batch * ctx.batch + i, attribute=CELEBA_ALL_ATTRS[g],
                           scale=ctx.scale, direction='add' if sign[i] > 0 else 'remove',
                           choice=int(choice[i]), confidence=float(confidence[i]))
                for prefix, values in [('b0_', b0[i]), ('spdb_', edited[i])]:
                    row.update(zip((prefix + m for m in METRICS), values.tolist()))
                cases.append(row)
    if not cases:
        raise ValueError('No development requests passed R50/R18 consensus')
    rows = [_summary([r for r in cases if r['attribute'] == name], name, ctx.scale)
            for name in (CELEBA_ALL_ATTRS[g] for g in ctx.attrs)]
    rows.append(_summary(cases, 'ALL', ctx.scale))
    _write(out/'dev_cases.csv', cases)
    _write(out/'dev_summary.csv', rows)
