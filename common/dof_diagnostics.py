"""Counterfactuals for a loaded flow. None of these changes are saved to weights."""
from collections import defaultdict

import torch
from torch.nn.functional import cosine_similarity

from models.flows.odefunc import LAGDOFODEnet

PROBES = ('full', 'zero_id', 'shuffle_id', 'base_half', 'base_off', 'attr_half', 'attr_off')


def probe_identity(identity, probe):
    if probe == 'zero_id':
        return torch.zeros_like(identity)
    if probe == 'shuffle_id':
        if len(identity) < 2:
            raise ValueError('shuffle_id needs at least two faces in every batch')
        return identity.roll(1, 0)
    return identity


def install_probe(flow, probe):
    """Apply to both solves of a single evaluation run. Return handles for removal."""
    fields = [m for m in flow.modules() if isinstance(m, LAGDOFODEnet)]
    if probe not in PROBES or not fields or any(m.mode != 'dof' for m in fields) or flow.training:
        raise ValueError('Expected an eval-mode dof model and a known probe')
    if probe in ('full', 'zero_id', 'shuffle_id'):
        return []
    branch, level = probe.split('_')
    scale = 0.5 if level == 'half' else 0.0
    return [getattr(m, branch + '_velocity').register_forward_hook(
        lambda module, args, output: scale * output) for m in fields]


@torch.no_grad()
def decode_metrics(field, trajectory, source, target, end_time):
    """Per-face time means. Compare contexts at exactly the same decoder time and state."""
    if not isinstance(field, LAGDOFODEnet):
        return {}
    results = defaultdict(list)

    def norm(v):
        return v.flatten(1).norm(dim=1)

    times = torch.linspace(float(end_time), 0, len(trajectory), device=target.device, dtype=target.dtype)
    for time, state in zip(times, trajectory):
        def velocities(cond):
            v = field(torch.cat([time.expand(len(cond), 1), cond], 1), state)
            return v, field._last_v_edit, field._last_v_base

        total, attr, base = velocities(target)
        results['attr_share_decode'].append(norm(attr) / norm(total).clamp_min(1e-12))
        if field.mode != 'dof':
            continue
        results['attr_fraction'].append(norm(attr) / (norm(attr) + norm(base)).clamp_min(1e-12))
        results['branch_cos'].append(cosine_similarity(attr.flatten(1), base.flatten(1)))
        comparisons = {'attr': source}
        n = field.attr_context_dim
        if len(target) > 1 and 0 < n < target.size(1):
            shuffled = target.clone()
            shuffled[:, :-n] = target[:, :-n].roll(1, 0)
            comparisons['id'] = shuffled
        for label, cond in comparisons.items():
            _, a, b = velocities(cond)
            for branch, original, changed in [('attr', attr, a), ('base', base, b)]:
                results[f'{branch}_sensitivity_{label}'].append(
                    norm(changed - original) / norm(original).clamp_min(1e-12))
    return {key: torch.stack(values).mean(0) for key, values in results.items()}
