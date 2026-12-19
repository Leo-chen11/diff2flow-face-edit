"""Compare bank geometry on CPU, matching slots by signed cosine per attribute."""
import argparse
import json

from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F


def directions(bank):
    raw = bank['direction_units'].float() * bank['layer_norms'].float().unsqueeze(-1)
    if raw.ndim == 3:
        raw = raw.unsqueeze(1)
    return {int(a): row.flatten(1) for a, row in zip(bank['attribute_index'], raw)}


def compare(old, new):
    left, right = directions(old), directions(new)
    if set(left) != set(right):
        raise ValueError('Compare banks for the same set of attributes')
    result = {}
    for a, x in left.items():
        y = right[a]
        similarities = F.normalize(x, dim=1) @ F.normalize(y, dim=1).T
        i, j = linear_sum_assignment(-similarities.numpy())
        magnitudes = x[i].norm(dim=1)
        relative = (y[j].norm(dim=1) - magnitudes).abs() / magnitudes.clamp_min(1e-8)
        result[a] = dict(old_slots=len(x), new_slots=len(y), matched=len(i),
                         mean_cosine=similarities[i, j].mean().item(),
                         mean_relative_norm_change=relative.mean().item(),
                         pairs=list(zip(i.tolist(), j.tolist())))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old')
    parser.add_argument('new')
    args = parser.parse_args()
    print(json.dumps(compare(torch.load(args.old, map_location='cpu'),
                             torch.load(args.new, map_location='cpu')), indent=2))
