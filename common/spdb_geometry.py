"""Stratum routing and paired rotations of the frozen editor's W+ displacement."""
import math

import torch
import torch.nn.functional as F

from common.bank_data import require_split


GROUPS = ((0, 4), (4, 8), (8, 18))  # half-open W+ layer ranges
_MALE_YOUNG = ('male_young', 'male_old', 'female_young', 'female_old')
_LABELS = {
    15: _MALE_YOUNG,
    20: ('young_glasses', 'young_noglasses', 'old_glasses', 'old_noglasses'),
    39: ('weighted_avg_k1',) * 4,
    31: _MALE_YOUNG,
    5: _MALE_YOUNG,
}


class Bank:
    """Fixed directions from precompute_directions_stratified, K=4 and age_k=1."""

    def __init__(self, bank_dict, attrs, expected_split):
        if not isinstance(expected_split, dict) or expected_split.get('split') != 'train':
            raise ValueError('Expected a training split manifest')
        require_split(bank_dict, expected_split)
        self.attrs = tuple(attrs)
        if (len(self.attrs) != 5 or set(self.attrs) != set(_LABELS)
                or tuple(bank_dict.get('attribute_index', ())) != self.attrs):
            raise ValueError('Expected the five supported attributes in checkpoint order')
        if bank_dict.get('num_k') != 4 or bank_dict.get('age_k') != 1:
            raise ValueError('Expected a K=4 bank with age_k=1')
        strata = bank_dict.get('stratification', {})
        for attr, labels in _LABELS.items():
            if tuple(strata.get(attr, strata.get(str(attr), ()))) != labels:
                raise ValueError(f'Unsupported stratum ordering for attribute {attr}')
        age = self.attrs.index(39)
        for key, shape in [('direction_units', (5, 4, 18, 512)), ('layer_norms', (5, 4, 18))]:
            x = bank_dict.get(key)
            if (not torch.is_tensor(x) or x.shape != shape or not x.is_floating_point()
                    or not torch.isfinite(x).all()):
                raise ValueError(f'Expected finite floating-point {key} of shape {shape}')
            if not torch.equal(x[age], x[age, :1].expand_as(x[age])):
                raise ValueError(f'Expected four identical age_k=1 copies in {key}')
        norms = bank_dict['layer_norms']
        if (norms < 0).any():
            raise ValueError('Bank layer norms must be nonnegative')
        # A zero-length bank layer has no direction. Its candidate stays at Flow.
        units = bank_dict['direction_units'].detach().float()
        self.units = F.normalize(units, dim=-1).masked_fill((norms == 0).unsqueeze(-1), 0)

    def route(self, a, k, sign):
        """Select a signed unit direction using source probabilities in checkpoint order."""
        if a.ndim != 2 or a.size(1) != len(self.attrs) or not a.is_floating_point():
            raise ValueError('Expected source probabilities [B,5]')
        if not isinstance(k, int) or not 0 <= k < len(self.attrs):
            raise ValueError('Expected a local attribute index')
        sign = sign.to(device=a.device)
        if (sign.shape != (a.size(0),) or not ((sign == 1) | (sign == -1)).all()
                or not ((a >= 0) & (a <= 1)).all()):
            raise ValueError('Expected probabilities in [0,1] and a +/-1 sign per sample')
        attr = self.attrs[k]
        if attr == 39:
            slots = torch.zeros_like(sign, dtype=torch.long)
        else:
            # Match confident_strata_masks ordering. Resolve exact ties as high.
            first, second = (39, 15) if attr == 20 else (20, 39)
            slots = (2 * (a[:, self.attrs.index(first)] < .5).long()
                     + (a[:, self.attrs.index(second)] < .5).long())
        self.units = self.units.to(a.device)
        return self.units[k, slots] * sign.float()[:, None, None], slots


def perturb(flow, b, angle_deg=10.0):
    """Rotate each Flow layer toward (+) or away from (−) its signed bank direction.

    Returns both full displacements and per-layer signed cosine and validity mask.
    The caller selects a single layer group. A missing direction or ambiguous
    rotation plane leaves both displacements exactly equal to Flow.
    """
    if (flow.ndim != 3 or flow.shape[1:] != (18, 512) or flow.shape != b.shape
            or not flow.is_floating_point() or not b.is_floating_point()):
        raise ValueError('Expected two floating-point [B,18,512] displacements')
    if not 0 <= angle_deg <= 90:
        raise ValueError('Expected an angle between 0 and 90 degrees')
    # Keep dot products and trigonometry at least float32 even for half inputs.
    dtype = torch.float64 if torch.float64 in (flow.dtype, b.dtype) else torch.float32
    f = flow.to(dtype=dtype)
    b = b.to(device=f.device, dtype=dtype)
    if not (torch.isfinite(f).all() & torch.isfinite(b).all()):
        raise ValueError('Expected finite Flow and bank displacements')
    nf = f.norm(dim=-1, keepdim=True)
    nb = b.norm(dim=-1, keepdim=True)
    valid = (nf > 1e-8) & (nb > 1e-8)
    u, v = f / nf.clamp_min(1e-8), b / nb.clamp_min(1e-8)
    c = (u * v).sum(-1, keepdim=True).clamp(-1, 1).masked_fill(~valid, 0)
    tangent = v - c * u
    # Re-orthogonalize before normalization to avoid norm drift near parallelism.
    tangent = tangent - (u * tangent).sum(-1, keepdim=True) * u
    length = tangent.norm(dim=-1, keepdim=True)
    active = valid & (length > 1e-6) & (c.abs() < 1) & (angle_deg > 0)
    # acos(|c|) is the distance to the nearer of b and -b. Limit both
    # rotations equally so the minus candidate cannot cross the antipode.
    theta = (0.5 * torch.acos(c.abs().masked_fill(~active, 0))).clamp_max(math.radians(angle_deg))
    middle = f * theta.cos()
    offset = nf * theta.sin() * (tangent / length.clamp_min(1e-6))
    plus = torch.where(active, middle + offset, f).to(flow.dtype)
    minus = torch.where(active, middle - offset, f).to(flow.dtype)
    return plus, minus, c.squeeze(-1), active.squeeze(-1)
