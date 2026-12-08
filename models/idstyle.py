"""
ID-Style baseline (Mohammadbagheri et al., "Identity-preserving Editing of
Multiple Facial Attributes by Learning Global Edit Directions and Local
Adjustments", CVIU 2024, arXiv:2309.14267).

Re-implementation for a FAIR comparison inside this repo. The architecture and
forward pass follow the authors' released code
(github.com/najmemhmdb/ID-Style, core/model.py) line by line; the only
differences are generalisations that the released code hard-codes:

  * Number/identity of attributes. The release hard-codes exactly 4
    attributes (Gender, Glasses, Age, Smile) as four named parameters. Here the
    M global directions are one (M, 512) parameter indexed by this repo's
    CelebA attribute indices (--attribute_index), so the baseline edits the
    same attributes as SDFlow.

  * Layer embedding (paper Eq. 5, "Edit Direction Adjustment"). The paper
    describes a learnable embedding E_m in R^18 passed through a sigmoid. The
    released code instead uses a FROZEN binary layer mask per attribute
    (relu of a fixed nn.Embedding). Both are supported:
        'official'  : released masks; error for an attribute without one.
        'learnable' : paper Eq. 5, sigmoid(E_m), E_m initialised to 0.
        'hybrid'    : released mask where one exists, learnable otherwise
                      (default -- identical to 'official' for the four
                      attributes the authors released).

Nothing else is changed: IAIP = LayerNorm(1024) -> FC(1024->512)+ReLU (row-wise)
-> FC(18->18)+ReLU (column-wise) -> FC(512->512)+ReLU (row-wise), input is
w+ concatenated with a sinusoidal positional encoding; global directions are
L1-normalised; Delta w_m = attr_m * mask_m * (P_m/|P_m|_1 * (1 + l_ft)).
"""

import math

import torch
import torch.nn as nn


# Released layer masks (core/model.py, embedding_attr), keyed by this repo's
# CelebA attribute index. Released order: Gender, Glasses, Age, Smile. Bangs (5)
# and any other attribute have none: 'hybrid' learns its row (paper Eq. 5).
OFFICIAL_LAYER_MASKS = {
    20: list(range(0, 8)),   # Male / Gender   -> W+ layers 0..7
    15: [2, 3],              # Eyeglasses      -> W+ layers 2..3
    39: list(range(4, 8)),   # Young / Age     -> W+ layers 4..7
    31: [4, 5],              # Smiling         -> W+ layers 4..5
}


def sinusoidal_pe(num_layers=18, dim=512):
    pe = torch.zeros(num_layers, dim)
    position = torch.arange(0, num_layers).float().unsqueeze(1)
    div_term = (torch.arange(0, dim, 2).float() * -(math.log(10000.0) / dim)).exp()
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class IAIP(nn.Module):
    """Instance-Aware Intensity Predictor (MLP-Mixer-like, shared across rows)."""

    def __init__(self, num_layers=18, dim=512):
        super().__init__()
        self.row_fc1 = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, dim), nn.ReLU())
        self.col_fc = nn.Sequential(nn.Linear(num_layers, num_layers), nn.ReLU())
        self.row_fc2 = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())

    def forward(self, w_pe):
        # w_pe: [B, 18, 1024] -> l_ft: [B, 18, 512]
        h = self.row_fc1(w_pe)
        h = self.col_fc(h.transpose(1, 2)).transpose(1, 2)
        return self.row_fc2(h)


class IDStyle(nn.Module):
    def __init__(self, attribute_index, layer_embedding='hybrid', num_layers=18, dim=512):
        super().__init__()
        if layer_embedding not in ('official', 'learnable', 'hybrid'):
            raise ValueError(f'unknown layer_embedding {layer_embedding!r}')
        self.attribute_index = [int(a) for a in attribute_index]
        self.num_attrs = len(self.attribute_index)
        self.num_layers = num_layers
        self.layer_embedding = layer_embedding

        self.iaip = IAIP(num_layers, dim)
        # LGD: one global direction per attribute, init N(0, 0.1) as released.
        self.directions = nn.Parameter(torch.normal(0.0, 0.1, (self.num_attrs, dim)))
        self.register_buffer('pe', sinusoidal_pe(num_layers, dim), persistent=False)

        fixed = torch.zeros(self.num_attrs, num_layers)
        learn = torch.zeros(self.num_attrs, dtype=torch.bool)
        for m, a in enumerate(self.attribute_index):
            if layer_embedding != 'learnable' and a in OFFICIAL_LAYER_MASKS:
                fixed[m, OFFICIAL_LAYER_MASKS[a]] = 1.0
            elif layer_embedding == 'official':
                raise ValueError(
                    f'attribute {a} has no released ID-Style layer mask '
                    f'(released: {sorted(OFFICIAL_LAYER_MASKS)}). Use '
                    f'--layer_embedding hybrid or learnable (paper Eq. 5).')
            else:
                learn[m] = True
        self.register_buffer('fixed_mask', fixed)
        self.register_buffer('learnable_rows', learn)
        # Paper Eq. 5: sigmoid(E_m). Only rows flagged in learnable_rows are used.
        self.layer_logits = nn.Parameter(torch.zeros(self.num_attrs, num_layers))

    # ------------------------------------------------------------------
    def layer_weights(self):
        """[M, 18] per-attribute layer weighting (released mask or sigmoid(E))."""
        learned = torch.sigmoid(self.layer_logits)
        rows = self.learnable_rows.unsqueeze(1)
        return torch.where(rows, learned, self.fixed_mask)

    def normalized_directions(self):
        """LGD directions, L1-normalised as in the released code."""
        return self.directions / self.directions.abs().sum(dim=1, keepdim=True)

    def finetune(self, w):
        """l_ft = IAIP(w || PE), [B, 18, 512]."""
        pe = self.pe[:w.size(1)].unsqueeze(0).expand(w.size(0), -1, -1)
        return self.iaip(torch.cat([w, pe], dim=2))

    def forward(self, w, attr):
        """
        w:    [B, 18, 512] source W+ latent.
        attr: [B, M] target vector in {-1, 0, +1} (Eq. 4).
        Returns
          edited: [B, M, 18, 512]  w + Delta w_m for every attribute m
          res:    [B, M, 18, 512]  l_ft * P_m/|P_m|_1 (used by the direction loss)
        """
        l_ft = self.finetune(w)                                  # [B, 18, 512]
        p = self.normalized_directions()                         # [M, 512]
        res = l_ft.unsqueeze(1) * p[None, :, None, :]            # [B, M, 18, 512]
        delta = res + p[None, :, None, :]                        # Eq. 3
        delta = attr[:, :, None, None] * delta                   # Eq. 4
        delta = self.layer_weights()[None, :, :, None] * delta   # Eq. 5
        return w.unsqueeze(1) + delta, res

    @torch.no_grad()
    def edit_delta(self, w, attr):
        """Delta w for every attribute, [B, M, 18, 512]."""
        edited, _ = self.forward(w, attr)
        return edited - w.unsqueeze(1)

    @torch.no_grad()
    def edit(self, w, attr_local_idx, direction, alpha=1.0):
        """Single-attribute edit.

        direction: [B] tensor in {-1, +1} (+1 adds the attribute).
        alpha:     intensity multiplier on Delta w. alpha=1 is the operating
                   point ID-Style is trained for; other values reproduce the
                   paper's intensity sweep (Fig. 9) and are used to draw an
                   identity/accuracy trade-off curve.
        """
        attr = torch.zeros(w.size(0), self.num_attrs, device=w.device, dtype=w.dtype)
        attr[:, attr_local_idx] = direction.to(w.dtype)
        delta = self.edit_delta(w, attr)[:, attr_local_idx]
        return w + alpha * delta

    @torch.no_grad()
    def edit_multi(self, w, attr, alpha=1.0):
        """Multi-attribute edit, paper Eq. 12 (element-wise abs-max over m)."""
        delta = self.edit_delta(w, attr)                          # [B, M, 18, 512]
        idx = delta.abs().argmax(dim=1, keepdim=True)
        return w + alpha * delta.gather(1, idx).squeeze(1)


# ----------------------------------------------------------------------
# Loading / editing, as the other retrained baselines (scripts/editing_curves.py)
# ----------------------------------------------------------------------

def load_idstyle(idstyle_dir, attrs=None, device='cuda'):
    """(model, its attribute list) from <dir>/model.pth + config.json (training/train_idstyle.py)."""
    import json
    import os
    cfg_path = os.path.join(idstyle_dir, 'config.json')
    if not os.path.exists(cfg_path):
        raise SystemExit(f'no {cfg_path}: run python training/train_idstyle.py --out {idstyle_dir}')
    with open(cfg_path) as f:
        cfg = json.load(f)
    iattrs = [int(a) for a in cfg['attrs']]
    bad = [a for a in (attrs or []) if a not in iattrs]
    if bad:
        raise SystemExit(f'the ID-Style model in {idstyle_dir} was trained on {iattrs}, not {bad}')
    model = IDStyle(iattrs, layer_embedding=cfg['layer_embedding'])
    path = os.path.join(idstyle_dir, 'model.pth')
    model.load_state_dict(torch.load(path, map_location='cpu'), strict=True)
    print(f'[ID-Style] {path}: attributes {iattrs}, layer_embedding {cfg["layer_embedding"]}, '
          f'{cfg.get("iters_done", "?")} iterations')
    return model.to(device).eval(), iattrs


@torch.no_grad()
def idstyle_edit(model, latent, attr_local_idx, direction, alpha):
    """The edited latent: direction (B,) +1 add / -1 remove; alpha multiplies ID-Style's Delta w
    (1 = the edit it is trained to make, the operating point of the paper's tables)."""
    return model.edit(latent, attr_local_idx, direction, alpha=float(alpha))
