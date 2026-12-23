"""G1: attenuate the completed W+ edit, outside the invertible CNF."""
import math

import torch
from torch import nn
import torch.nn.functional as F


class EditLayerGate(nn.Module):
    """One scalar in (0,1) per example and W+ layer. No batch statistics."""

    def __init__(self, num_attrs):
        super().__init__()
        self.num_attrs = num_attrs
        self.features = nn.Linear(2 * 512 + 1, 64)
        self.condition = nn.Linear(2 * num_attrs, 64, bias=False)
        self.position = nn.Parameter(torch.empty(18, 64))
        nn.init.normal_(self.position, std=0.1)
        self.head = nn.Linear(64, 1)
        # A known starting point, close to B0. The hidden layers start
        # receiving gradients after the first update of the head.
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, math.log(19.0))  # sigmoid = 0.95

    def forward(self, w, delta, src, tgt):
        if w.shape != delta.shape or w.ndim != 3 or w.shape[1:] != (18, 512):
            raise ValueError('G1 needs matching [B,18,512] W+ and flow displacement')
        if src.shape != tgt.shape or src.shape != (w.shape[0], self.num_attrs):
            raise ValueError('G1 needs matching [B,num_attrs] source and target')
        length = delta.norm(dim=-1, keepdim=True)
        x = torch.cat((F.layer_norm(w, (512,)), F.layer_norm(delta, (512,)),
                       length.log1p()), dim=-1)
        c = self.condition(torch.cat((src, tgt - src), dim=-1))
        h = self.features(x) + c.unsqueeze(1) + self.position
        return self.head(F.silu(h)).sigmoid()


def attach_gate(prior, num_attrs):
    # Keep the next B0 module's initialisation independent of adding G1.
    with torch.random.fork_rng(devices=[]):
        gate = EditLayerGate(num_attrs)
    prior.layer_gate = gate.to(next(prior.parameters())).train(prior.training)


def check_gate_state(prior, state):
    expected = {k for k in prior.state_dict() if k.startswith('layer_gate.')}
    found = {k for k in state if k.startswith('layer_gate.')}
    if found != expected:
        raise ValueError(f'G1 checkpoint/architecture mismatch: {sorted(expected ^ found)}')


def prepare_gate(prior, state, num_attrs, expected=None, bank_path=None):
    """Restore structure before loading a prior, including config-less checkpoints."""
    present = any(k.startswith('layer_gate.') for k in state)
    if expected is not None and bool(expected) != present:
        raise ValueError('adaptive_layer_gate in config disagrees with prior checkpoint')
    if present:
        if bank_path:
            raise ValueError('G1 cannot be combined with a direction bank')
        attach_gate(prior, num_attrs)
        check_gate_state(prior, state)


def gate_delta(prior, w, delta, src, tgt):
    gate = getattr(prior, 'layer_gate', None)
    if gate is None:
        return delta, None
    weights = gate(w, delta, src, tgt)
    return delta * weights, weights
