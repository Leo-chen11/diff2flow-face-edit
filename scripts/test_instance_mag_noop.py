"""
No-op equivalence test for the instance-adaptive magnitude branch
(AttributeDirectionBank(instance_mag_gamma > 0)).

The branch's last layer is zero-initialised, so S_i = 1 + gamma*tanh(0) = 1
and a bank built WITH the branch must give exactly the same guided_delta as
the same bank built WITHOUT it. This checks that at the tensor level:

  1. old (gamma=0) vs new (gamma>0, zero-init) on identical inputs:
     max |delta_new - delta_old| must be ~0.
  2. the zero-init branch still receives gradient on its last layer
     (otherwise it could never move away from S=1).
  3. after randomising the branch, S stays inside [1-gamma, 1+gamma] and
     the output actually changes (the branch is on the live path).

Synthetic mode (no data needed, runs on CPU):
    python scripts/test_instance_mag_noop.py

Real-bank mode (uses your bank file and, optionally, a trained bank
checkpoint so magnitude_net/gate_net/residual_scale are the trained ones):
    python scripts/test_instance_mag_noop.py \
        --direction_bank_path ./data/direction_bank_k4_stratified.pth \
        --bank_ckpt output/SDFlow/<run>/save_models/direction_bank-0062000 \
        --attribute_index 15 20 39 --gamma 0.25

This is the tensor-level half of Stage A; for the image-level half, render
the same faces from the baseline run and from a Stage-B run at step 0
(or evaluate both with evaluate_sdflow.py) and compare.
"""
import argparse
import os
import sys
import tempfile

import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, PROJECT_ROOT)
from models.direction_bank import AttributeDirectionBank  # noqa: E402


def build(args, bank_path, num_k, gamma):
    return AttributeDirectionBank(
        num_attrs=len(args.attribute_index), num_layers=18, latent_dim=512,
        num_k=num_k, bank_path=bank_path, attribute_index=args.attribute_index,
        residual_scale=0.05, freeze_directions=True,
        signed_magnitude_input=args.signed_magnitude_input,
        instance_mag_gamma=gamma,
        instance_mag_id_dim=args.id_dim if args.use_id else 0,
        instance_mag_wsummary=args.wsummary,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--direction_bank_path', default=None)
    p.add_argument('--bank_ckpt', default=None,
                   help='Trained direction_bank-XXXXXXX checkpoint to load into both banks.')
    p.add_argument('--attribute_index', nargs='*', type=int, default=[15, 20, 39])
    p.add_argument('--num_k', type=int, default=4, help='Synthetic mode only.')
    p.add_argument('--gamma', type=float, default=0.25)
    p.add_argument('--id_dim', type=int, default=32)
    p.add_argument('--use_id', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--wsummary', default='mean', choices=['mean', 'group', 'mean_group'])
    p.add_argument('--signed_magnitude_input', action='store_true')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--tol', type=float, default=1e-5)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    A = len(args.attribute_index)
    tmpdir = None
    bank_path = args.direction_bank_path
    if bank_path is None:
        tmpdir = tempfile.mkdtemp()
        bank_path = os.path.join(tmpdir, 'synthetic_bank.pth')
        torch.save({
            'direction_units': torch.randn(A, args.num_k, 18, 512),
            'layer_norms': torch.rand(A, args.num_k, 18) + 0.5,
            'attribute_index': args.attribute_index,
            'num_k': args.num_k,
        }, bank_path)
    meta = torch.load(bank_path, map_location='cpu')
    num_k = int(meta.get('num_k', 1)) if isinstance(meta, dict) else 1

    old = build(args, bank_path, num_k, gamma=0.0).double()
    new = build(args, bank_path, num_k, gamma=args.gamma).double()
    if args.bank_ckpt:
        sd = torch.load(args.bank_ckpt, map_location='cpu')
        r_old = old.load_state_dict(sd, strict=False)
        print(f'[old] missing={r_old.missing_keys} unexpected={r_old.unexpected_keys}')
    # new gets every old parameter/buffer; only instance_mag_net.* is extra.
    r_new = new.load_state_dict(old.state_dict(), strict=False)
    extra = [k for k in r_new.missing_keys if not k.startswith('instance_mag_net.')]
    assert not extra and not r_new.unexpected_keys, (extra, r_new.unexpected_keys)
    old.eval(); new.eval()

    B = args.batch
    latent = torch.randn(B, 18, 512, dtype=torch.float64)
    flow_delta = torch.randn(B, 18, 512, dtype=torch.float64)
    id_cond = torch.randn(B, args.id_dim, dtype=torch.float64)
    failures = []

    for a in range(A):
        attr_idx = torch.full((B,), a, dtype=torch.long)
        attr_delta = torch.zeros(B, A, dtype=torch.float64)
        attr_delta[:, a] = torch.empty(B).uniform_(-0.9, 0.9).double()
        d_old = old(flow_delta, attr_delta, attr_idx=attr_idx, latent=latent)
        d_new = new(flow_delta, attr_delta, attr_idx=attr_idx, latent=latent, id_cond=id_cond)
        diff = (d_new - d_old).abs().max().item()
        ok = diff <= args.tol
        print(f'[1] attr {args.attribute_index[a]}: max|new-old| = {diff:.3e}  '
              f'{"OK" if ok else "FAIL"}')
        if not ok:
            failures.append(f'no-op attr {args.attribute_index[a]}')

    # 2. gradient reaches the zero-init last layer
    new.train()
    attr_idx = torch.zeros(B, dtype=torch.long)
    attr_delta = torch.zeros(B, A, dtype=torch.float64)
    attr_delta[:, 0] = 0.7
    out = new(flow_delta, attr_delta, attr_idx=attr_idx, latent=latent, id_cond=id_cond)
    out.pow(2).sum().backward()
    g = new.instance_mag_net[-1].weight.grad
    gnorm = 0.0 if g is None else g.norm().item()
    print(f'[2] grad norm on zero-init last layer = {gnorm:.3e}  {"OK" if gnorm > 0 else "FAIL"}')
    if gnorm <= 0:
        failures.append('no gradient to instance_mag_net')

    # 3. randomised branch: bounded and live
    with torch.no_grad():
        new.instance_mag_net[-1].weight.normal_(0, 1.0)
        new.instance_mag_net[-1].bias.normal_(0, 1.0)
        S = new.instance_scale(latent, id_cond)
        out2 = new(flow_delta, attr_delta, attr_idx=attr_idx, latent=latent, id_cond=id_cond)
    lo, hi = 1 - args.gamma, 1 + args.gamma
    in_range = bool((S >= lo - 1e-9).all() and (S <= hi + 1e-9).all())
    changed = (out2 - out.detach()).abs().max().item()
    print(f'[3] S range = [{S.min().item():.3f}, {S.max().item():.3f}] '
          f'(allowed [{lo:.2f}, {hi:.2f}])  {"OK" if in_range else "FAIL"}; '
          f'output change = {changed:.3e}  {"OK" if changed > 0 else "FAIL"}')
    if not in_range:
        failures.append('S out of range')
    if changed <= 0:
        failures.append('branch not on the live path')

    if tmpdir is not None:
        os.remove(bank_path)
        os.rmdir(tmpdir)
    if failures:
        print('FAILED:', '; '.join(failures))
        sys.exit(1)
    print('ALL CHECKS PASSED')


if __name__ == '__main__':
    main()
