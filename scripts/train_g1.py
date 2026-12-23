"""B0 + one learned attenuation per W+ layer. Run from the repo root."""
import argparse
import inspect
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import uuid

from scripts.train_b0 import ROOT, REFERENCE, check_output, end_step, plan

RUNS = ROOT / 'output' / 'SDFlow'
B0 = 'b0_no_bank_final256fix'
ATTRS = [15, 20, 39, 31, 5]


def reference_path(path):
    if path is None:
        path = RUNS / B0
        if not (path / 'config.json').is_file():
            path = RUNS / REFERENCE
    if path.name == 'save_models':
        path = path.parent
    return path if path.suffix == '.json' else path / 'config.json'


def g1_plan(cfg, name, smoke=False):
    if cfg.get('attribute_index') != ATTRS:
        raise ValueError(f'Expected the B0 attribute order {ATTRS}')
    cfg = dict(cfg, adaptive_layer_gate=True, wandb_mode='disabled' if smoke else 'offline')
    if smoke:
        n = max(5, 2 * cfg.get('grad_accum_steps', 1))
        return plan(cfg, name, n, n)
    return plan(cfg, name)


def verify(dest, args):
    import torch
    from models.layer_gate import EditLayerGate

    check_output(dest, args)
    actual = json.loads((dest / 'config.json').read_text())
    if not actual.get('adaptive_layer_gate') or actual['attribute_index'] != ATTRS:
        raise RuntimeError(f'{dest}: unexpected gate or attributes')
    for folder in (['save_models', 'save_models_ema'] if args['use_ema'] else ['save_models']):
        path = dest / folder / f'prior-{end_step(args):07d}'
        # The repo also pins PyTorch 1.11, before weights_only existed.
        options = {'weights_only': True} if 'weights_only' in inspect.signature(torch.load).parameters else {}
        state = torch.load(path, map_location='cpu', **options)
        gate = EditLayerGate(len(ATTRS)).eval()
        gate.load_state_dict({k.removeprefix('layer_gate.'): v
                              for k, v in state.items() if k.startswith('layer_gate.')})
        if not all(torch.isfinite(p).all() for p in gate.parameters()):
            raise RuntimeError(f'{path}: non-finite G1 weights')
        if folder == 'save_models' and not torch.count_nonzero(gate.head.weight):
            raise RuntimeError(f'{path}: G1 head did not learn')
        print('[G1] verified', path, flush=True)


def dev_command(dest, args):
    # Same judge, faces and scale grid as train_b0 --eval_dev.
    return [sys.executable, '-u', '-m', 'scripts.editing_curves',
            '--checkpoint_dir', str(dest), '--step', str(end_step(args)),
            '--independent_attr_weights', './data/r50_celebahq_eval.pth',
            '--independent_attr_backbone', 'r50', '--method', 'model',
            '--face_set', 'consensus', '--sample_offset', '0', '--num_samples', '200',
            '--batch', '4', '--scales', '0.2', '0.4', '0.6', '0.8', '1.0', '1.25', '1.5',
            '--out_csv', str(dest / 'g1_dev200.csv')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, help='B0 or final256fix run directory or config.json')
    p.add_argument('--name', default='g1_layer_gate')
    p.add_argument('--dry_run', action='store_true', help='Print commands without creating files')
    p.add_argument('--smoke', action='store_true', help='Stop after the short train and resume check')
    p.add_argument('--eval_dev', action='store_true', help='Score the 100k live checkpoint as in B0')
    opts = p.parse_args()
    ref = reference_path(opts.reference)
    if not ref.is_file():
        p.error(f'Missing {ref}. Pass --reference /path/to/b0_no_bank_final256fix/config.json')
    cfg = json.loads(ref.read_text())
    print('[G1] settings only, no weights from', ref, flush=True)
    env = dict(os.environ, PYTHONHASHSEED=str(cfg.get('seed', 1)), CUBLAS_WORKSPACE_CONFIG=':4096:8')
    token = 'preview' if opts.dry_run else uuid.uuid4().hex[:10]
    smoke = g1_plan(cfg, f'{opts.name}_smoke_{token}', smoke=True)
    formal = [] if opts.smoke else g1_plan(cfg, opts.name)
    for dest, args, cmd in smoke + formal:
        if not opts.dry_run and dest.exists():
            p.error(f'{dest} exists. Use a fresh --name to preserve previous results.')
        print(f"[G1] {args['resume_step'] or 0} -> {end_step(args)}  "
              f"seed={args['seed']} batch={args['batch']} bank={args['direction_bank_path']}  {dest}")
        print(shlex.join(cmd), flush=True)
    evaluation = dev_command(*formal[-1][:2]) if opts.eval_dev and formal else None
    if evaluation:
        print(shlex.join(evaluation), flush=True)
    if opts.dry_run:
        return
    for stages in (smoke, formal):
        for dest, args, cmd in stages:
            dest.mkdir(parents=True, exist_ok=False)
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)
            verify(dest, args)
        if stages is smoke:
            print('[G1] smoke PASS', flush=True)
    if evaluation:
        subprocess.run(evaluation, cwd=ROOT, env=env, check=True)
        print('[G1] dev:', formal[-1][0] / 'g1_dev200.csv')
    print('Finished G1:', (formal or smoke)[-1][0])


if __name__ == '__main__':
    main()
