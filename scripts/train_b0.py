"""Two-stage no-bank ablation. The reference supplies configuration only."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from scripts.rebuild_train_cmd import load_train_parser, to_flags

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = 'multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long_abl_custom_s1_final256fix'


def plan(cfg, name, first=50000, second=50000):
    if not name or name in ('.', '..') or Path(name).name != name:
        raise ValueError('Use a new run name without directory components')
    parser = load_train_parser()
    actions = {a.dest: a for a in parser._actions if a.option_strings and a.dest != 'help'}
    if cfg.get('model_name') != 'SDFlow' or cfg.get('velocity_field') != 'dof':
        raise ValueError('Expected the SDFlow dof reference config')
    if cfg.get('flow_bn_stats') == 'dataset':
        raise ValueError('Dataset BN calibration cannot be resumed with the same flags')
    # Reset flags specific to the bank and all inherited resume settings.
    reset = {'direction_bank_path', 'allow_legacy_bank', 'dir_gate_reg_weight',
             'refresh_bank_directions', 'reset_bank_magnitude', 'gate_uniform_attrs',
             'age_gate_by_strata', 'freeze_direction_bank_nets', 'residual_scale_cap',
             'magnitude_latent_cond', 'signed_magnitude_input', 'use_attr_lora'}
    base = {k: v for k, v in cfg.items() if k in actions and k not in reset
            and not k.startswith(('bank_', 'resume_'))}
    base.update(bank_prior_weight=0., dir_gate_reg_weight=0., bank_reliability=False,
                resume_direction_bank=False, direction_bank_path=None, resume_optimizer=False)
    root = ROOT / 'output' / 'SDFlow'
    parent = root / (name + '_stage1')
    stages = []
    for dest, steps, resume in [(parent, first, False), (root/name, second, True)]:
        values = dict(base, run_name=dest.name, max_steps=steps,
                      resume_dir=str(parent) if resume else None, resume_step=first if resume else None)
        flags = []
        for k, v in values.items():
            if v != actions[k].default:
                flags.extend(to_flags(actions[k], v))
        parsed = vars(parser.parse_args(flags))
        bad = [k for k, v in values.items() if parsed[k] != v]
        if bad:
            raise ValueError(f'Trainer argument mismatch: {bad}')
        stages.append((dest, parsed, [sys.executable, '-u', 'training/train_sdflow.py', *flags]))
    return stages


def end_step(args):
    return (args['resume_step'] or 0) + args['max_steps']


def check_output(dest, args):
    actual = json.loads((dest / 'config.json').read_text())
    for k in ('direction_bank_path', 'resume_direction_bank', 'bank_prior_weight',
              'bank_reliability', 'dir_gate_reg_weight', 'resume_dir', 'resume_step',
              'max_steps', 'seed', 'velocity_field'):
        if actual[k] != args[k]:
            raise ValueError(f'{dest}: unexpected trainer config for {k}')
    step = end_step(args)
    saved = dest/'save_models'
    if any(saved.glob('direction_bank-*')):
        raise ValueError(f'{dest}: unexpected bank checkpoint')
    for module in ('prior', 'conditioner', 'attr_scales', 'reg_loss_weights'):
        path = saved / f'{module}-{step:07d}'
        if not path.is_file():
            raise FileNotFoundError(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, default=ROOT/'output'/'SDFlow'/REFERENCE,
                   help='final256fix run directory or config.json')
    p.add_argument('--name', default='b0_no_bank_final256fix')
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('--smoke', action='store_true', help='Separate short run, 2+2 steps')
    p.add_argument('--eval_dev', action='store_true', help='Score only B0 on 200 development faces')
    opts = p.parse_args()
    ref = opts.reference
    if ref.name == 'save_models':
        ref = ref.parent
    if ref.is_dir():
        ref = ref/'config.json'
    cfg = json.loads(ref.read_text())
    stages = plan(cfg, opts.name+'_smoke', 2, 2) if opts.smoke else plan(cfg, opts.name)
    for dest, args, cmd in stages:
        print(f"B0  {args['resume_step'] or 0} -> {end_step(args)}  "
              f"bank={args['direction_bank_path']} prior={args['bank_prior_weight']} "
              f"seed={args['seed']} schedule={args['lr_schedule']}  {dest}", flush=True)
        print(shlex.join(cmd), flush=True)
    if opts.dry_run:
        return
    # Reserve both destinations before launching. Never mix with existing checkpoints.
    for dest, _, _ in stages:
        if dest.exists():
            p.error(f'{dest} already exists. Choose a fresh --name to preserve prior results.')
    for dest, _, _ in stages:
        dest.mkdir(parents=True, exist_ok=False)
    for dest, args, cmd in stages:
        subprocess.run(cmd, cwd=ROOT, check=True)
        check_output(dest, args)
    if opts.eval_dev and not opts.smoke:
        subprocess.run([sys.executable, '-u', '-m', 'scripts.editing_curves',
                        '--checkpoint_dir', str(dest), '--step', str(end_step(args)),
                        '--independent_attr_weights', './data/r50_celebahq_eval.pth',
                        '--independent_attr_backbone', 'r50', '--method', 'model',
                        '--face_set', 'consensus', '--sample_offset', '0', '--num_samples', '200',
                        '--batch', '4', '--scales', '0.2', '0.4', '0.6', '0.8', '1.0', '1.25', '1.5',
                        '--out_csv', str(dest/'b0_dev200.csv')], cwd=ROOT, check=True)
    print('Finished B0:', dest)


if __name__ == '__main__':
    main()
