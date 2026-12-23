import glob
import json
import os

import torch

from common.attr_tables import DEFAULT_SOFT_TARGET, SOFT_TARGET_TABLE, bank_num_k
from common.id_loss import IDLoss
from models.conditioner import IdentityAttributeConditioner
from models.layer_gate import gate_delta, prepare_gate
from models.direction_bank import AttributeDirectionBank, bank_mix_at, parse_attr_spec
from models.flows.flow import cnf, state_has_layer_embed


def _format_ckpt_step(step):
    if step is None:
        return None
    return str(int(step)).zfill(7)


def _find_latest_ckpt(ckpt_dir, prefix, step=None):
    step = _format_ckpt_step(step)
    if step is not None:
        path = os.path.join(ckpt_dir, f'{prefix}-{step}')
        if not os.path.exists(path):
            raise ValueError(f'No {prefix}-{step} checkpoint found in {ckpt_dir}')
        return path
    files = glob.glob(os.path.join(ckpt_dir, f'{prefix}-*'))
    if not files:
        raise ValueError(f'No {prefix} checkpoints found in {ckpt_dir}')
    return sorted(files)[-1]


def _find_latest_ckpt_optional(ckpt_dir, prefix, step=None):
    step = _format_ckpt_step(step)
    if step is not None:
        path = os.path.join(ckpt_dir, f'{prefix}-{step}')
        return path if os.path.exists(path) else None
    files = glob.glob(os.path.join(ckpt_dir, f'{prefix}-*'))
    if not files:
        return None
    return sorted(files)[-1]



def _load_state_allow_old_pos(model, path):
    state = torch.load(path, map_location='cpu')
    result = model.load_state_dict(state, strict=False)
    allowed_missing = [
        key for key in result.missing_keys
        if key.endswith('pos_emb') or key.endswith('pos_alpha')
    ]
    real_missing = sorted(set(result.missing_keys) - set(allowed_missing))
    if real_missing:
        raise RuntimeError(
            f'Checkpoint {path} does not match the requested flow structure. '
            f'Missing keys include: {real_missing[:8]}'
        )
    if result.unexpected_keys:
        print(f'[WARN] Unexpected keys while loading {path}: {result.unexpected_keys[:8]}')
    if allowed_missing:
        print(f'[WARN] Loaded old flow checkpoint without position embedding keys: {path}')


# Model-structure keys that must match how the checkpoint was trained.
# Loaded from the run's config.json when available -- the strict=False loads
# below would otherwise silently accept a structurally wrong model.
_RUN_CONFIG_KEYS = [
    'attribute_index', 'flow_modules', 'num_blocks', 'velocity_field',
    'lag_gate_hidden_dim', 'lag_gate_init_bias', 'id_cond_dim', 'id_cond_scale',
    'attr_backbone', 'conditioner_backbone', 'clip_model', 'fused_hidden_dim',
    'direction_residual_scale', 'direction_bank_path',
]

# How the run's direction bank was built and capped (train_sdflow.py flags), as
# evaluation/evaluate_sdflow.py's RUN_CONFIG_KEYS / load_models restore them. The
# editor used to build the bank with none of these: a run trained with
# --signed_magnitude_input / --magnitude_latent_cond / --use_attr_lora then loaded
# into a different magnitude network (its extra weights dropped by the non-strict
# load, the sign of the requested change discarded), and --residual_scale_cap,
# --bank_dir_layers, --residual_max_norm and --final_delta_max_norm were not
# applied -- so it edited differently from the model every evaluation scored.
# (No difference for an annealed run past its schedule: its edit is the flow's.)
_BANK_CONFIG_KEYS = [
    'bank_mode', 'bank_mix_start', 'bank_mix_end', 'bank_anneal_start_step', 'bank_anneal_steps',
    'use_attr_lora', 'attr_lora_rank', 'signed_magnitude_input', 'magnitude_latent_cond',
    'residual_max_norm', 'direction_guided_delta_max_norm', 'final_delta_max_norm',
    'residual_scale_cap', 'bank_dir_layers', 'gate_uniform_attrs', 'age_gate_by_strata',
]


def _pos(v):
    """A cap value from the run config: None unless a positive number."""
    return float(v) if v is not None and float(v) > 0 else None


def _find_run_config(ckpt_dir):
    """config.json lives next to save_models/; accept either dir as ckpt_dir."""
    for d in (ckpt_dir, os.path.dirname(os.path.normpath(ckpt_dir))):
        path = os.path.join(d, 'config.json')
        if os.path.exists(path):
            return path
    return None


class SDFlow(object):
    def __init__(self, ckpt_dir, attr_num, attr_list=[15, 20, 39], scale=1.0, device='cuda',
                 id_cond_dim=32, id_cond_scale=0.25, attr_backbone='resnet50',
                 conditioner_backbone='resnet', clip_model='ViT-B/32', fused_hidden_dim=256,
                 flow_modules='512-512-512-512-512', num_blocks=1,
                 velocity_field='original', lag_gate_hidden_dim=64,
                 lag_gate_init_bias=-1.5, direction_bank_path=None,
                 direction_residual_scale=0.05, direction_freeze=True,
                 ckpt_step=None,
                 guided_delta_max_norm=None,
                 bank_mode=None,
                 edit_target='mirror',
                 scale_by_learned=False,
                 clamp_edit_target=False,
                 use_run_config=True,
                 source_from='cond',
                 consistent_margin=0.1) -> None:
        # consistent_margin: with an explicit direction (transform(direction=...)),
        # a source reading on the wrong side of 0.5 for that direction is moved
        # to 0.5 -/+ this margin, in the encoding and the target -- the
        # direction-consistent reading (scripts/editing_curves.py
        # --consistent_reading). None keeps the reading as it is.
        # source_from: which reading of the source the edit starts from.
        # 'cond' (default): the conditioner's own reading of the image, the
        # value the flow encodes the source under -- what training
        # (soft_flow_target) and evaluate_sdflow.edit_single_attribute use.
        # 'sources': the `sources` labels passed to transform(), as this
        # editor did before: the flow then encodes under one reading and is
        # asked for a target computed from another (with 0/1 labels, a target
        # training never produced for that source).
        # edit_target / scale_by_learned / clamp_edit_target: what value an
        # edit of strength `scale` asks the flow for, as evaluate_sdflow.py's
        # flags of the same names. 'mirror' (default): src*(1-s) + (1-src)*s.
        # 'train': src + s*(target - src) with training's 0.2/0.8 targets
        # (0.1/0.9 Eyeglasses); scale_by_learned multiplies s by the strength
        # training had learned for the attribute (attr_scales checkpoint).
        # When the run saved a config.json (train_sdflow.py writes one), treat
        # it as the source of truth for model structure: the constructor
        # defaults here historically disagreed with training defaults
        # (velocity_field 'original' vs 'lag_dof', gate bias -1.5 vs -0.5),
        # and a mismatch loads garbage weights without an error. Pass
        # use_run_config=False for full manual control.
        bank_cfg = {}
        cfg = {}
        if use_run_config:
            cfg_path = _find_run_config(ckpt_dir)
            if cfg_path is not None:
                with open(cfg_path) as f:
                    cfg = json.load(f)
                bank_cfg = {k: cfg[k] for k in _BANK_CONFIG_KEYS if k in cfg}
                local_vars = {
                    'flow_modules': flow_modules, 'num_blocks': num_blocks,
                    'velocity_field': velocity_field,
                    'lag_gate_hidden_dim': lag_gate_hidden_dim,
                    'lag_gate_init_bias': lag_gate_init_bias,
                    'id_cond_dim': id_cond_dim, 'id_cond_scale': id_cond_scale,
                    'attr_backbone': attr_backbone,
                    'conditioner_backbone': conditioner_backbone,
                    'clip_model': clip_model, 'fused_hidden_dim': fused_hidden_dim,
                    'direction_residual_scale': direction_residual_scale,
                    'direction_bank_path': direction_bank_path,
                }
                for key in _RUN_CONFIG_KEYS:
                    if key not in cfg:
                        continue
                    if key == 'attribute_index':
                        if list(cfg[key]) != list(attr_list):
                            print(f'[RunConfig] attr_list: {attr_list} -> {cfg[key]}')
                            attr_list = list(cfg[key])
                        continue
                    if key in local_vars and local_vars[key] != cfg[key]:
                        print(f'[RunConfig] {key}: {local_vars[key]} -> {cfg[key]}')
                flow_modules = cfg.get('flow_modules', flow_modules)
                num_blocks = cfg.get('num_blocks', num_blocks)
                velocity_field = cfg.get('velocity_field', velocity_field)
                lag_gate_hidden_dim = cfg.get('lag_gate_hidden_dim', lag_gate_hidden_dim)
                lag_gate_init_bias = cfg.get('lag_gate_init_bias', lag_gate_init_bias)
                id_cond_dim = cfg.get('id_cond_dim', id_cond_dim)
                id_cond_scale = cfg.get('id_cond_scale', id_cond_scale)
                attr_backbone = cfg.get('attr_backbone', attr_backbone)
                conditioner_backbone = cfg.get('conditioner_backbone', conditioner_backbone)
                self.conditioner_input = cfg.get('conditioner_input', 'photo') or 'photo'
                clip_model = cfg.get('clip_model', clip_model)
                fused_hidden_dim = cfg.get('fused_hidden_dim', fused_hidden_dim)
                direction_residual_scale = cfg.get('direction_residual_scale',
                                                   direction_residual_scale)
                if direction_bank_path is None:
                    direction_bank_path = cfg.get('direction_bank_path', None)
                print(f'[RunConfig] editor aligned to {cfg_path}')
            else:
                print('[WARN] editor: no config.json found near ckpt_dir; using '
                      'constructor arguments as-is. Make sure they match training '
                      '(velocity_field / gate bias mismatches load garbage silently).')
        self.ckpt_dir = ckpt_dir
        self.device = device
        self.attr_num = attr_num
        self.scale = scale
        self.id_cond_dim = id_cond_dim
        self.id_cond_scale = id_cond_scale
        self.attr_backbone = attr_backbone
        self.conditioner_backbone = conditioner_backbone
        self.clip_model = clip_model
        self.fused_hidden_dim = fused_hidden_dim
        self.flow_modules = flow_modules
        self.num_blocks = num_blocks
        self.velocity_field = velocity_field
        self.lag_gate_hidden_dim = lag_gate_hidden_dim
        self.lag_gate_init_bias = lag_gate_init_bias
        self.direction_bank_path = direction_bank_path
        self.direction_residual_scale = direction_residual_scale
        self.direction_freeze = direction_freeze
        self.ckpt_step = ckpt_step
        # Single global cap shared by every attribute, replacing the old
        # per-attribute (age-only) direction_scale/layer_scale/delta_max_norm
        # hack. None disables the cap so the raw, LDA-direction-guided delta
        # can be measured honestly before deciding whether any cap is needed.
        self.guided_delta_max_norm = guided_delta_max_norm
        if edit_target not in ('mirror', 'train'):
            raise ValueError(f'edit_target must be mirror or train, got {edit_target!r}')
        if scale_by_learned and edit_target != 'train':
            raise ValueError('scale_by_learned needs edit_target="train": the learned strengths '
                             'are strengths of the training rule, not of mirror')
        self.edit_target = edit_target
        self.clamp_edit_target = clamp_edit_target
        if source_from not in ('cond', 'sources'):
            raise ValueError(f'source_from must be cond or sources, got {source_from!r}')
        self.source_from = source_from
        self.consistent_margin = None if consistent_margin is None else float(consistent_margin)
        # training's cap on the whole W+ edit (--final_delta_max_norm), applied
        # after the bank as in train_sdflow.py / evaluate_sdflow.py
        self.final_delta_max_norm = _pos(bank_cfg.get('final_delta_max_norm'))

        self.class_indices = attr_list

        # Training's learned edit strength per attribute (global idx -> s),
        # the centre of LearnableAttributeScales: exp(attr_log_scales)
        # clamped to its [0.3, 1.5].
        self.learned_scale = {}
        if scale_by_learned:
            filename = _find_latest_ckpt(ckpt_dir, 'attr_scales', ckpt_step)
            log_scales = torch.load(filename, map_location='cpu')['attr_log_scales'].float()
            scales = torch.exp(log_scales).clamp(0.3, 1.5)
            self.learned_scale = {int(a): float(v) for a, v in zip(attr_list, scales)}
            print(f'Loaded learned edit strengths from {filename}: {self.learned_scale}')

        self.id_extractor = IDLoss(crop=True).to(self.device).eval()
        for p in self.id_extractor.parameters():
            p.requires_grad_(False)

        self.conditioner = IdentityAttributeConditioner(
            attr_dim=len(self.class_indices),
            id_dim=id_cond_dim,
            attr_backbone=attr_backbone,
            id_scale=id_cond_scale,
            conditioner_backbone=conditioner_backbone,
            clip_model=clip_model,
            fused_hidden_dim=fused_hidden_dim,
        ).to(self.device)
        filename = _find_latest_ckpt(ckpt_dir, 'conditioner', ckpt_step)
        self.conditioner.load_state_dict(torch.load(filename, map_location='cpu'), strict=True)
        self.conditioner.eval()
        print(f'Loaded conditioner from {filename}')

        flow_condition_dim = self.conditioner.condition_dim
        _prior_file = _find_latest_ckpt(ckpt_dir, 'prior', ckpt_step)
        prior_state = torch.load(_prior_file, map_location='cpu')
        self.flow = cnf(
            512,
            flow_modules,
            flow_condition_dim,
            num_blocks,
            velocity_field=self.velocity_field,
            num_layers=18,
            gate_hidden_dim=lag_gate_hidden_dim,
            gate_init_bias=lag_gate_init_bias,
            attr_context_dim=len(self.class_indices),
            train_T=False,
            layer_embed=state_has_layer_embed(prior_state),
        ).to(self.device)
        prepare_gate(self.flow, prior_state, len(self.class_indices),
                     cfg.get('adaptive_layer_gate'), direction_bank_path)
        del prior_state
        filename = _prior_file
        _load_state_allow_old_pos(self.flow, filename)
        self.flow.eval()
        print(f'Loaded flow from {filename}')

        self.direction_bank = None
        if direction_bank_path is not None:
            _bank_meta = torch.load(direction_bank_path, map_location="cpu")
            _num_k = bank_num_k(_bank_meta) if isinstance(_bank_meta, dict) else 1
            # No per-attribute direction_scale/layer_scale/delta_max_norm here:
            # every attribute gets the same (default) treatment, and the only
            # magnitude safety net is the shared guided_delta_max_norm below.
            self.direction_bank = AttributeDirectionBank(
                num_attrs=len(self.class_indices),
                num_layers=18,
                latent_dim=512,
                num_k=_num_k,
                bank_path=direction_bank_path,
                attribute_index=self.class_indices,
                residual_scale=direction_residual_scale,
                freeze_directions=direction_freeze,
                guided_delta_max_norm=(self.guided_delta_max_norm
                                       if self.guided_delta_max_norm is not None
                                       else _pos(bank_cfg.get('direction_guided_delta_max_norm'))),
                residual_max_norm=_pos(bank_cfg.get('residual_max_norm')),
                use_attr_lora=bool(bank_cfg.get('use_attr_lora', False)),
                attr_lora_rank=int(bank_cfg.get('attr_lora_rank', 4)),
                signed_magnitude_input=bool(bank_cfg.get('signed_magnitude_input', False)),
                magnitude_latent_cond=bool(bank_cfg.get('magnitude_latent_cond', False)),
            ).to(self.device)
            filename = _find_latest_ckpt_optional(ckpt_dir, 'direction_bank', ckpt_step)
            if filename is not None:
                result = self.direction_bank.load_state_dict(
                    torch.load(filename, map_location='cpu'),
                    strict=False,
                )
                if result.missing_keys:
                    print(f'[WARN] Direction bank missing keys: {result.missing_keys[:8]}')
                if result.unexpected_keys:
                    print(f'[WARN] Direction bank unexpected keys: {result.unexpected_keys[:8]}')
                print(f'Loaded direction_bank from {filename}')
            else:
                print(f'Loaded direction_bank initialization from {direction_bank_path}')
            # Per-attribute settings training applied to the bank (not in its
            # state_dict): re-applied from the run config, as load_models does.
            for _a in (bank_cfg.get('gate_uniform_attrs') or []):
                self.direction_bank.set_uniform_gate(self.class_indices.index(int(_a)))
            for _a, _c in parse_attr_spec(bank_cfg.get('residual_scale_cap')).items():
                self.direction_bank.set_residual_cap(self.class_indices.index(_a), _c)
            for _a, (_lo, _hi) in parse_attr_spec(bank_cfg.get('bank_dir_layers'), 'range').items():
                self.direction_bank.set_dir_layers(self.class_indices.index(_a), _lo, _hi)
            if bank_cfg.get('age_gate_by_strata'):
                self.direction_bank.enable_strata_routing(
                    self.class_indices.index(39), self.class_indices.index(20),
                    self.class_indices.index(15))
            # Combination rule as trained (config.json); pass bank_mode only to
            # run the same weights under another rule. anneal uses the mix the
            # schedule had at the loaded step.
            self.direction_bank.set_mode(bank_mode or bank_cfg.get('bank_mode', 'replace'))
            if self.direction_bank.bank_mode == 'anneal':
                step = None
                if filename is not None:
                    step = int(os.path.basename(filename).rsplit('-', 1)[-1])
                self.direction_bank.set_mix(bank_mix_at(
                    step, bank_cfg.get('bank_mix_start', 1.0), bank_cfg.get('bank_mix_end', 0.0),
                    bank_cfg.get('bank_anneal_start_step', 0), bank_cfg.get('bank_anneal_steps', 20000)))
            print(f'Direction bank mode: {self.direction_bank.bank_mode}')
            self.direction_bank.eval()

    def samples(self, targets):
        """Sample W+ latents from either full condition or attribute-only targets.

        targets can be [B, condition_dim] or [B, attr_dim]. For attribute-only
        targets, a zero identity condition is prepended.
        """
        targets = targets.to(self.device)
        batch = targets.shape[0]
        attr_dim = len(self.class_indices)
        if targets.dim() != 2:
            raise ValueError(f'targets must be 2D, got shape {tuple(targets.shape)}')
        if targets.size(1) == attr_dim:
            zero_id = torch.zeros(batch, self.id_cond_dim, device=self.device, dtype=targets.dtype)
            targets = torch.cat([zero_id, targets], dim=1)
        if targets.size(1) != self.conditioner.condition_dim:
            raise ValueError(
                f'targets must have attr_dim={attr_dim} or '
                f'condition_dim={self.conditioner.condition_dim}, got {targets.size(1)}'
            )
        z = torch.randn(batch, 18, 512, device=self.device)
        new_styles, _ = self.flow(
            z,
            targets,
            torch.zeros(batch, 18, 1, device=self.device),
            reverse=True,
        )
        return new_styles

    def set_generator(self, G):
        """For --conditioner_input recon runs: the generator that renders the reconstruction the
        conditioner reads (models.conditioner.make_recon_fn)."""
        from models.conditioner import make_recon_fn
        self.conditioner.recon_fn = make_recon_fn(G)

    def transform(self, inputs, sources, images=None, direction=None):
        """inputs: W+ latents (B, 18, 512); images: the aligned faces, at the
        resolution the run was trained on (config.json img_size); sources:
        (B, 40) CelebA attribute readings, only read with source_from='sources'
        (may be None otherwise).

        direction: None (default, as before) edits the way the source reading
        points (read as present -> remove) with the edit_target rule. +1 / -1
        (a number, or a (B,) tensor) asks to ADD / REMOVE the attribute: the
        target moves `scale` of the way from the source reading to 1 / 0, and
        with consistent_margin the reading is first made consistent with the
        request (a face asked to gain the attribute that the conditioner reads
        as already having it is read as 0.5 - margin) -- in the encoding too,
        as evaluate_sdflow.edit_single_attribute does with src_value_in_encoding."""
        if images is None:
            raise ValueError('SDFlow.transform requires aligned source images for identity conditioning.')

        if getattr(self, 'conditioner_input', 'photo') == 'recon' and self.conditioner.recon_fn is None:
            raise ValueError('this run reads the attributes off the reconstruction (--conditioner_input recon): '
                             'call set_generator(G) with the StyleGAN2 generator first')
        src_cond, id_cond, attr_cond = self.conditioner.make_condition(images, inputs, self.id_extractor)
        attr_local_idx = self.class_indices.index(self.attr_num)
        strength = max(0.0, min(float(self.scale), 4.0))
        if self.source_from == 'sources':
            if sources is None:
                raise ValueError("source_from='sources' needs the `sources` attribute readings")
            source_attr = sources[:, self.attr_num].to(attr_cond)
        else:
            source_attr = attr_cond[:, attr_local_idx]
        if direction is not None:
            d = torch.as_tensor(direction, dtype=attr_cond.dtype, device=attr_cond.device)
            d = d.expand(inputs.size(0)) if d.dim() == 0 else d.view(-1)
            if self.consistent_margin is not None:
                m = self.consistent_margin
                source_attr = torch.where(d > 0, source_attr.clamp(max=0.5 - m), source_attr.clamp(min=0.5 + m))
                attr_cond = attr_cond.clone()
                attr_cond[:, attr_local_idx] = source_attr
                src_cond = torch.cat([id_cond, attr_cond], dim=1)
            target = source_attr + strength * ((d > 0).to(source_attr) - source_attr)
        elif self.edit_target == 'train':
            low, high = SOFT_TARGET_TABLE.get(int(self.attr_num), DEFAULT_SOFT_TARGET)
            hard = torch.where(source_attr > 0.5, torch.full_like(source_attr, low),
                               torch.full_like(source_attr, high))
            strength = strength * self.learned_scale.get(int(self.attr_num), 1.0)
            target = source_attr + strength * (hard - source_attr)
        else:
            target = source_attr * (1.0 - strength) + (1.0 - source_attr) * strength
        if self.clamp_edit_target:
            target = target.clamp(0.0, 1.0)

        attr_idx = torch.full((inputs.size(0),), attr_local_idx, device=self.device, dtype=torch.long)
        zero_pad = torch.zeros(inputs.size(0), inputs.size(1), 1).to(self.device)
        z = self.flow(inputs, src_cond, zero_pad)[0]

        new_attr_cond = attr_cond.clone()
        new_attr_cond[:, attr_local_idx] = target
        new_cond = torch.cat([id_cond, new_attr_cond], dim=1)
        new_styles_raw, _ = self.flow(z, new_cond, zero_pad, reverse=True)
        delta = new_styles_raw - inputs
        if self.direction_bank is not None:
            attr_delta = new_attr_cond - attr_cond
            # route_scores: read only by --age_gate_by_strata runs
            delta = self.direction_bank(delta, attr_delta, attr_idx=attr_idx, latent=inputs,
                                        route_scores=attr_cond)
        else:
            delta, _ = gate_delta(self.flow, inputs, delta, attr_cond, new_attr_cond)
        if self.final_delta_max_norm is not None:
            n = delta.reshape(delta.shape[0], -1).norm(dim=1)
            delta = delta * (self.final_delta_max_norm / n.clamp(min=1e-8)).clamp(max=1.0).view(-1, 1, 1)
        return inputs + delta
