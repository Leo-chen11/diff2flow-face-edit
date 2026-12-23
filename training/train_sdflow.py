import argparse
import copy
import math
import json
import os,shutil,sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'models', 'stylegan2'))
sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch import optim
from torch.utils import data
from torchvision.transforms.functional import to_pil_image
from tqdm import tqdm

from common.attr_tables import DEFAULT_SOFT_TARGET, SOFT_TARGET_TABLE, bank_num_k
from common.bank_data import check_training_bank
from common.bank_reliability import measure_bank
from common.loggerx import WANDBLoggerX
from common.id_loss import IDLoss
from common.ops import load_network
from common.version import code_version
from common.face_parser import FACE_CLASSES
from common.region_stat_loss import (dilate_mask, directional_region_area_loss,
                                     directional_region_saturation_loss,
                                     outside_region_preservation_loss)
from models.dataset import IndexedDataset, SDFlowDataset
from models.flows.flow import cnf
from models.layer_gate import attach_gate, check_gate_state, gate_delta
from models.flows.normalization import MovingBatchNormNd
from models.flows.utils import modify_one_attribute, standard_normal_logprob
from models.attribute_estimator import make_attr_classifier
from common.verified_direction import verified_direction
from models.conditioner import IdentityAttributeConditioner
from models.direction_bank import AttributeDirectionBank, _inverse_softplus, bank_mix_at, parse_attr_spec
from models.stylegan2.model import Generator, Discriminator
    

def parse_reg_fine_weight_min_override(spec):
    """Parse '--reg_fine_weight_min_override 39:0.02,20:0.05' into
    {39: 0.02, 20: 0.05} (GLOBAL attribute indices, matching --attribute_index
    entries -- converted to local indices where LearnableRegLossWeights is
    built). Same 'attr:value[,attr:value...]' convention as
    evaluate_sdflow.parse_clip_calibration. Returns {} for None/empty."""
    if not spec:
        return {}
    out = {}
    for chunk in spec.split(','):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.split(':')
        if len(parts) != 2:
            raise ValueError(
                f"--reg_fine_weight_min_override entry {chunk!r} must be 'attr_idx:min_value'")
        idx, val = parts
        out[int(idx)] = float(val)
    return out


class LearnableAttributeScales(nn.Module):
    """Per-attribute learnable training edit scales.

    The scale center is exp(attr_log_scales[i]) and is clamped to a conservative
    range. Random noise is detached so only the scale center learns.
    """

    def __init__(self, n_edit_attrs, min_scale=0.3, max_scale=1.5):
        super().__init__()
        self.n_edit_attrs = int(n_edit_attrs)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.attr_log_scales = nn.Parameter(torch.zeros(self.n_edit_attrs))

    def get_attr_train_scale(self, attr_local_idx, base_noise=0.15):
        if not torch.is_tensor(attr_local_idx):
            attr_local_idx = torch.tensor(
                attr_local_idx,
                device=self.attr_log_scales.device,
                dtype=torch.long,
            )
        else:
            attr_local_idx = attr_local_idx.to(
                device=self.attr_log_scales.device,
                dtype=torch.long,
            )

        center = torch.exp(self.attr_log_scales[attr_local_idx]).clamp(
            self.min_scale,
            self.max_scale,
        )
        if base_noise > 0:
            noise = torch.empty_like(center).uniform_(-base_noise, base_noise).detach()
        else:
            noise = torch.zeros_like(center)
        return (center + noise).clamp(self.min_scale, self.max_scale)

    def current_scales(self):
        with torch.no_grad():
            return torch.exp(self.attr_log_scales).clamp(self.min_scale, self.max_scale)


class LearnableRegLossWeights(nn.Module):
    """Per-attribute learnable weights for the global/coarse/fine W+ regularization
    loss groups, replacing the fixed 2.0/1.0/reg_fine_weight constants that used to be
    shared identically by every attribute. Softplus reparam (same style as
    AttributeDirectionBank.residual_scale_raw) keeps weights positive with no upper
    bound. In practice they only go DOWN: the weights appear only as the
    multipliers of reg_loss, whose gradient with respect to them is always
    positive, so every weight decays to its floor (--reg_weight_min, per-attribute
    --reg_fine_weight_min_override) at a speed set by the meta learning rate. The
    floors are what actually sets the regularisation strength late in training.
    """

    def __init__(self, n_edit_attrs, init_global=2.0, init_coarse=1.0, init_fine=0.5,
                 min_weight=0.1, fine_min_overrides=None):
        super().__init__()
        self.n_edit_attrs = int(n_edit_attrs)
        # Floor on every learned weight. Every main training loss pushes these
        # weights DOWN (regularization only ever hurts the other objectives),
        # and nothing pushes them up, so at full meta lr they degenerate to ~0
        # (observed: fine/attr_39 collapsed 0.5 -> 5e-6 by 46k steps, freeing
        # the fine W+ layers and producing texture/color artifacts). The floor
        # keeps per-attribute REBALANCING learnable while making total collapse
        # impossible.
        self.min_weight = float(min_weight)
        init = torch.tensor([float(init_global), float(init_coarse), float(init_fine)])
        init = init.unsqueeze(0).repeat(self.n_edit_attrs, 1)   # (n_edit_attrs, 3)
        self.log_weights_raw = nn.Parameter(_inverse_softplus(init))

        # Per-(attribute, group) floor, defaulting everywhere to min_weight --
        # a plain scalar clamp reproduces exactly what this class did before
        # fine_min_overrides existed. fine_min_overrides (dict: LOCAL attr
        # index -> float) lets ONE group (fine, W+ layers 4-17) sit lower than
        # the shared floor for specific attributes, without loosening
        # global/coarse (which guard structure/identity) or any other
        # attribute's floor. See --reg_fine_weight_min_override's help text
        # for why fine specifically needed this: probe_noise_texture.py and
        # probe_identity_orthogonal.py both confirmed aging(39) systematically
        # SMOOTHS skin instead of synthesizing wrinkle texture, and
        # inspect_reg_fine_weight.py confirmed this weight sits exactly at
        # the shared floor for every attribute -- still actively discouraging
        # the fine-layer movement --age_dds_fine_layer_start unlocks DDS
        # gradient into specifically to make wrinkles.
        min_floor = torch.full((self.n_edit_attrs, 3), self.min_weight)
        if fine_min_overrides:
            for local_idx, floor in fine_min_overrides.items():
                min_floor[local_idx, 2] = float(floor)
        self.register_buffer('min_floor', min_floor)

    def weights_for(self, attr_local_idx):
        """attr_local_idx: LongTensor [B] -> (B, 3) tensor of [global, coarse, fine] weights."""
        weights = torch.maximum(F.softplus(self.log_weights_raw), self.min_floor)
        return weights[attr_local_idx]

    def current_weights(self):
        with torch.no_grad():
            return torch.maximum(F.softplus(self.log_weights_raw), self.min_floor)


# PRESERVE40_ALLOW, SOFT_TARGET_TABLE, DEFAULT_SOFT_TARGET: common/attr_tables.py

# Local attributes: edits that should only touch a specific facial region.
# Maps absolute CelebA attribute index -> BiSeNet parsing classes defining the
# region the edit is ALLOWED to change (see common/face_parser.py label map).
# Eyeglasses: brows(2,3) + eyes(4,5) + glasses(6). Global attributes such as
# gender(20)/age(39) are intentionally absent — a whole-face region mask would
# make the loss a no-op for them.
LOCAL_REGION_CLASSES = {
    15: [2, 3, 4, 5, 6],
}

# BiSeNet hair class, used by --hair_gray_loss_weight (see that flag's help).
HAIR_REGION_CLASS = [17]


# Startup mechanism report. 144 CLI flags is far more surface than any single
# run uses (a typical command sets ~19), and the ones left at their defaults
# are invisible -- which has repeatedly cost whole training runs: --id_loss_hinge,
# --signed_magnitude_input, --use_attr_lora and --dir_gate_reg_weight
# were each silently inactive across runs that were launched
# specifically to test them, and the mistake only surfaced days later when the
# logs did not match the hypothesis. Printing every switchable mechanism with
# its resolved state turns that class of error into something visible in the
# first ten lines of stdout.
#
# Each entry is (label, value, note-when-notable). The note fires only for
# states worth a second look, so a correct run stays quiet and an unintended
# one does not.
def _mechanism_report(args):
    def onoff(v):
        return 'ON ' if v else 'off'

    edit = [
        ('direction_bank', args.direction_bank_path or 'DISABLED',
         None if args.direction_bank_path else 'no bank -- raw flow delta only'),
        ('  magnitude_latent_cond', onoff(args.magnitude_latent_cond),
         None if args.magnitude_latent_cond else 'magnitude identical for every face'),
        ('  signed_magnitude_input', onoff(args.signed_magnitude_input),
         None if args.signed_magnitude_input else 'add/rm forced to the same magnitude'),
        ('  attr_lora', f'{onoff(args.use_attr_lora)} rank={args.attr_lora_rank}'
         if args.use_attr_lora else 'off', None),
        ('  dir_gate_reg', f'w={args.dir_gate_reg_weight:g}',
         None if args.dir_gate_reg_weight > 0 else 'K-slot gate unsupervised'),
        ('  residual_scale', f'{args.direction_residual_scale:g} (learned from here)', None),
        ('velocity_field', args.velocity_field, None),
        ('flow_bn_stats', args.flow_bn_stats,
         None if args.flow_bn_stats != 'update' else 'train round trip w->z->w is not the identity'),
        ('train_resize', args.train_resize,
         None if args.train_resize != 'nearest' else 'image losses see 1 pixel in 4'),
        ('conditioner_bn', args.conditioner_bn if args.conditioner_bn == 'train'
         else f'freeze after {args.conditioner_bn_freeze_after}',
         None if args.conditioner_bn != 'train' else 'edit direction read with batch stats'),
        ('train_edit_direction', args.train_edit_direction, None),
        ('soft_target_override', args.soft_target_override or 'off', None),
        ('coupled_targets', args.coupled_targets or 'off', None),
    ]

    realism = [
        ('disc_realism', onoff(args.disc_realism_weight > 0), None),
    ]
    if args.disc_realism_weight > 0:
        realism += [
            ('  weight', f'{args.disc_realism_weight:g}', None),
            ('  attrs', str(args.disc_realism_attrs or 'all'), None),
        ]
    realism.append(('attr_disc', (f'w={args.attr_disc_weight:g} conf={args.attr_disc_conf:g} '
                                  f'warmup={args.attr_disc_warmup} lr={args.attr_disc_lr:g} '
                                  f'd_steps={args.attr_disc_d_steps} embed_sn={args.attr_disc_embed_sn}')
                    if args.attr_disc_weight > 0 else 'off', None))
    realism.append(('lr_schedule', args.lr_schedule + (f' (decay last {args.lr_decay_frac:g})'
                                                       if args.lr_schedule == 'wsd' else ''), None))

    # A term whose model is not loaded contributes nothing, whatever its weight.
    dds_on = args.use_diffusion_guidance
    age_dds_w = args.age_diffusion_weight if args.age_diffusion_weight >= 0 else args.diffusion_guidance_weight
    losses = [
        ('kd', args.kd_loss_weight), ('nll', args.nll_loss_weight),
        ('reg', args.reg_loss_weight), ('id', args.id_loss_weight),
        ('counter_attr', args.counter_attr_weight),
        ('preserve_attr (x counter_attr)', args.counter_attr_weight * args.preserve_attr_weight),
        ('coupled_targets', args.coupled_target_weight if args.coupled_targets else 0),
        ('lag_reg', args.lag_reg_weight if args.velocity_field != 'original' else 0),
        (f'transport_kinetic ({args.transport_target} velocity)', args.transport_kinetic_weight),
        (f'transport_jacobian ({args.transport_target} velocity)', args.transport_jacobian_weight),
        ('bank_prior', args.bank_prior_weight
         if args.direction_bank_path and args.bank_mode in ('prior', 'anneal') else 0),
        ('dir_gate_reg', args.dir_gate_reg_weight),
        ('diffusion_dds', args.diffusion_guidance_weight if dds_on else 0),
        ('age_dds', age_dds_w if dds_on else 0),
        ('dds_contrast_prompt', 1.0 if dds_on and args.dds_contrast_prompt else 0),
        ('dds_grad_ratio', args.dds_grad_ratio if dds_on else 0),
        ('dds_n_samples', args.dds_n_samples if dds_on and args.dds_n_samples > 1 else 0),
        (f'dds_skip_attrs({",".join(map(str, args.dds_skip_attrs))})',
         1.0 if dds_on and args.dds_skip_attrs else 0),
        ('dds_ratio_ema', args.dds_ratio_ema if dds_on and args.dds_grad_ratio > 0 else 0),
        (f'dds_project({args.dds_project})',
         1.0 if dds_on and args.dds_grad_ratio > 0 and args.dds_project else 0),
        ('clip_prompt', args.clip_prompt_weight if args.use_clip_prompt_loss else 0),
        ('local_region', args.local_region_loss_weight),
        ('hair_gray', args.hair_gray_loss_weight),
        ('hair_extent', args.hair_extent_loss_weight),
        ('local_region_true_dilate', 1.0 if args.local_region_true_dilate else 0),
        ('target_src_from_recon', 1.0 if args.target_src_from_recon else 0),
        ('extra_teacher', 1.0 if args.extra_teacher_weights else 0),
        ('clip_prompt_bangs', args.clip_prompt_bangs_weight if args.clip_prompt_bangs else 0),
        ('disc_realism', args.disc_realism_weight),
    ]

    shape = [
        ('id_loss', (f'hinge@{args.id_hinge_threshold:g}' if args.id_loss_hinge else 'continuous (1-cos)')
                    + (' outside attr subspace' if args.id_attr_subspace else ''),
         None if args.id_loss_hinge else 'keeps pulling even when identity is already preserved'),
        ('teacher_aug', ('off' if not args.teacher_aug else
                         ('strong' if args.teacher_aug_strong else 'crop/flip/noise')
                         + (f', EOT x{args.teacher_eot}' if args.teacher_eot > 1 else '')
                         + (f' (not {",".join(map(str, args.teacher_eot_skip_attrs))})'
                            if args.teacher_eot_skip_attrs and (args.teacher_eot > 1 or args.teacher_aug_strong)
                            else '')), None),
    ]

    # Settings whose known problem has a fix behind a flag this run leaves off.
    # Nothing here changes the run: it only says so in the first lines of stdout.
    known = []
    if args.use_clip_prompt_loss and args.clip_prompt_weight > 0:
        from models.clip_prompt_loss import _ATTR_PROMPTS
        _have = set(_ATTR_PROMPTS) | ({5} if args.clip_prompt_bangs else set())
        _generic = [int(a) for a in args.attribute_index if int(a) not in _have]
        if _generic:
            known.append((f'clip_prompt: attrs {_generic} have no prompt pair',
                          'they get the generic pair ("a face photo" / "a distorted face photo") with '
                          'the edit\'s sign: a REMOVAL edit of them is pushed toward "a distorted face '
                          'photo"' + (' (5: --clip_prompt_bangs gives Bangs its own pair)'
                                      if 5 in _generic else '')))
    if args.train_edit_direction == 'cond' and not args.target_direction_from_cond:
        known.append(('target_direction_from_cond off',
                      'the flow edits the way the conditioner reads the source, the target / CLIP / DDS '
                      'losses the way the teacher does: opposite pulls on the samples the two read '
                      'differently (logged as dir_disagree_frac)'))
    if args.local_region_loss_weight > 0 and not args.local_region_true_dilate:
        known.append(('local_region_true_dilate off',
                      'the add-edit mask is the eye region BLURRED (a normalized gaussian lowers a '
                      'small region to ~0.5 inside) instead of grown: less room for a frame than '
                      'the removal mask has'))
    if dds_on and args.diffusion_guidance_scale <= 1.0 and not args.dds_contrast_prompt:
        known.append((f'DDS at guidance scale {args.diffusion_guidance_scale:g}, neutral source prompt',
                      'no classifier-free guidance and half the with/without contrast: a weak text '
                      'signal (the dds arms of scripts/launch_bn_ablation.sh use 7.5 and '
                      '--dds_contrast_prompt)'))
    if args.id_cond_dropout > 0:
        known.append((f'id_cond_dropout {args.id_cond_dropout:g} is not rescaled',
                      'training zeroes that share of the identity condition without the 1/(1-p) '
                      'factor, eval feeds all of it: the flow sees a larger identity condition at '
                      'eval than in training'))

    w = 34
    print('\n' + '=' * 62)
    print('ACTIVE MECHANISMS')
    print('=' * 62)
    for title, rows in (('W+ EDITING PATH', edit),
                        ('REALISM PRIOR', realism), ('LOSS SHAPE', shape)):
        print(f'-- {title}')
        for label, val, note in rows:
            line = f'   {label:<{w}} {val}'
            print(f'{line}   <- {note}' if note else line)
    if known:
        print('-- KNOWN ISSUES LEFT ON (unchanged behaviour; listed so they are a choice)')
        for label, note in known:
            print(f'   {label}\n      <- {note}')
    print('-- LOSS WEIGHTS (0 = term contributes nothing)')
    active = [f'{n}={v:g}' for n, v in losses if v and v > 0]
    zeroed = [n for n, v in losses if not v or v <= 0]
    print('   active: ' + ', '.join(active))
    if zeroed:
        print('   zero:   ' + ', '.join(zeroed))
    if args.resume_dir:
        print('-- RESUME')
        print(f'   {"from":<{w}} {args.resume_dir} @ step {args.resume_step}')
        for label, flag, warn in (('direction_bank', args.resume_direction_bank,
                                   'magnitude_net will be RE-INITIALISED'),
                                  ('optimizer', args.resume_optimizer,
                                   'fresh momentum + LR schedule restarts')):
            print(f'   {"  " + label:<{w}} {onoff(flag)}' + ('' if flag else f'   <- {warn}'))
    print('=' * 62 + '\n')


def parse_coupled_targets(spec):
    """'20+:36-,18-;39-:17+' -> {(20, True): [(36, False), (18, False)], (39, False): [(17, True)]}
    keys: (edited attribute, True = add); values: (coupled attribute, True = push up)."""
    out = {}
    for rule in (spec or '').split(';'):
        rule = rule.strip()
        if not rule:
            continue
        head, tail = rule.split(':')
        if head[-1] not in '+-':
            raise ValueError(f'--coupled_targets rule {rule!r}: edited attribute needs + or -')
        out[(int(head[:-1]), head[-1] == '+')] = [
            (int(t.strip()[:-1]), t.strip()[-1] == '+') for t in tail.split(',') if t.strip()]
    return out


def compute_soft_targets(src_vals, attr_local_idx, attribute_index, is_rm=None):
    """attribute_index: the --attribute_index list mapping local -> absolute idx.
    is_rm: optional (B,) bool, the edit direction (True = remove); default
    src_vals > 0.5."""
    if is_rm is None:
        is_rm = src_vals > 0.5
    targets = torch.empty_like(src_vals)
    for local in torch.unique(attr_local_idx):
        abs_idx = int(attribute_index[int(local.item())])
        low, high = SOFT_TARGET_TABLE.get(abs_idx, DEFAULT_SOFT_TARGET)
        mask = attr_local_idx == local
        targets[mask] = torch.where(is_rm[mask],
                                    torch.full_like(src_vals[mask], low),
                                    torch.full_like(src_vals[mask], high))
    return targets


def teacher_augment(src_images, edit_images, enabled=True, noise_std=0.02, out_size=256,
                    ref_images=None, strong=False):
    """Shared-parameter, differentiable augmentation applied to BOTH the source
    and the edited image before the frozen attribute teacher.

    Purpose: break adversarial teacher-fooling. The independent-judge eval shows
    a ~30pp gap between teacher accuracy and CLIP accuracy (e.g. Eyeglasses 91%
    vs 58%), i.e. the generator learns high-frequency patterns that move the
    teacher's logits without a real semantic change. Random crop/flip/resize and
    shared noise destroy such patterns while leaving true semantics intact.
    Gradients still flow to the generator (crop/flip/interpolate/add are all
    differentiable); parameters are shared so src/edit scores stay comparable
    for preserve_loss.

    ref_images: optional third batch given the SAME crop/flip/noise (returned
    third), so another reference can be scored against the edit without a
    second, gradient-carrying teacher pass over the edit.

    strong: also a random down/up-sampling (to 128-256 px and back), a gaussian
    blur (sigma 0-1 px) and a brightness/contrast jitter, all shared like the
    rest. The crop/flip/noise above leave fine high-frequency patterns mostly
    intact; these remove them, and a real edit survives them.
    """
    if not enabled:
        out = (F.interpolate(src_images, (out_size, out_size)),
               F.interpolate(edit_images, (out_size, out_size)))
        if ref_images is not None:
            out = out + (F.interpolate(ref_images, (out_size, out_size)),)
        return out
    H, W = src_images.shape[-2:]
    s = float(torch.empty(1).uniform_(0.85, 1.0))
    ch, cw = int(H * s), int(W * s)
    top = int(torch.randint(0, H - ch + 1, (1,)))
    left = int(torch.randint(0, W - cw + 1, (1,)))
    src = src_images[:, :, top:top + ch, left:left + cw]
    edit = edit_images[:, :, top:top + ch, left:left + cw]
    ref = ref_images[:, :, top:top + ch, left:left + cw] if ref_images is not None else None
    if float(torch.rand(1)) < 0.5:
        src = torch.flip(src, [-1])
        edit = torch.flip(edit, [-1])
        ref = torch.flip(ref, [-1]) if ref is not None else None
    src = F.interpolate(src, (out_size, out_size), mode='bilinear', align_corners=False)
    edit = F.interpolate(edit, (out_size, out_size), mode='bilinear', align_corners=False)
    if ref is not None:
        ref = F.interpolate(ref, (out_size, out_size), mode='bilinear', align_corners=False)
    if strong:
        src, edit, ref = _strong_teacher_aug([src, edit, ref], out_size)
    if noise_std > 0:
        noise = torch.randn_like(edit) * noise_std
        src = (src + noise).clamp(-1, 1)
        edit = (edit + noise).clamp(-1, 1)
        ref = (ref + noise).clamp(-1, 1) if ref is not None else None
    return (src, edit) if ref is None else (src, edit, ref)


def _strong_teacher_aug(images, out_size):
    """Down/up-sampling, blur and brightness/contrast with one draw of
    parameters for every tensor in images (None entries pass through)."""
    r = int(torch.randint(out_size // 2, out_size + 1, (1,)))
    sigma = float(torch.empty(1).uniform_(0.0, 1.0))
    contrast = float(torch.empty(1).uniform_(0.9, 1.1))
    brightness = float(torch.empty(1).uniform_(-0.1, 0.1))
    kernel = None
    if sigma > 0.1:
        k = torch.arange(5, dtype=torch.float32) - 2
        k = torch.exp(-k ** 2 / (2 * sigma ** 2))
        k = k / k.sum()
        kernel = (k[:, None] * k[None, :])
    out = []
    for x in images:
        if x is None:
            out.append(None)
            continue
        if r < out_size:
            x = F.interpolate(F.interpolate(x, (r, r), mode='area'), (out_size, out_size),
                              mode='bilinear', align_corners=False)
        if kernel is not None:
            w = kernel.to(x).expand(x.shape[1], 1, 5, 5)
            x = F.conv2d(F.pad(x, (2, 2, 2, 2), mode='reflect'), w, groups=x.shape[1])
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - m) * contrast + m + brightness).clamp(-1, 1)
        out.append(x)
    return out


def resolve_resume_save_dir(resume_dir):
    if resume_dir is None:
        return None
    if os.path.basename(os.path.normpath(resume_dir)) == 'save_models':
        return resume_dir
    return os.path.join(resume_dir, 'save_models')


def load_module_checkpoint(module, save_dir, prefix, step, strict=False):
    ckpt_path = os.path.join(save_dir, '{}-{}'.format(prefix, str(step).zfill(7)))
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f'[Resume] missing {prefix} checkpoint: {ckpt_path}')
    state = torch.load(ckpt_path, map_location='cpu')
    if prefix == 'prior':
        check_gate_state(module, state)
    result = module.load_state_dict(state, strict=strict)
    print(f'[Resume] loaded {prefix} from {ckpt_path}')
    if not strict and (result.missing_keys or result.unexpected_keys):
        print(
            f'[Resume] {prefix} non-strict load: '
            f'missing={result.missing_keys}, unexpected={result.unexpected_keys}'
        )


@torch.no_grad()
def update_ema(ema_module, module, decay):
    """In-place EMA update: ema_module <- decay * ema_module + (1 - decay) * module.
    Buffers (e.g. frozen direction_units) are copied directly, not averaged."""
    ema_params = dict(ema_module.named_parameters())
    for name, p in module.named_parameters():
        ema_params[name].mul_(decay).add_(p.detach(), alpha=1.0 - decay)
    ema_buffers = dict(ema_module.named_buffers())
    for name, b in module.named_buffers():
        ema_buffers[name].copy_(b)


def make_ema_copy(module):
    """Deep-copy a module into a frozen (no-grad, eval-mode) EMA shadow starting
    identical to the live weights."""
    ema = copy.deepcopy(module)
    ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema


def save_ema_checkpoints(save_root, step, ema_modules):
    """Save EMA shadow modules under save_models_ema/ using the same prefix
    naming convention as logger.checkpoints() uses under save_models/, so
    eval scripts can load them unmodified by pointing --ckpt_dir at
    save_models_ema/ instead of save_models/."""
    ema_dir = os.path.join(save_root, 'save_models_ema')
    os.makedirs(ema_dir, exist_ok=True)
    for name, module in ema_modules.items():
        torch.save(
            module.state_dict(),
            os.path.join(ema_dir, '{}-{}'.format(name, str(step).zfill(7))),
        )


def save_best_checkpoints(save_root, step, logger, ema_modules, metric, metric_name):
    """Mirror the run layout under <save_root>/best/ so eval tooling works unchanged.

    Writes save_models/, save_models_ema/ and a copy of config.json, which is
    what apply_run_config() and _latest_step() expect -- so evaluating the best
    checkpoint is just --checkpoint_dir <run>/best with no other flags. Previous
    contents are cleared first, so exactly one step remains and auto-detection
    picks it.
    """
    best_root = os.path.join(save_root, 'best')
    models_dir = os.path.join(best_root, 'save_models')
    ema_dir = os.path.join(best_root, 'save_models_ema')
    for d in (models_dir, ema_dir):
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)

    for name, module in zip(logger.module_names, logger.modules):
        torch.save(module.state_dict(),
                   os.path.join(models_dir, '{}-{}'.format(name, str(step).zfill(7))))
    for name, module in (ema_modules or {}).items():
        torch.save(module.state_dict(),
                   os.path.join(ema_dir, '{}-{}'.format(name, str(step).zfill(7))))

    cfg_src = os.path.join(save_root, 'config.json')
    if os.path.exists(cfg_src):
        shutil.copy2(cfg_src, os.path.join(best_root, 'config.json'))

    with open(os.path.join(best_root, 'best_info.json'), 'w') as f:
        json.dump({'step': int(step), 'metric_name': metric_name,
                   'metric': float(metric)}, f, indent=2)
    print(f'** new best {metric_name}={metric:.4f} at step {step} -> {best_root}')


def resize_generated(images, size, mode):
    """G's 1024 output down to the training resolution (--train_resize).
    nearest keeps 1 pixel in 4 at 1024 -> 512, so every image-space loss
    reaches only those pixels; area averages each 2x2 block, which is what
    the real photos' bilinear Resize does at exactly half size."""
    if mode == 'nearest':
        return F.interpolate(images, size)
    return F.interpolate(images, size, mode=mode)


def cap_delta_norm(delta, max_norm):
    if max_norm is None or max_norm <= 0:
        clip = torch.ones(delta.shape[0], device=delta.device, dtype=delta.dtype)
        return delta, clip
    delta_norm = delta.reshape(delta.shape[0], -1).norm(dim=1)
    clip = (float(max_norm) / delta_norm.clamp(min=1e-8)).clamp(max=1.0)
    return delta * clip.view(-1, 1, 1), clip


def generate_test_image(flow_model:torch.nn.Module,
                        stylegan2_model:torch.nn.Module,
                        test_id_cond:torch.Tensor,
                        test_attr_cond:torch.Tensor,
                        ori_img:torch.Tensor,
                        origin_latent:torch.Tensor,
                        attributes:torch.Tensor,
                        mid_latent:torch.Tensor,
                        img_size=256,
                        direction_bank=None,
                        preview_scale=0.6,
                        args=None):
    batchsize = ori_img.shape[0]
    
    #ori_img = F.interpolate(ori_img,(1024,1024))
    #img_ori = torchvision.utils.make_grid(ori_img,nrow=1,normalize=True,value_range=(-1,1))
    #img_recon = stylegan2_model().clamp(-1,1)
    img_recon_full = stylegan2_model([origin_latent.squeeze(1)],input_is_latent=True,randomize_noise=False)[0].clamp(-1, 1)
    img_recon_batch = F.interpolate(img_recon_full, ori_img.shape[2:])
    img_recon = torchvision.utils.make_grid(img_recon_batch,nrow=1,normalize=True,value_range=(-1,1))

    # images = [img,ori, img_recon]
    images = [img_recon]

    # generate attributes-change face one by one
    groups = attributes.shape[-1]
    zero_padding = torch.zeros((batchsize,18,1)).to(origin_latent)
    for i in tqdm(range(groups)):
        new_attr_cond = test_attr_cond.detach().clone()
        src = test_attr_cond[:, i]
        new_attr_cond[:, i] = src * (1.0 - preview_scale) + (1.0 - src) * preview_scale
        new_cond = torch.cat([test_id_cond.detach(), new_attr_cond], dim=1)

        new_latents_raw, _ = flow_model(mid_latent, new_cond, zero_padding, reverse=True)
        source_latent = origin_latent.squeeze(1)
        if direction_bank is not None:
            attr_idx = torch.full((batchsize,), i, device=origin_latent.device, dtype=torch.long)
            flow_delta = new_latents_raw - source_latent
            attr_delta = new_attr_cond - test_attr_cond
            guided_delta = direction_bank(flow_delta, attr_delta, attr_idx=attr_idx, latent=source_latent,
                                          route_scores=test_attr_cond)
            if args is not None:      # the same final cap the training step applies
                guided_delta, _ = cap_delta_norm(guided_delta, args.final_delta_max_norm)
            new_latents = source_latent + guided_delta
        elif hasattr(flow_model, 'layer_gate'):
            delta, _ = gate_delta(flow_model, source_latent, new_latents_raw - source_latent,
                                  test_attr_cond, new_attr_cond)
            if args is not None:
                delta, _ = cap_delta_norm(delta, args.final_delta_max_norm)
            new_latents = source_latent + delta
        else:
            new_latents = new_latents_raw

        #tmp = stylegan2_model(new_latents).clamp(-1,1)
        tmp = stylegan2_model([new_latents], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        tmp = F.interpolate(tmp, ori_img.shape[2:])
        tmp = torchvision.utils.make_grid(tmp,nrow=1,normalize=True,value_range=(-1,1))
        images.append(tmp)

    merge = torch.cat(images,dim=2)
    merge = to_pil_image(merge).resize((img_size*(groups+1),img_size*batchsize))
    return merge


def _lookup_dataset_pred(dataset, index):
    file = dataset.image_list[index]
    return dataset._lookup_precomputed(dataset.preds, file)


def _build_fixed_preview_batch(dataset, attribute_index, batch_size):
    attr_ids = [int(i) for i in attribute_index]
    selected = []

    def add_index(idx):
        if idx not in selected and len(selected) < batch_size:
            selected.append(idx)

    preds = []
    for idx in range(len(dataset)):
        pred = _lookup_dataset_pred(dataset, idx)
        preds.append(pred[attr_ids].float())
    preds = torch.stack(preds, dim=0)

    # For each edited attribute, keep one low-score and one high-score source.
    # This makes every preview grid expose add/remove behavior at every checkpoint.
    for local_idx in range(len(attr_ids)):
        values = preds[:, local_idx]
        low_order = torch.argsort(values, descending=False)
        high_order = torch.argsort(values, descending=True)
        for idx in low_order.tolist():
            add_index(idx)
            break
        for idx in high_order.tolist():
            add_index(idx)
            break

    for idx in range(len(dataset)):
        add_index(idx)
        if len(selected) >= batch_size:
            break

    imgs, latents, all_preds = [], [], []
    for idx in selected:
        img, latent, pred = dataset[idx]
        imgs.append(img)
        latents.append(latent)
        all_preds.append(pred)

    return torch.stack(imgs, dim=0), torch.stack(latents, dim=0), torch.stack(all_preds, dim=0), selected


def _collect_dataset_attr_scores(dataset, attribute_index):
    attr_ids = [int(i) for i in attribute_index]
    scores = []
    for idx in range(len(dataset)):
        pred = _lookup_dataset_pred(dataset, idx)
        scores.append(pred[attr_ids].float())
    return torch.stack(scores, dim=0)


class ScoreBalancedBatchSampler(data.Sampler):
    """Per step: pick the attribute being edited, draw half the batch from its
    low-score pool and half from its high-score pool, so add and rm edits of
    that attribute are balanced.

    align_global_step: the training loop decides which attribute a step edits
    with n_iter % num_attrs, where n_iter = start_step + epoch *
    len(train_loader) + i. This sampler used to use step % num_attrs with
    `step` restarting at 0 every epoch. The two agree only when start_step
    and steps_per_epoch are both multiples of num_attrs; every --resume_dir
    continuation in the v23->v29 chain started at a step that is not
    (55000, 85000, 125000 are all non-multiples of 3), so in those runs the
    pools feeding each batch belonged to a DIFFERENT attribute than the one
    being edited -- the balancing landed on the wrong attribute. With
    align_global_step the sampler counts the same global step the loop does
    (step_offset = start_step). Off by default only so older commands
    reproduce; there is no reason to leave it off in a new run.

    gender_scores / gender_balance_attrs: for the listed local attribute
    indices, each of the low/high pools is split again by source gender
    (gender score >= 0.5 -> male) and drawn half from each, so the edit is
    not learned mostly on one gender. See --age_gender_balance.
    """

    def __init__(self, attr_scores, batch_size, steps_per_epoch,
                 low_threshold=0.35, high_threshold=0.65, seed=0,
                 align_global_step=False, step_offset=0,
                 gender_scores=None, gender_balance_attrs=None):
        self.attr_scores = attr_scores.float().cpu()
        self.batch_size = int(batch_size)
        self.steps_per_epoch = int(steps_per_epoch)
        self.low_threshold = float(low_threshold)
        self.high_threshold = float(high_threshold)
        self.seed = int(seed)
        self.num_attrs = int(attr_scores.shape[1])
        self.epoch = 0
        self.align_global_step = bool(align_global_step)
        self.step_offset = int(step_offset)
        self.gender_scores = (gender_scores.float().cpu()
                              if gender_scores is not None else None)
        self.gender_balance_attrs = set(gender_balance_attrs or [])
        self._build_pools()

    def _build_pools(self):
        all_indices = torch.arange(self.attr_scores.shape[0])
        self.low_pools = []
        self.high_pools = []
        for attr_idx in range(self.num_attrs):
            scores = self.attr_scores[:, attr_idx]
            low = all_indices[scores <= self.low_threshold]
            high = all_indices[scores >= self.high_threshold]

            if low.numel() == 0:
                low = torch.argsort(scores, descending=False)[:max(self.batch_size, 1)]
            if high.numel() == 0:
                high = torch.argsort(scores, descending=True)[:max(self.batch_size, 1)]

            self.low_pools.append(low.tolist())
            self.high_pools.append(high.tolist())

        # Gender sub-pools, only for the attributes asked for. A side whose
        # male or female half is empty keeps its unsplit pool rather than
        # silently drawing from one gender only.
        self.gender_pools = {}
        if self.gender_scores is not None:
            for attr_idx in self.gender_balance_attrs:
                for side, pool in (('low', self.low_pools[attr_idx]),
                                   ('high', self.high_pools[attr_idx])):
                    male = [i for i in pool if self.gender_scores[i] >= 0.5]
                    female = [i for i in pool if self.gender_scores[i] < 0.5]
                    if male and female:
                        self.gender_pools[(attr_idx, side)] = {'m': male, 'f': female}

    def attr_for_step(self, step):
        """Local attribute index the batch at within-epoch `step` is built
        for. Must match the training loop's n_iter % num_attrs to be useful."""
        if self.align_global_step:
            return (self.step_offset + self.epoch * self.steps_per_epoch + step) % self.num_attrs
        return step % self.num_attrs

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)

        cursors = {}
        shuffled = {}
        for attr_idx in range(self.num_attrs):
            for side, pool in [('low', self.low_pools[attr_idx]), ('high', self.high_pools[attr_idx])]:
                order = torch.randperm(len(pool), generator=generator).tolist()
                shuffled[(attr_idx, side)] = [pool[i] for i in order]
                cursors[(attr_idx, side)] = 0

        def take(attr_idx, side, count):
            key = (attr_idx, side)
            pool = shuffled[key]
            result = []
            while len(result) < count:
                cursor = cursors[key]
                remain = len(pool) - cursor
                if remain <= 0:
                    order = torch.randperm(len(pool), generator=generator).tolist()
                    pool = [pool[i] for i in order]
                    shuffled[key] = pool
                    cursors[key] = 0
                    cursor = 0
                    remain = len(pool)
                n = min(count - len(result), remain)
                result.extend(pool[cursor:cursor + n])
                cursors[key] = cursor + n
            return result

        low_count = self.batch_size // 2
        high_count = self.batch_size - low_count
        def take_side(attr_idx, side, count):
            key = (attr_idx, side)
            if key not in self.gender_pools:
                return take(attr_idx, side, count)
            # Alternate which gender gets the odd sample so odd counts
            # (batch 4 -> 2 per side, fine; batch 6 -> 3) still balance out
            # over steps instead of always favouring one gender.
            parity = int(torch.randint(0, 2, (1,), generator=generator))
            n_m = count // 2 + (count % 2) * parity
            n_f = count - n_m
            return take(attr_idx, side + '_m', n_m) + take(attr_idx, side + '_f', n_f)

        for (attr_idx, side), halves in self.gender_pools.items():
            for g, pool in halves.items():
                order = torch.randperm(len(pool), generator=generator).tolist()
                shuffled[(attr_idx, side + '_' + g)] = [pool[i] for i in order]
                cursors[(attr_idx, side + '_' + g)] = 0

        for step in range(self.steps_per_epoch):
            attr_idx = self.attr_for_step(step)
            batch = take_side(attr_idx, 'low', low_count) + take_side(attr_idx, 'high', high_count)
            perm = torch.randperm(len(batch), generator=generator).tolist()
            yield [batch[i] for i in perm]

    def __len__(self):
        return self.steps_per_epoch


def apply_id_condition_dropout(id_cond, drop_prob):
    drop_prob = max(0.0, min(float(drop_prob), 0.95))
    if drop_prob <= 0:
        return id_cond
    keep_prob = 1.0 - drop_prob
    mask = torch.empty_like(id_cond).bernoulli_(keep_prob)
    return id_cond * mask


def freeze_flow_bn(flow_model):
    """Stop the flow's MovingBatchNorm layers from updating their running
    stats (see --flow_bn_stats). They already normalize with the running
    stats in train mode (bn_lag=0); the update after each forward call is
    what made a training step's reverse use other stats than its forward."""
    layers = [m for m in flow_model.modules() if isinstance(m, MovingBatchNormNd)]
    for m in layers:
        m.update_stats = False
    return layers


@torch.no_grad()
def calibrate_flow_bn(flow_model, conditioner, id_extractor, dataset, loader, n_batches):
    """--flow_bn_stats dataset: set each flow BatchNorm's running stats from
    data instead of the last ~10 training batches. The first (input) layer
    gets the exact per-channel moments of every training W+ latent; each
    later one gets moments of its input averaged over n_batches of the
    training loader, passed through the layers before it in eval mode.
    Pooled over the 18 W+ layers, as the layer's own update pools them."""
    chain = flow_model.chain
    bns = [i for i, m in enumerate(chain) if isinstance(m, MovingBatchNormNd)]
    def moments(s1, s2, n):
        mean = s1 / n
        var = (s2 / n - mean.pow(2)) * n / max(n - 1, 1)     # unbiased, as torch.var
        return mean.float(), var.clamp(min=0).float()

    s1 = s2 = 0.0
    n = 0
    for f in dataset.image_list:     # streamed: stacking every latent would copy ~2 GB
        x = dataset._lookup_precomputed(dataset.latents, f).double()
        x = x.reshape(-1, x.shape[-1])
        s1, s2, n = s1 + x.sum(0), s2 + x.pow(2).sum(0), n + x.shape[0]
    mean, var = moments(s1, s2, n)
    chain[bns[0]].running_mean.copy_(mean)
    chain[bns[0]].running_var.copy_(var)
    print(f'** flow BN {bns[0]}: stats from all {len(dataset.image_list)} training latents')
    if len(bns) == 1:
        return
    was_flow, was_cond = flow_model.training, conditioner.training
    flow_model.eval()
    conditioner.eval()
    try:
        for target in bns[1:]:
            s1 = s2 = 0.0
            n = 0
            for b, datas in enumerate(loader):
                if b >= n_batches:
                    break
                img, latent = datas[0].cuda(), datas[1].cuda()
                cond, _, _ = conditioner.make_condition(img, latent, id_extractor)
                x = latent
                for k in range(target):
                    x = chain[k](x, cond, None, None, False)
                x = x.reshape(-1, x.shape[-1]).double()
                s1, s2, n = s1 + x.sum(0), s2 + x.pow(2).sum(0), n + x.shape[0]
            mean, var = moments(s1, s2, n)
            chain[target].running_mean.copy_(mean)
            chain[target].running_var.copy_(var)
            print(f'** flow BN {target}: stats from {n // 18} latents ({n_batches} batches)')
    finally:
        flow_model.train(was_flow)
        conditioner.train(was_cond)


def freeze_conditioner_bn(conditioner):
    """--conditioner_bn freeze: the conditioner's BatchNorm layers normalize
    with their running stats in training too, so the reading that decides
    each training edit's direction is the one eval gets. Their affine
    weights still train. Re-applied every step: .train() (the preview's
    mode restore) switches them back."""
    for m in conditioner.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def set_transport_reg(flow_model, on, target='full'):
    """Turn the transport regularizer states of every CNF block of the flow on or off, measuring
    target 'full' (the whole velocity, RNODE) or 'attr' (only the attribute part of a decomposed field,
    --transport_target). Returns the number of CNF blocks."""
    from models.flows.odefunc import LAGDOFODEnet, ODEfunc
    if target == 'attr' and on and not any(isinstance(m, LAGDOFODEnet) for m in flow_model.modules()):
        raise SystemExit("--transport_target attr needs a decomposed velocity field "
                         "(--velocity_field dof, lag or lag_dof); 'original' has no attribute part")
    n = 0
    for m in flow_model.modules():
        if hasattr(m, 'transport_reg'):
            m.transport_reg = bool(on)
            n += 1
        if isinstance(m, ODEfunc):
            m.transport_target = target
    return n


def collect_transport(flow_model):
    """(kinetic, jacobian) of the flow's LAST solve, summed over its CNF blocks, per W+ dimension
    (like the NLL's / (18 * 512)) and averaged over the batch; None when nothing was tracked.
    Read right after the prior(...) call it belongs to: the next call overwrites it."""
    kin, jac = [], []
    for m in flow_model.modules():
        r = getattr(m, '_last_transport', None)
        if r is not None:
            kin.append(r[0].flatten(1).sum(1))
            jac.append(r[1].flatten(1).sum(1))
    if not kin:
        return None
    dims = 18 * 512
    return torch.stack(kin).sum(0).mean() / dims, torch.stack(jac).sum(0).mean() / dims


def row_offset_stats(flow_model):
    """--velocity_layer_embed: mean |offset| of the per-W+-row gate logits and biases, and how much the
    rows differ (the mean over units of the std across the 18 rows). 0 = the old, row-blind field."""
    g, b, spread = [], [], []
    for n, p in flow_model.named_parameters():
        if '.row_gate.' in n or '.row_bias.' in n:
            (g if '.row_gate.' in n else b).append(p.detach().abs().mean())
            spread.append(p.detach().std(0).mean())
    if not g:
        return None
    return torch.stack(g).mean(), torch.stack(b).mean(), torch.stack(spread).mean()


def flow_nfe(flow_model):
    """Function evaluations of the flow's last solve (forward and, if run, its adjoint backward)."""
    return sum(m.num_evals() for m in flow_model.modules() if hasattr(m, 'num_evals'))


def collect_lag_dof_losses(flow_model):
    losses = []
    for module in flow_model.modules():
        if hasattr(module, 'odefunc') and hasattr(module.odefunc.diffeq, 'regularization_losses'):
            losses.append(module.odefunc.diffeq.regularization_losses())
    if not losses:
        return None
    out = {}
    for key in losses[0]:
        out[key] = torch.stack([item[key] for item in losses]).mean()
    return out


'''
CUDA_VISIBLE_DEVICES=2 python train_sdflow.py --attribute_index 15 20 39 
'''

if __name__ == '__main__':
    
    parser = argparse.ArgumentParser(description="StyleFlow trainer")
    
    parser.add_argument("--latent_file",default='./data/ffhq_e4e_latents.pth', type=str, help="path to the latents")
    parser.add_argument("--preds_file",default='./data/ffhq_e4e_preds.pth', type=str, help="path to the preds")
    parser.add_argument('--index_file',default='./data/ffhq.txt',type=str)
    parser.add_argument('--image_root',default='data/FFHQ',type=str)
    
    # parameters for model structure
    parser.add_argument("--flow_modules", type=str, default='512-512-512-512-512')
    parser.add_argument("--num_blocks", type=int, default=1)
    parser.add_argument('--velocity_field', default='lag_dof', choices=['original', 'lag', 'dof', 'lag_dof'],
                        help='LAG-DOF decomposed CNF velocity (or its lag / dof half). original: the '
                             'released SDFlow\'s single shared velocity network (models/flows/odefunc.py '
                             'ODEnet), no attribute / base split and no layer gate -- the control for the '
                             'dof architecture under the same training recipe; its checkpoints do not load '
                             'into the other fields, so a comparison retrains from step 0. (The older '
                             'original-plus-per-attribute-layer-mask variant was removed.)')
    parser.add_argument('--lag_gate_hidden_dim', type=int, default=64)
    parser.add_argument('--lag_gate_init_bias', type=float, default=-0.5)
    parser.add_argument('--flow_bn_stats', default='update', choices=['update', 'freeze', 'dataset'],
                        help='Running stats of the flow\'s MovingBatchNorm layers. update (default, '
                             'every earlier run): each training forward moves them by 0.1 toward '
                             'the batch, so the same step\'s reverse uses other stats than its '
                             'forward -- the round trip w -> z -> w is not the identity in training '
                             '(it is in eval) and the offset follows the attribute the batch was '
                             'balanced for; the stats a checkpoint saves are those of its last ~10 '
                             'batches. freeze: never update (keeps the init stats, or the resumed '
                             'checkpoint\'s -- use this with --resume_dir). dataset: set them from '
                             'the training latents before step 0 (see --flow_bn_calib_batches), '
                             'then freeze; new runs only.')
    parser.add_argument('--flow_bn_calib_batches', type=int, default=50,
                        help='With --flow_bn_stats dataset: training batches used for the stats of '
                             'the flow BatchNorm after the CNF (the input one uses every latent).')
    parser.add_argument("--attribute_index",nargs='*',default=[15,20,39], type=int, help="list of the face attributes index of CelebA")
    parser.add_argument("--stygan2_weights",default='./data/stylegan2-ffhq-config-f.pt',type=str,help='stylegan2 weights path')
    
    # parameters for save and name
    parser.add_argument("--model_name",default='SDFlow',type=str,help="model name")
    parser.add_argument('--run_name',default='default',type=str,help='this run name')
    parser.add_argument('--wandb_project', default='SDFlow', type=str, help='wandb project name')
    parser.add_argument('--wandb_entity', default=None, type=str, help='wandb user or team name')
    parser.add_argument('--wandb_mode', default='online', choices=['online', 'offline', 'disabled'], help='wandb logging mode')
    parser.add_argument('--print_freq', type=int, default=10,help='print frequency')
    parser.add_argument('--save_freq', type=int, default=5000,help='save frequency')
    
    
    # parameters for training 
    parser.add_argument("--img_size",type=int,default=512,help="image size for model")
    parser.add_argument("--batch", type=int, default=8, help="batch size")
    parser.add_argument("--num_workers", type=int, default=16, help="number of workers")
    parser.add_argument("--epochs", type=int, default=10, help="number of epochs")
    parser.add_argument('--max_steps', type=int, default=None,
                        help='Length of THIS run in iterations (the same unit as --resume_step '
                             'and checkpoint step numbers), counted from --resume_step. When set: '
                             'training stops after exactly this many iterations, a checkpoint is '
                             'always written at the final step, and the cosine LR schedule spans '
                             'exactly this run -- it starts at --lr and anneals to 1e-6 by the '
                             'last step, overriding --epochs. '
                             'WHY: without it, T_max = epochs * len(train_loader) (~10 epochs, '
                             'well over 100k iterations), but every run in this project has been '
                             'stopped by hand after 30-40k, i.e. still in the first stretch of the '
                             'cosine, and every --resume_dir continuation rebuilt the scheduler '
                             'from the top. The v23->v24->v26->v27 chain therefore trained at '
                             'close to peak LR the entire time and was never annealed, so none of '
                             'its checkpoints is a converged one. With this flag each run is a '
                             'complete warm-restart cycle whose final checkpoint is at low LR. '
                             'Pair with --resume_optimizer to keep Adam\'s moment estimates across '
                             'the restart instead of re-estimating them from scratch. '
                             'Default (unset): identical behavior to before this flag existed.')
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument('--meta_lr_mult', type=float, default=1.0,
                        help='LR multiplier for magnitude meta-params (attr_scales, '
                             'reg_loss_weights, direction-bank residual_scale). The old '
                             'hardcoded 0.1 froze them at init for the whole run.')
    parser.add_argument('--id_cond_dim', type=int, default=32)
    parser.add_argument('--id_cond_scale', type=float, default=0.25)
    parser.add_argument('--attr_backbone', default='resnet50',
                        help='ResNet backbone for original/fused conditioner attribute features.')
    parser.add_argument('--conditioner_backbone', default='resnet',
                        choices=['resnet', 'clip', 'resnet_clip'],
                        help='Feature backbone for attr condition: original ResNet estimator, CLIP-only, or ResNet+CLIP fused.')
    parser.add_argument('--clip_model', default='ViT-B/32',
                        help='OpenAI CLIP model name for clip/resnet_clip conditioner.')
    parser.add_argument('--fused_hidden_dim', type=int, default=256,
                        help='Hidden dim of the trainable CLIP/fused projection head.')
    parser.add_argument('--id_cond_dropout', type=float, default=0.2,
                        help='Training-only dropout on identity condition to stop identity from suppressing edits.')
    parser.add_argument('--conditioner_bn', default='train', choices=['train', 'freeze'],
                        help='The conditioner\'s BatchNorm layers. train (default, every earlier run): '
                             'batch statistics of 8 images, half of them with the edited attribute, '
                             'while eval uses the running stats -- the reading that sets the edit '
                             'direction (conditioner > 0.5) differs between training and eval. '
                             'freeze: running stats in training too, no updates; affine weights '
                             'still train. Also stops the frozen ResNet of --conditioner_backbone '
                             'resnet_clip from updating its BN stats. See --conditioner_bn_freeze_after.')
    parser.add_argument('--conditioner_bn_freeze_after', type=int, default=0,
                        help='With --conditioner_bn freeze: steps of this run before freezing. 0 for '
                             'a --resume_dir run (keeps the checkpoint\'s stats); a few thousand for '
                             'a new run, whose ResNet50 stats are ImageNet\'s under another input '
                             'normalization.')
    # Independent-judge eval evidence: the model is deployed at edit strengths
    # 0.9-1.25, but the old 0.35-0.55 range meant training never saw anything
    # stronger than 0.55 and inference had to extrapolate. Cover the deployed
    # range instead.
    parser.add_argument('--train_scale_min', type=float, default=0.5,
                        help='With --train_scale_max: only (max - min) / 2 is used, as the '
                             'half-width of the random noise added to each attribute\'s learned '
                             'edit-strength centre (LearnableAttributeScales, starts at 1.0, '
                             'clamped to [0.3, 1.5]). The defaults give strengths of about '
                             '0.8-1.2 at the start, not 0.5-0.9.')
    parser.add_argument('--train_scale_max', type=float, default=0.9,
                        help='See --train_scale_min.')
    parser.add_argument('--attribute_sampling', default='cycle', choices=['cycle', 'random'],
                        help='cycle trains attributes in a balanced round-robin order.')
    parser.add_argument('--score_balanced_sampling', dest='score_balanced_sampling', action='store_true', default=True,
                        help='Use low/high source-score balanced batches for each cycled attribute.')
    parser.add_argument('--score_balance_low', type=float, default=0.35)
    parser.add_argument('--score_balance_high', type=float, default=0.65)
    parser.add_argument('--align_sampler_global_step', action=argparse.BooleanOptionalAction,
                        default=True,
                        help='Make ScoreBalancedBatchSampler pick each batch for the SAME '
                             'attribute the training loop edits at that step (n_iter %% '
                             'num_attrs, counted from --resume_step). Without it, any resume '
                             'whose --resume_step (or steps/epoch) is not a multiple of the '
                             'number of attributes balances the wrong attribute. Default on; '
                             '--no-align_sampler_global_step reproduces runs from before.')
    parser.add_argument('--age_gender_balance', action='store_true', default=False,
                        help='For the age attribute (39) only, split its low/high source '
                             'pools again by source Male score (preds index 20, >=0.5 = male) '
                             'and draw each side half male / half female, so aging is not '
                             'learned mostly on one gender. Implies --align_sampler_global_step '
                             '(balancing is meaningless if the batch goes to another attribute). '
                             'Needs score-balanced cycle sampling. Default off.')
    parser.add_argument('--preview_scale', type=float, default=0.50)
    parser.add_argument('--preview_mode', default='fixed_balanced',
                        choices=['fixed_balanced', 'rolling'],
                        help='fixed_balanced reuses the same attribute-balanced preview batch every checkpoint.')
    # parameters for loss weight
    parser.add_argument("--nll_loss_weight", type=float, default=1)
    parser.add_argument("--reg_loss_weight", type=float, default=0.1)
    parser.add_argument('--kd_loss_weight',type=float,default=1)
    parser.add_argument('--id_loss_weight',type=float,default=0.35)
    parser.add_argument('--attribute_weights', default='./data/r34_a40_age_256_classifier.pth', type=str)
    parser.add_argument('--attribute_backbone', default='r34', choices=['r34', 'r50', 'convnext_b512', 'convnext_b512_pm1'],
                        help='Backbone of --attribute_weights, the training teacher (r34 = the '
                             'original). The soft-target table and ID thresholds were tuned on r34.')
    parser.add_argument('--extra_teacher_weights', default=None,
                        help='A second training teacher, e.g. ./data/convnext_base_a40_512_classifier.pth '
                             'with --extra_teacher_backbone convnext_b512. The editor learns to fool the '
                             'one teacher it trains against; with a second architecture a forgery has to '
                             'fool both (multi_v1_min_2teach_seed1: the r34-vs-R50 gap halved on Male, '
                             'Young and Bangs, Bangs +2.5-3 pp R50 / +7 pp r18 at matched ID). Must not '
                             'be an evaluation judge.')
    parser.add_argument('--extra_teacher_backbone', default='convnext_b512', choices=['r34', 'r50', 'convnext_b512', 'convnext_b512_pm1'])
    parser.add_argument('--teacher_combine', default='mean', choices=['mean', 'min'],
                        help="How the teachers' probabilities enter the losses. mean: averaged everywhere. "
                             'min: the target loss reads, per sample, the teacher LESS convinced the edit '
                             'reached its end (done only when every teacher agrees); the other attributes '
                             'use the mean.')
    parser.add_argument('--counter_attr_weight', type=float, default=0.6)
    parser.add_argument('--preserve_attr_weight', type=float, default=0.6)
    parser.add_argument('--seed', type=int, default=0,
                        help='Seeds torch and the training batch sampler. Rerun one config with '
                             'another seed to measure run-to-run variation. Default 0 (the '
                             'previously hard-coded value).')
    parser.add_argument('--soft_target_override', default=None,
                        help="Per-attribute soft-target ends 'attr:low:high[,...]' (absolute "
                             "CelebA ids), replacing SOFT_TARGET_TABLE's entry for training: low is "
                             "where a removal edit is pulled, high an addition, for both the flow "
                             "target and the target loss. E.g. 20:0.05:0.80 pushes male->female "
                             "edits further (their failures sit where the r34 teacher already "
                             "reads ~0.8 while the R50 judge reads ~0.98). Default: the table.")
    parser.add_argument('--coupled_targets', default=None,
                        help="Attributes an edit must also move: 'A<+|->:B<+|->[,B<+|->...]"
                             "[;...]' (absolute ids). When attribute A is added (+) or removed (-), "
                             "each listed B is pushed up (+, r34 prob >= 0.7) or down (-, <= 0.3) by "
                             "a squared hinge, zero once there. E.g. '20+:36-,18-': female->male "
                             "edits also drop lipstick and heavy makeup (the failed ones kept "
                             "them). Weighted by --coupled_target_weight; default off.")
    parser.add_argument('--coupled_target_weight', type=float, default=0.0)
    parser.add_argument('--teacher_aug', action=argparse.BooleanOptionalAction, default=True,
                        help='Shared-parameter random crop/flip/noise on src+edited images '
                             'before the frozen attribute teacher, to break adversarial '
                             'teacher-fooling (independent-judge eval showed ~30pp gap '
                             'between teacher and CLIP accuracy without it).')
    parser.add_argument('--teacher_aug_noise', type=float, default=0.02,
                        help='Std of the shared gaussian noise in --teacher_aug.')
    parser.add_argument('--teacher_aug_strong', action=argparse.BooleanOptionalAction, default=False,
                        help='With --teacher_aug: add random down/up-sampling, blur and '
                             'brightness/contrast jitter before the teachers (see '
                             'teacher_augment). Crop/flip/noise alone leave the fine '
                             'patterns that move a teacher without a real edit.')
    parser.add_argument('--teacher_eot', type=int, default=1,
                        help='Expectation over transformation: score the edit by the mean '
                             'teacher probability over this many independent --teacher_aug '
                             'draws, so the edit has to hold up under all of them, not one. '
                             'Each draw is one more gradient-carrying pass through every '
                             'teacher. 1 = one draw, as before.')
    parser.add_argument('--teacher_eot_skip_attrs', type=int, nargs='*', default=[],
                        help='CelebA ids scored as without --teacher_eot / --teacher_aug_strong: one '
                             'plain crop/flip/noise draw, as the control run. EOT x3 + strong '
                             'augmentation from 50k raised Male (+3.4 R50, +8 r18 at matched ID) but '
                             'cost Young 1.3-2.2 pp R50, so e.g. --teacher_eot_skip_attrs 39. Decided '
                             'per batch: a batch is skipped only when ALL its samples edit a listed '
                             'attribute (always so with the default one-attribute-per-step cycle).')
    parser.add_argument('--local_region_loss_weight', type=float, default=0.5,
                        help='Weight for the face-parser locality loss on LOCAL attributes '
                             '(currently eyeglasses, see LOCAL_REGION_CLASSES): outside the '
                             'allowed region, the edited image must match the source '
                             'reconstruction pixel-wise. Directly attacks the ~55-60%% real '
                             'eyeglasses accuracy ceiling by forcing the edit budget into '
                             'the eye region instead of a diffuse whole-face "glasses-ness". '
                             'DEFAULT changed from 0.0 (off) to 0.5 (the previously-suggested '
                             'value) -- eyeglasses structure was found incomplete/imperfect '
                             'without it. Pass 0 to fully disable.')
    parser.add_argument('--face_parser_weights', default='./data/parsing_bisenet.pth',
                        help='BiSeNet weights for --local_region_loss_weight and '
                             '--dds_face_mask.')
    parser.add_argument('--dds_face_mask', action=argparse.BooleanOptionalAction, default=True,
                        help='Restrict the DDS diffusion-guidance gradient (models/'
                             'diffusion_guidance.py) to the region the edit is allowed to touch, '
                             'instead of the whole latent. Unmasked, DDS asks the frozen '
                             'diffusion model to denoise the ENTIRE image toward edit_prompt, so '
                             'background/hair/clothing all get nonzero gradient even though the '
                             'prompt has no real opinion about them -- wasted signal that '
                             'directly funds LeakCLIP and ID drift. Eyeglasses uses '
                             'LOCAL_REGION_CLASSES (brows/eyes/glasses only); Male/Young use '
                             'FaceParser.FACE_CLASSES, which already INCLUDES hair -- age\'s '
                             '"receding hairline" prompt cue is not cut by this. Loads a '
                             'FaceParser the same way --local_region_loss_weight does (shared '
                             'instance if both are set). 0 risk to identity/leakage, upside '
                             'only if DDS was actually spending gradient off-face. DEFAULT '
                             'changed from off to on -- pass --no-dds_face_mask to resume an '
                             'existing --resume_dir run unmasked (matching the DDS numerics it '
                             'was trained with) instead of introducing the mask mid-run.')
    parser.add_argument('--dds_contrast_prompt', action=argparse.BooleanOptionalAction, default=False,
                        help='DDS source branch uses the prompt for the source\'s own state '
                             '("a person without eyeglasses" for an add edit) instead of the '
                             'neutral "a realistic face photo of a person", as DDS itself does. '
                             'The neutral prompt leaves half of the with/without contrast out of '
                             'the residual difference.')
    parser.add_argument('--dds_grad_ratio', type=float, default=0.0,
                        help='>0: on each step DDS fires, replace --diffusion_guidance_weight and '
                             '--age_diffusion_weight by the weight that makes the DDS gradient on '
                             'the edited W+ latent this fraction of the teacher target loss\'s '
                             '(counter_attr_weight x changed_loss) gradient there. The fixed '
                             'weights give DDS whatever share its raw scale happens to have, '
                             'which moves with the timestep, CFG scale, resolution and face-mask '
                             'area; this pins it. Costs two extra backward passes on the steps '
                             'DDS fires. 0 (default) keeps the fixed weights. Logged as '
                             'dds_adaptive_w.')
    parser.add_argument('--dds_skip_attrs', type=int, nargs='*', default=[],
                        help='CelebA ids that get no DDS (age is not skippable here; set '
                             '--age_diffusion_weight 0 for that). scripts/dds_probe.py: DDS '
                             'alone never adds eyeglasses (3-9%% R50 after 150 steps) while ID '
                             'falls to 0.74, so e.g. --dds_skip_attrs 15.')
    parser.add_argument('--dds_project', default='',
                        help='Comma list of tgt,id,pres. With --dds_grad_ratio: per face, remove from the DDS gradient on the '
                             'edited W+ latent its component against these losses\' gradients there '
                             '(PCGrad): tgt = the teacher target loss, id = the ID loss, pres = the '
                             'other-attribute preservation loss. dds_tgt_cos sat at 0 to -0.15: past '
                             'the soft target the target loss pulls the edit back while DDS keeps '
                             'pushing, and the two cancel. Projected, DDS can only add what the others '
                             'do not oppose. Logged as dds_conflict_frac/<name> (share of faces whose '
                             'DDS gradient was cut).')
    parser.add_argument('--dds_n_samples', type=int, default=1,
                        help='Average the DDS residual difference over this many (timestep, noise) '
                             'draws per firing. One draw is mostly noise (diffusion_dds_grad_norm '
                             'stays flat through training); each extra draw costs two UNet forwards '
                             'and no backward.')
    parser.add_argument('--dds_ratio_ema', type=float, default=0.0,
                        help='With --dds_grad_ratio: scale DDS against a running mean (this decay, '
                             'e.g. 0.99, per attribute) of the target-loss gradient norm instead of '
                             'the current step\'s. Per step, DDS shrinks with the target-loss '
                             'gradient, i.e. it fades out exactly on the samples the teachers already '
                             'call done -- the fooled ones it is meant to correct. 0 = per step.')
    parser.add_argument('--local_region_add_blur', type=float, default=15,
                        help='Mask dilation (gaussian blur sigma) for ADDITION-direction '
                             'local edits. The source face has no glasses pixels for '
                             'BiSeNet to label, so the precise mask cannot contain a '
                             'future frame; a heavily dilated eye/brow region acts as a '
                             'geometric prior for the frame footprint while still '
                             'forbidding hair/mouth/background changes. Removal edits '
                             'keep the precise mask (sigma 5).')
    parser.add_argument('--local_region_true_dilate', action=argparse.BooleanOptionalAction,
                        default=False,
                        help='Grow the Eyeglasses region masks by a real max-pool dilation instead of '
                             'get_region_mask\'s gaussian blur. The blur is normalized, so on the '
                             'small eye/brow region --local_region_add_blur 15 LOWERS the mask inside '
                             '(peak about 0.5) rather than extending it: adding glasses was penalized '
                             'at the eyes about half as much as anywhere else, and more than removing '
                             'them. Off by default so earlier runs reproduce.')
    parser.add_argument('--local_region_add_dilate_frac', type=float, default=0.06,
                        help='Under --local_region_true_dilate: dilation radius for ADD edits as a '
                             'fraction of the image width (0.06 = 15 px at 256), room for a frame.')
    parser.add_argument('--local_region_rm_dilate_frac', type=float, default=0.015,
                        help='Under --local_region_true_dilate: dilation radius for REMOVE edits.')
    parser.add_argument('--target_src_from_recon', action=argparse.BooleanOptionalAction,
                        default=False,
                        help='Start the target-attribute loss from the teacher\'s reading of the '
                             'source RECONSTRUCTION instead of the real photo (with --losses_vs_recon). '
                             'The flow edits G(latent) and eval scores the source on the '
                             'reconstruction, but src_attr (soft-target start, and the target '
                             'direction unless --target_direction_from_cond) came from the real '
                             'photo, so it carried the inversion gap. Off by default so earlier runs '
                             'reproduce.')
    parser.add_argument('--local_region_head', action=argparse.BooleanOptionalAction,
                        default=False,
                        help='Extend --local_region_loss_weight to the attributes that have no '
                             'tight region of their own (every edited attribute not in '
                             'LOCAL_REGION_CLASSES: Male, Young, Smiling, Bangs here). Their '
                             'allowed region is the head: BiSeNet face+hair (FACE_CLASSES), the '
                             'UNION of the source and the edited image, dilated by '
                             '--local_region_head_dilate. Outside it -- background, clothing, '
                             'hat -- the edited image must match the source reconstruction, the '
                             'same formula and weight as the eyeglasses locality term. Previews '
                             'of the min/robust runs show Male and Young recoloring clothing and '
                             'background, which ID and the attribute-preservation loss cannot '
                             'see. The union keeps hair an edit grows into the background '
                             'allowed. Known loophole: making background look like hair; check '
                             'a preview grid. One extra BiSeNet forward (no backward) per step. '
                             'Default off: training is unchanged.')
    parser.add_argument('--local_region_head_dilate', type=int, default=16,
                        help='Dilation radius in pixels (at the generator output resolution the '
                             'loss sees) of the --local_region_head region, a true dilation via '
                             'max-pool, so the loss does not fight changes right at the jawline '
                             'and hairline.')
    parser.add_argument('--hair_gray_loss_weight', type=float, default=0.0,
                        help='Age(39) REMOVAL-direction only (src already Young -> aging edit): '
                             'push the HAIR region (BiSeNet class 17, see HAIR_REGION_CLASS) '
                             'toward lower saturation, i.e. graying, instead of relying only on '
                             'the DDS text prompt (diffusion_guidance.py already asks for '
                             '"gray or white hair"). dump_attr_failures.py failure-vs-success '
                             'audit on Young rm found Brown_Hair present in 38%% of judge-failed '
                             'samples vs 12%% of successes -- the single strongest correlate of a '
                             'failed aging edit, despite that DDS prompt cue already existing, so '
                             'the text prompt alone is not reliably winning against '
                             'higher-frequency wrinkle texture for gradient budget. This is NOT '
                             'the removed --color_shift_loss_weight mistake repeated: that one '
                             'measured mean RGB over the WHOLE FACE, which structurally cannot '
                             'see a spatially local change (it averages to ~0) -- hair graying IS '
                             'a global property of one region, so a mean-based measure is the '
                             'right instrument here. Target is RELATIVE to each sample\'s OWN '
                             'source hair saturation (see --hair_gray_relative_ratio), not one '
                             'hardcoded color -- works uniformly whether the source hair is '
                             'black, brown, blonde, red, or already partly gray, instead of '
                             'assuming a single numerical definition of "old hair". Hinge-style '
                             '(only penalizes ABOVE the target), so already-gray hair costs '
                             'nothing. Pass 0 (default) to fully disable -- builds a FaceParser '
                             'the same way --local_region_loss_weight does (shared instance if '
                             'any of the three is set).')
    parser.add_argument('--hair_gray_relative_ratio', type=float, default=0.5,
                        help='Under --hair_gray_loss_weight: the edited hair region\'s mean '
                             'saturation must drop to at most this fraction of the SAME sample\'s '
                             'source hair saturation (measured on src_recon). Scales the required '
                             'change to each source\'s own starting color instead of a fixed '
                             'absolute target -- vivid dyed hair and dark brown hair both need '
                             'real desaturation but by different absolute amounts, while hair '
                             'that already reads as gray needs almost none.')
    parser.add_argument('--hair_gray_abs_cap', type=float, default=0.25,
                        help='Absolute ceiling on the --hair_gray_relative_ratio target. Without '
                             'this, a source with only mild saturation to begin with could '
                             'satisfy the loss while remaining visibly colored, since the '
                             'relative ratio alone never asks for MORE than proportional change.')
    parser.add_argument('--age_add_hair_prompt_cue', action=argparse.BooleanOptionalAction,
                        default=False,
                        help='Add an explicit "naturally colored hair, no gray or white" cue to '
                             'the Young ADD-direction DDS prompt, mirroring the removal '
                             'direction\'s existing "gray or white hair" cue (see '
                             'diffusion_guidance.build_edit_prompts). Grounded in the same '
                             'failure-audit finding that Gray_Hair in the source predicts a '
                             'successful de-aging edit. Off by default so it never silently '
                             'changes an existing run\'s DDS gradient.')
    parser.add_argument('--hair_extent_loss_weight', type=float, default=0.0,
                        help='Gender(20), BOTH directions: push the HAIR region\'s AREA up for '
                             'removal edits (feminize -> more hair) and down for add edits '
                             '(masculinize -> less hair). Same module as '
                             '--hair_gray_loss_weight (common/region_stat_loss.py), different '
                             'statistic: coverage instead of colour. Motivated by a visual audit '
                             'of Male-rm at edit_scale 0.6, where the faces softened but the hair '
                             'stayed male-typical and short, leaving the edit ambiguous enough '
                             'that the two judges landed on opposite sides of it (CelebA 56% '
                             'fail, CLIP 11% fail, disagreeing on 49% of samples). Hair is the '
                             'cheapest place to buy that decisiveness: IDLoss.extract_features '
                             'crops to the central 188/256 of the frame, so the top ~14% and the '
                             'outer margins -- where most of the hair silhouette lives -- are '
                             'outside what the identity loss can even see. Requires a '
                             'DIFFERENTIABLE region occupancy, so it uses FaceParser.region_prob '
                             '(softmax), NOT get_region_mask (argmax, no_grad) -- a loss on an '
                             'argmax\'d mask would have zero gradient. That costs a backward pass '
                             'through BiSeNet on the steps it fires. Pass 0 (default) to disable.')
    parser.add_argument('--hair_extent_relative_change', type=float, default=0.35,
                        help='Under --hair_extent_loss_weight: the edited hair region must cover '
                             'at least (1 + this) x the source\'s own coverage on feminizing '
                             'edits, or at most (1 - this) x on masculinizing ones. Relative to '
                             'each sample\'s own starting hair, so someone already long-haired is '
                             'not asked for the same absolute change as someone shaved.')
    parser.add_argument('--hair_extent_max_frac', type=float, default=0.35,
                        help='Ceiling on the grow-hair target, as a fraction of the frame. Stops '
                             'the relative target from demanding unbounded hair on a source that '
                             'already has a lot.')
    parser.add_argument('--hair_extent_min_frac', type=float, default=0.02,
                        help='Floor on the shrink-hair target, as a fraction of the frame.')
    parser.add_argument('--gender_dds_fine_layer_start', type=int, default=-1,
                        help='Fine-layer cutoff for the GENDER(20) DDS pass specifically, exactly '
                             'mirroring --age_dds_fine_layer_start. <0 (default) falls back to the '
                             'shared --dds_fine_layer_start (7), which blocks the diffusion '
                             'teacher\'s gradient from W+ layers 7-17. Age had that block lifted '
                             'to 12 because those layers "carry wrinkles/skin texture/gray hair, '
                             'so the diffusion teacher could not teach real aging texture" (see '
                             '--age_dds_fine_layer_start). The same layers carry lip shape, brow '
                             'density, skin smoothness and eye detail -- the feminine facial '
                             'features a Male-rm edit needs -- and gender was never given the same '
                             'lift. Note this also decides whether --gender_rm_prompt_cue can do '
                             'anything: that cue describes fine facial detail, so with the '
                             'gradient blocked at 7 the prompt has no path to the layers that '
                             'would render it. Set 12 to match age. Costs one extra generator '
                             'forward per DDS step when it differs from the shared cutoff, since '
                             'gender then needs its own pass.')
    parser.add_argument('--gender_rm_prompt_cue', action=argparse.BooleanOptionalAction,
                        default=False,
                        help='Add explicit texture-removal cues (smooth skin, no facial hair, '
                             'thin eyebrows) to the Male REMOVAL-direction ("female person") DDS '
                             'prompt. EXPERIMENTAL, unlike the two flags above: Male-rm\'s '
                             'weakness showed no code-level asymmetry when checked -- the plain '
                             'prompt was already symmetric between add/rm before this flag '
                             'existed -- so this tests the hypothesis that an explicit '
                             'removal-direction cue helps the same way it did for age, not a '
                             'confirmed fix grounded in a found bug. Off by default.')
    parser.add_argument('--disc_realism_weight', type=float, default=0.0,
                        help='Frozen StyleGAN2-FFHQ discriminator (loaded from the same '
                             '--stygan2_weights checkpoint\'s "d" key, alongside "g_ema") as a '
                             'realism regularizer: non-saturating softplus(-D(edited_face)).mean(). '
                             'Nothing else in this loss set asks "does this look like a real photo" '
                             '-- counter_attr/id/reg/DDS all measure a specific proxy (a '
                             'classifier score, a feature-space distance, a W+ displacement, a '
                             'frozen diffusion model\'s noise residual), and each has independently '
                             'been shown to be satisfiable by an unrealistic shortcut: v14\'s aging '
                             'edits added thin, scratchy fake wrinkle lines; v17\'s (after the fix '
                             'that motivated that finding) show blotchy, mottled skin discoloration '
                             'instead -- same underlying gap in a different shape, confirmed by '
                             'visual audit (scripts/dump_attr_failures.py) across two otherwise '
                             'unrelated architecture/loss configurations. The discriminator was '
                             'adversarially trained specifically to catch exactly this class of '
                             'artifact against real FFHQ photos, which no other term here does. '
                             'Applies to every attribute by default; pass --disc_realism_attrs to '
                             'restrict it to specific ones (e.g. the Young/39 samples the visual '
                             'audit above actually found the artifact on) for a clean single-variable '
                             'test that does not also touch attributes with no evidence of this '
                             'problem. Input is upsampled to '
                             '1024x1024 (the resolution D was trained at) rather than loading D at '
                             'a smaller size via strict=False, to keep the loaded weights an exact '
                             'match with no partial-load risk; this adds one extra discriminator '
                             'forward+backward pass per step, non-trivial compute when enabled. '
                             'Pass 0 (default) to fully disable -- skips loading the discriminator '
                             'entirely. Start small (~0.01-0.05, similar order to '
                             '--clip_prompt_weight) and watch it does not suppress '
                             '--counter_attr_weight\'s gradient; this is a prior toward realism, '
                             'not toward any particular attribute value, so an overly large weight '
                             'will fight the edit itself, not just the artifact.')
    parser.add_argument('--attr_disc_weight', type=float, default=0.0,
                        help='Attribute-conditional discriminator (models/attr_discriminator.py), trained '
                             'alongside the flow: conditioned on (attribute, state), it separates e4e '
                             'reconstructions of training faces confidently in that state (their own '
                             'teacher reading past --attr_disc_conf) from edits into that state. The '
                             'editor gets weight * hinge loss -D(edit), only on samples the teachers '
                             'already score as edited: the teachers decide WHETHER the attribute '
                             'changed, this asks whether it looks like it does on real faces, which the '
                             'fine patterns that fool a teacher do not. Needs --losses_vs_recon. 0 = off '
                             '(not built). Start ~0.01-0.05.')
    parser.add_argument('--attr_disc_d_steps', type=int, default=1,
                        help='Discriminator updates per training step (on the same batch).')
    parser.add_argument('--attr_disc_embed_sn', action=argparse.BooleanOptionalAction, default=True,
                        help='Spectral norm on the condition embedding. Off lets the projection '
                             'term grow, so the discriminator can lean on the condition: with it, the '
                             'first run stayed at chance (real/fake accuracy ~0.55, hinge loss 1.8-1.9).')
    parser.add_argument('--lr_schedule', default='cosine', choices=['cosine', 'wsd'],
                        help='cosine: the run anneals from --lr to 1e-6 over its whole length. wsd: '
                             'flat at --lr, then that cosine over the last --lr_decay_frac only, so a '
                             'signal that appears late (the attribute discriminator) still meets a '
                             'flow that can follow it. Compare a wsd run only with a wsd control.')
    parser.add_argument('--lr_decay_frac', type=float, default=0.2,
                        help='--lr_schedule wsd: share of the run spent decaying.')
    parser.add_argument('--attr_disc_lr', type=float, default=2e-4,
                        help='Adam lr of the attribute discriminator (betas 0, 0.99).')
    parser.add_argument('--attr_disc_conf', type=float, default=0.9,
                        help='A reconstruction is a real sample of state 1 (0) only when the teachers '
                             'read it above this (below 1 - this).')
    parser.add_argument('--attr_disc_warmup', type=int, default=2000,
                        help='Iterations of this run in which the discriminator trains but the editor '
                             'gets no loss from it, so it is not judged by an untrained discriminator.')
    parser.add_argument('--disc_realism_attrs', nargs='*', type=int, default=None,
                        help='Absolute CelebA attribute ids to apply --disc_realism_weight to '
                             '(e.g. "39" for Young only). Default (unset) applies to every '
                             'attribute\'s steps. Has no effect when --disc_realism_weight is 0 '
                             '(the discriminator is not even loaded in that case).')
    parser.add_argument('--train_resize', default='nearest', choices=['nearest', 'area'],
                        help='How G\'s 1024 output (edit and source reconstruction) is brought down '
                             'to --img_size before every image-space loss. nearest (default, every '
                             'earlier run) keeps 1 pixel in 4, so teacher / ID / CLIP / DDS / '
                             'locality gradients reach only those pixels, and the generated images '
                             'are aliased where the real photos (bilinear Resize, a 2x2 average at '
                             'half size) are not. area: average each block.')
    parser.add_argument('--losses_vs_recon', action=argparse.BooleanOptionalAction, default=True,
                        help='Compare the edited image against the source RECONSTRUCTION '
                             'G(latent) instead of the real photo in id_loss, the directional '
                             'CLIP loss, the DDS diffusion guidance and the other-attribute '
                             'preservation loss (preserve_attr). The real photo differs '
                             'from any generated image by (inversion gap) + (edit); referencing '
                             'it charges the fixed e4e/StyleGAN reconstruction error to the edit, '
                             'which the flow cannot remove without spending W+ budget on '
                             'reconstruction instead of the attribute. Concretely: id_loss then '
                             'optimizes a different quantity than evaluate_sdflow.py reports '
                             '(it measures edited-vs-reconstruction), the directional CLIP delta '
                             'carries a constant inversion offset that pulls it off the pos/neg '
                             'text axis, and the DDS source-branch subtraction no longer cancels '
                             'cleanly. The locality and color-shift losses already compare '
                             'against G(latent) for exactly this reason -- this makes the other '
                             'three consistent with them. Costs one extra frozen G forward per '
                             'step (no_grad) when no face-parser loss already needed it. Pass '
                             '--no-losses_vs_recon to restore the old real-photo references.')

    # ── Cross-attribute loss balancing ──────────────────────────────────────
    parser.add_argument('--transport_kinetic_weight', type=float, default=0.0,
                        help='Transport regularizer of the conditional CNF (RNODE, Finlay et al. 2020): '
                             'weight of the kinetic energy  int ||v(w,t,c)||^2 dt  integrated along the '
                             'encoding (w -> z under the source condition) and decoding (z -> w\' under the '
                             'target condition) solves, per W+ dimension. Straighter transport is the '
                             'hypothesis for a smaller edit at the same attribute change (identity) and '
                             'fewer solver steps (speed). 0 (default): off, training unchanged. Adds no '
                             'parameter, so a run can resume from a checkpoint trained without it.')
    parser.add_argument('--transport_jacobian_weight', type=float, default=0.0,
                        help='Same, for the Jacobian Frobenius norm  int ||dv/dw||_F^2 dt  (Hutchinson '
                             'estimate with the divergence\'s own probe). 0 (default): off.')
    parser.add_argument('--transport_target', default='full', choices=['full', 'attr'],
                        help="Which velocity the two transport terms measure. full (default): the whole "
                             "field v, RNODE as published. attr: only the ATTRIBUTE part of a decomposed "
                             "field (--velocity_field dof: v_attr; lag / lag_dof: gate * v_attr). The base "
                             "velocity is computed with the attributes zeroed, so it is the same under the "
                             "source and the target condition and an edit comes from the attribute part "
                             "alone (it returns the source unchanged when that part is 0); penalising only "
                             "that part asks for the least-action attribute transport -- a small, straight "
                             "edit -- while the base part, which models the density of W+ codes (the NLL), "
                             "stays free. The log-density's divergence is always the whole field's. The "
                             "logged transport_kinetic / transport_jacobian are then of the attribute part."),
    parser.add_argument('--lag_reg_weight', type=float, default=1.0,
                        help='Overall scale on the LAG-DOF velocity field\'s three internal '
                             'regularizers (orth, gate_smooth, gate_sparse -- only active when '
                             '--velocity_field is lag/lag_dof), combined at fixed 0.005:0.003:0.01 '
                             'relative weights (their old individual defaults, kept as constants '
                             'here since no run in this project has ever set them to anything else '
                             '-- 1.0 here reproduces that default exactly; scale all three together '
                             'by raising or lowering this one number). gate_sparse (L_sparse = '
                             'mean|g_a|) is in the method doc but was never wired into the loss '
                             'until it was added here: gate_smooth alone only pulls adjacent layers '
                             'toward each other, with no gradient ever pushing a layer toward 0, so '
                             'the gate had no incentive to close a layer at all -- '
                             'scripts/inspect_gate.py confirmed this on a trained checkpoint, every '
                             'layer stuck at 0.79-0.99 regardless of attribute or ODE time '
                             '(degenerated to an always-open, attribute-agnostic constant).')
    parser.add_argument('--reg_global_weight_init', type=float, default=2.0,
                        help='Initial global-layer reg_loss weight, per attribute; then learned '
                             '(see LearnableRegLossWeights). Has no effect after the first step.')
    parser.add_argument('--reg_coarse_weight_init', type=float, default=1.0,
                        help='Initial coarse-layer reg_loss weight, per attribute; then learned.')
    parser.add_argument('--reg_fine_weight', type=float, default=0.5,
                        help='Initial fine-layer reg_loss weight, per attribute; then learned.')
    parser.add_argument('--reg_weight_min', type=float, default=0.1,
                        help='Hard floor for every learned reg-loss weight. All main losses '
                             'push these weights down and nothing pushes them up, so without '
                             'a floor they collapse to ~0 at full meta lr (v7: fine/attr_39 '
                             'hit 5e-6, freeing fine layers -> texture/color artifacts).')
    parser.add_argument('--reg_fine_weight_min_override', type=str, default=None,
                        help='Optional per-attribute override of the FINE-layer reg-loss floor '
                             'only, as "attr_idx:min_value[,attr_idx:min_value...]" GLOBAL '
                             'attribute indices (e.g. "39:0.02"). --reg_weight_min stays the '
                             'floor for global/coarse and for every attribute not listed here. '
                             'Off by default -- identical behavior to before this flag existed. '
                             'scripts/inspect_reg_fine_weight.py found every attribute\'s learned '
                             'fine weight sitting exactly at --reg_weight_min (never above it, '
                             'because nothing in the loss ever pushes it up); '
                             'scripts/probe_noise_texture.py and '
                             'scripts/probe_identity_orthogonal.py both found aging(39) edits '
                             'systematically SMOOTH skin instead of adding wrinkle texture. '
                             'reg_loss_fine penalizes ANY movement in W+ layers 4-17 uniformly, '
                             'unable to tell "movement that synthesizes a wrinkle" from '
                             '"movement that is just drift" -- and directly opposes what '
                             '--age_dds_fine_layer_start unlocks DDS gradient into those same '
                             'layers to do. Lowering just this floor, just for age, gives the '
                             'fine layers more room to earn real texture from the DDS/prompt-cue '
                             'signal without loosening the global/coarse regularization that '
                             'guards structure and identity, and without touching any other '
                             'attribute\'s floor.')
    parser.add_argument('--allow_legacy_bank', action='store_true',
                        help='Only for reproducing old runs with no bank split metadata.')
    parser.add_argument('--direction_bank_path', default=None, type=str,
                        help='Path to precomputed Attribute Direction Bank (.pth).')
    # Independent-judge eval evidence: with the old 0.05 init the residual (the
    # flow's per-sample contribution) stayed ~5% of the final delta for the whole
    # run, so Eyeglasses/Young hit a dataset-mean-direction ceiling (~60% real
    # accuracy). Start higher so the flow's personalization is actually in play.
    parser.add_argument('--direction_residual_scale', type=float, default=0.15)
    parser.add_argument('--glasses_residual_scale', type=float, default=0.35,
                        help='Separate INITIAL residual_scale for eyeglasses (attr 15) at TRAINING '
                             'time, same mechanism as --age_residual_scale. scripts/'
                             'validate_direction_bank.py measures the eyeglasses direction ALONE '
                             '(no residual, no local_region_loss) reaching only '
                             '~12%% AccCLIP even at 1.5x its natural magnitude -- markedly weaker '
                             'than gender or age\'s response curve at the same alphas. This is '
                             'architectural, not a calibration bug: eyeglasses is a discrete, '
                             'multi-modal, spatially-precise structure (thin/thick frames, '
                             'rimless, sunglasses, all at slightly different positions), and a '
                             'single per-stratum mean-difference direction averages those styles '
                             'together, which for a high-frequency local structure washes out '
                             'detail rather than reinforcing it (unlike age/gender, which are '
                             'smoother, closer to single-axis semantic shifts that a linear '
                             'direction represents well). DEFAULT 0.35 (more than double the '
                             'shared 0.15) hands the trainable flow residual more of the budget '
                             'for glasses specifically, instead of leaning on a frozen direction '
                             'that is confirmed too weak to carry the edit alone -- the flow, '
                             'local_region_loss and '
                             '--clip_prompt_glasses_weight do the real work; the direction only '
                             'needs to point roughly the right way. Still just an INIT value, '
                             'learned further via gradient descent from there. <0 falls back to '
                             '--direction_residual_scale (old behavior).')
    parser.add_argument('--age_residual_scale', type=float, default=-1.0,
                        help='Separate INITIAL residual_scale for age (attr 39) at TRAINING time. '
                             '<0 (default) falls back to the shared --direction_residual_scale, i.e. '
                             'age starts with the same residual budget as every other attribute even '
                             "though the age direction is the one confirmed (via visual audit) to carry "
                             'a baked-in color-cast shortcut. AttributeDirectionBank already supports '
                             'per-attribute residual_scale init (per_attr_residual_scale) -- evaluation/'
                             'evaluate_sdflow.py already uses it for --glasses_residual_scale, but '
                             'training never wired it up for any attribute until now. Raising this '
                             '(e.g. 0.15-0.30) gives the flow residual a bigger starting share of the '
                             "final age edit, so whatever real aging texture --age_diffusion_weight/"
                             '--age_dds_fine_layer_start teach the flow actually has weight in the '
                             'output, instead of the frozen (~95% of the edit) direction dominating '
                             'regardless of what the residual learns. residual_scale is still learned '
                             'via gradient descent from this starting point, not fixed.')
    parser.add_argument('--male_residual_scale', type=float, default=-1.0,
                        help='Separate INITIAL residual_scale for gender (attr 20) at TRAINING '
                             'time, same mechanism as --age_residual_scale/--glasses_residual_scale. '
                             '<0 (default) falls back to the shared --direction_residual_scale. '
                             'Independent-judge eval on a trained checkpoint found gender the most '
                             'expensive of the three attributes per unit of accuracy: highest LPIPS '
                             '(~2x eyeglasses/age at every tested scale), fastest-declining ID_ind '
                             'across the scale sweep, and the highest LeakCLIP -- while its AccCLIP '
                             'was already strong. Unlike eyeglasses/age, gender was never given its '
                             'own reduced budget, so it shares the same residual_scale as every other '
                             'attribute despite already having a well-calibrated (LDA + cross-attr-'
                             'decorrelated) frozen direction to lean on instead. LOWERING this (e.g. '
                             '0.05-0.10, below the shared default 0.15) hands gender LESS of the edit '
                             'budget from the freely-learned, less-constrained flow residual and MORE '
                             'from the frozen direction, trading a bit of headroom on AccCLIP (already '
                             'comfortably ahead of eyeglasses/age) for less collateral pixel change and '
                             'identity drift. residual_scale is still learned via gradient descent from '
                             'this starting point, not fixed.')
    parser.add_argument('--direction_freeze', '--direction-freeze',
                        action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--dir_gate_reg_weight', type=float, default=0.0,
                        help='Weight on the K-mixture gate\'s combined load-balancing loss: '
                             'gate_load_balance_loss() (marginal/batch-average entropy across K, '
                             'active whenever the bank has num_k>1) PLUS gate_sharpness_loss() '
                             '(per-sample conditional entropy). Merges what were --dir_gate_'
                             'diversity_weight and --dir_gate_sharpness_weight into one knob -- '
                             'every run in this project has always set them equal (both 0.1), so '
                             'nothing is lost by summing them with a single weight; if a future '
                             'run needs them decoupled again, reintroduce a second flag then. '
                             'WHY BOTH TERMS TOGETHER MATTER: nothing else supervises gate routing '
                             '(it otherwise only gets indirect gradient through guided_delta). The '
                             'marginal term alone let a real checkpoint collapse onto ~2 of 12 slots '
                             'for 81%% of samples (Eyeglasses, K=12) while still reporting spread '
                             'usage on average, and a separate run pinned dir_gate_entropy_ema at '
                             'exactly log(K) with ~1e-7 variance for 40k steps -- every sample '
                             'outputting an identical near-uniform alpha satisfies "spread on '
                             'average" just as well as real per-sample routing does. The two terms '
                             'are the standard marginal-entropy / conditional-entropy '
                             'mixture-of-experts pairing: marginal keeps usage spread across all K '
                             'slots, conditional pushes each sample toward a sharp, confident choice '
                             'among them; using either alone risks the collapse mode the other one '
                             'exists to prevent. 0 (default) disables both; try 0.1 to start. No '
                             'effect when num_k<=1 (K=1, no substyle_k).')
    parser.add_argument('--gate_usage_ema_decay', type=float, default=0.98,
                        help='EMA decay for AttributeDirectionBank.gate_usage_ema (per-attribute, '
                             'per-K-slot usage, used by --dir_gate_reg_weight and the '
                             'dir_gate_entropy_per_attr wandb logs). Higher = smoother/slower to '
                             'react; matches the convention of --balance_ema_decay.')
    parser.add_argument('--direction_k', type=int, default=1,
                        help='Number of mixture directions per attribute in the Direction Bank.')
    parser.add_argument('--direction_guided_delta_max_norm', type=float, default=0.0,
                        help='Optional global max norm inside Direction Bank after all controls. '
                             'Use 10-12 for safe stage fine-tuning; 0 disables.')
    parser.add_argument('--final_delta_max_norm', type=float, default=0.0,
                        help='Optional final max norm after direction-bank mixing. 0 disables.')
    parser.add_argument('--use_attr_lora', action='store_true',
                        help='Give each attribute its own small low-rank (LoRA-style) additive '
                             'correction on top of magnitude_net\'s shared hidden representation, '
                             'instead of every attribute sharing the exact same MLP path with only '
                             'a scalar residual_scale/direction_scale to differ by. '
                             'Zero-initialized (B matrix), so this is a strict no-op at step 0 -- '
                             'safe to enable on a bank that already has a trained magnitude_net.')
    parser.add_argument('--attr_lora_rank', type=int, default=4,
                        help='Rank of the per-attribute LoRA adapter (--use_attr_lora). Higher = '
                             'more per-attribute expressiveness, more parameters to learn.')
    parser.add_argument('--signed_magnitude_input', action='store_true',
                        help="Feed magnitude_net the SIGNED attr_delta instead of its absolute "
                             "value, so an attribute can travel a different distance when added "
                             "than when removed. Under .abs() the two are forced equal, but a "
                             "scale sweep shows the weak side of each attribute keeps improving "
                             "with more displacement while the strong side has saturated -- and "
                             "which side is weak differs per attribute (Male on rm, Young on add). "
                             "Raising edit_scale globally therefore overpays, buying nothing on "
                             "the saturated directions while costing identity everywhere. This "
                             "moves the compensation inside the model so edit_scale stays at 1.0. "
                             "Parameter shapes are unchanged, so an existing checkpoint can be "
                             "fine-tuned with --resume_dir rather than retrained from scratch.")
    parser.add_argument('--bank_mode', default='replace',
                        choices=['replace', 'anneal', 'prior', 'flow_magnitude'],
                        help="Who produces the edit when --direction_bank_path is set. "
                             "replace: bank direction x MLP magnitude + small flow residual "
                             "(original behavior; the flow is mostly bypassed). "
                             "anneal: mix*replace + (1-mix)*flow_delta, mix scheduled by "
                             "--bank_mix_start/--bank_mix_end over --bank_anneal_steps. "
                             "prior: the output is the pure flow_delta; the bank only acts as "
                             "a cosine-hinge training target (--bank_prior_weight). "
                             "flow_magnitude: bank axes, but the flow's own projection onto the "
                             "edited attribute's axes sets the per-sample/per-layer magnitude. "
                             "Restored from config.json by evaluate_sdflow.py.")
    parser.add_argument('--bank_mix_start', type=float, default=1.0,
                        help='anneal mode: bank weight at --bank_anneal_start_step.')
    parser.add_argument('--bank_mix_end', type=float, default=0.0,
                        help='anneal mode: bank weight once the anneal has finished.')
    parser.add_argument('--bank_anneal_start_step', type=int, default=0,
                        help='anneal mode: global step (resume-aware) where the decay starts.')
    parser.add_argument('--bank_anneal_steps', type=int, default=20000,
                        help='anneal mode: number of steps for the linear mix decay.')
    parser.add_argument('--bank_reliability', action='store_true',
                        help='Weight the cosine hinge by the frozen teachers and FaceNet on a bank-only render.')
    parser.add_argument('--bank_prior_factors', default=None,
                        help='Fixed factors by global attribute for controls, e.g. 15:0.75,39:0.4 (default 1).')
    parser.add_argument('--bank_prior_weight', type=float, default=0.1,
                        help='Weight of the cosine-hinge pull of flow_delta toward the bank '
                             'prediction. prior mode: applied at full weight. anneal mode: '
                             'scaled by (1-mix) so the soft prior fades in as the hard bank '
                             'mixing fades out. Ignored in replace/flow_magnitude.')
    parser.add_argument('--bank_prior_margin', type=float, default=0.5,
                        help='Cosine the flow must reach before the prior stops pulling; '
                             'below 1 so each sample can keep its own non-linear direction.')
    parser.add_argument('--magnitude_latent_cond', action='store_true',
                        help="Condition the edit magnitude on the SOURCE FACE. Without this, "
                             "magnitude_net's only input is attr_delta, so every face gets the "
                             "identical step size for a given (attribute, direction) -- the whole "
                             "dir_delta path is face-independent by construction, and the one "
                             "per-face term that remains (the K-slot gate) measurably collapses to "
                             "a constant. A residual-ablation scale sweep is what makes this "
                             "load-bearing: with the flow residual forced to 0, one GLOBAL scale "
                             "from 0.90 to 1.20 recovers five of six add/rm directions back to (Male "
                             "add: past) the full model's accuracy, so magnitude is the binding "
                             "constraint. But a global scale overshoots easy faces -- spending "
                             "identity on accuracy already won -- while still undershooting hard "
                             "ones, which trades along the Acc/ID frontier instead of moving it. "
                             "Zero-initialized projection, so this is a strict no-op at step 0 and "
                             "magnitude_net keeps its shape: safe to enable on an existing "
                             "checkpoint via --resume_dir. Watch dir_bank_dir_delta_norm_cv to "
                             "confirm it actually trains away from face-independence.")
    parser.add_argument('--target_direction_from_cond', action='store_true', default=False,
                        help="Pick the target-attribute loss's direction (add vs rm, i.e. which "
                             "SOFT_TARGET_TABLE end it pulls toward) from the conditioner's source "
                             "score -- the same score that set the FLOW's direction -- instead of "
                             "the teacher's score on the real photo. When the two disagree (near "
                             "0.5, logged as dir_disagree_frac) the default asks the output to move "
                             "opposite to the edit the flow was told to make. Identical whenever "
                             "they agree. Default off (old behaviour).")
    parser.add_argument('--verify_clear', type=float, default=0.65,
                        help="--train_edit_direction verified: a view's reading counts as clear above "
                             "this or below 1 - this (default 0.65 / 0.35, the evaluation's clear-face "
                             "thresholds).")
    parser.add_argument('--verify_views', nargs='+', default=['photo', 'flip', 'recon'],
                        choices=['photo', 'flip', 'recon'],
                        help="--train_edit_direction verified: what every teacher reads (all must "
                             "agree to overrule the conditioner): the photo, its mirror image, the e4e "
                             "reconstruction G(latent) -- the face the flow actually edits. The "
                             "precomputed r34 reading is always one more view. "
                             "common/verified_direction.py.")
    parser.add_argument('--verify_beat', type=float, default=0.0,
                        help="--train_edit_direction verified: when the conditioner is clearly on the "
                             "other side, the least confident view must be at least this much MORE "
                             "confident (|p - 0.5|) than the conditioner to overrule it; otherwise the "
                             "edit abstains.")
    parser.add_argument('--train_edit_direction', default='cond', choices=['cond', 'teacher', 'verified'],
                        help="Which way each training edit goes (add vs rm). 'cond' (old "
                             "behaviour): the conditioner's own reading of the source, so the flow "
                             "never sees a source condition on the target side of 0.5. 'teacher': "
                             "the frozen r34 teacher's precomputed reading (--preds_file), the "
                             "direction the target loss already uses, so the flow is also asked to "
                             "edit faces the conditioner misreads -- as at eval, where the "
                             "direction is given (evaluate_sdflow.py --edit_direction indep). "
                             "'verified': the conditioner decides, as in 'cond', EXCEPT where it is "
                             "shown to be wrong (common/verified_direction.py): every training teacher "
                             "reads every view (--verify_views) clearly on one side, the precomputed r34 "
                             "reading agrees, the conditioner is on the other side of 0.5 (or within "
                             "--train_consistent_reading of it), and the views are at least as sure as "
                             "the conditioner (--verify_beat). Those edits take that direction and the "
                             "reading rule (needs --train_consistent_reading). Edits the evidence "
                             "contradicts without proving the conditioner wrong ABSTAIN: no target / "
                             "CLIP / DDS supervision. Every other edit is untouched. The target / CLIP / "
                             "DDS losses follow the edit's direction everywhere (as "
                             "--target_direction_from_cond). Logged: train_cr_frac (corrected), "
                             "train_abstain_frac, train_verified_frac. Check the rule on the data first: "
                             "scripts/audit_verified_direction.py.")
    parser.add_argument('--train_consistent_reading', type=float, default=None, metavar='MARGIN',
                        help="The direction-consistent reading rule of the evaluation "
                             "(editing_curves.py --consistent_reading) applied in TRAINING: when the "
                             "conditioner reads the edited attribute on the wrong side of 0.5 for the "
                             "edit's direction (or within MARGIN of it), the flow encodes and targets "
                             "with the reading moved to 0.5 - MARGIN (add) / 0.5 + MARGIN (remove). "
                             "With --train_edit_direction cond the direction comes from that same "
                             "reading, so it only touches readings within MARGIN of 0.5; pair it with "
                             "--train_edit_direction teacher, where the direction is the r34 teacher's "
                             "and the conditioner disagrees on some faces -- the situation of every "
                             "evaluation, where the direction is the user's request. Training then sees "
                             "exactly the inputs the rule gives at inference, and the target, CLIP and "
                             "DDS losses follow the same direction (no contradictory gradient on those "
                             "faces). Logged: train_cr_frac, the share of edits it changed. Default off.")
    parser.add_argument('--conditioner_input', default='photo', choices=['photo', 'recon'],
                        help="What the conditioner reads the ATTRIBUTE condition off. photo (old behaviour): "
                             "the real photo. recon: the e4e reconstruction G(latent) -- the face whose W+ "
                             "code the flow models and edits, and the one the judges read. An inversion can "
                             "change an attribute (the audit found 4-8%% of faces on the other side of 0.5 "
                             "between photo and reconstruction for Male / Young / Smiling / Bangs); with "
                             "photo the condition then describes a face the flow is not editing. With recon "
                             "the distillation target (kd) is the r34 teacher's reading of the same "
                             "reconstruction, not the precomputed reading of the photo. Pair with "
                             "--target_src_from_recon so the target loss also starts from the "
                             "reconstruction. The identity condition still comes from the photo. The "
                             "evaluation and the editor follow config.json.")
    parser.add_argument('--velocity_layer_embed', action=argparse.BooleanOptionalAction, default=False,
                        help='Layer-aware velocity: a learned bias per W+ row (18) on every hidden layer '
                             'of the velocity net(s). Without it the net applies the same function to '
                             'every row, telling coarse (pose, shape) from fine (colour) rows only by '
                             'their values. Zero-initialised, so a run resumed from a checkpoint without '
                             'it starts from exactly that model (stage-2 ablation arm layeremb). The '
                             'evaluation and the editor detect it from the checkpoint.')
    parser.add_argument('--celeba_attr_judge_weights', default=None,
                        help='Optional independent CelebA attribute classifier (the same weights '
                             'evaluate_sdflow.py scores AccCeleb with). Used for LOGGING ONLY -- it '
                             'never enters the loss, so AccCeleb stays an independent measure. The '
                             'training teacher saturates well before that judge does (AccT* reads '
                             '100% on Eyeglasses where AccCeleb reads 88%), so without this the '
                             'real metric is invisible until a run finishes. Logged as '
                             'judge_celeb_acc/attr_N and judge_celeb_acc_mean.')
    parser.add_argument('--save_best', action=argparse.BooleanOptionalAction, default=True,
                        help='Also keep the best-scoring checkpoint under <run>/best/, judged by a '
                             'smoothed judge_celeb_acc_mean. Requires --celeba_attr_judge_weights, '
                             'since that monitor is the only signal here that tracks the reported '
                             'metric rather than the training teacher (which saturates well before '
                             'it -- AccT* reads 100% on Eyeglasses where AccCeleb reads 88%). The '
                             'best directory mirrors the run layout, so evaluating it is just '
                             '--checkpoint_dir <run>/best.')
    parser.add_argument('--best_metric_ema', type=float, default=0.98,
                        help='Smoothing for the best-checkpoint metric. The raw monitor scores one '
                             'batch of --batch samples, of which typically only one or two are '
                             'editing any given attribute, so it lands on 0/0.5/1 and is far too '
                             'noisy to select on directly.')
    parser.add_argument('--best_min_step', type=int, default=10000,
                        help='Ignore best-checkpoint candidates before this step, while the metric '
                             'is still climbing out of its initial transient.')
    parser.add_argument('--celeba_judge_interval', type=int, default=50,
                        help='Steps between --celeba_attr_judge_weights monitor evaluations.')
    parser.add_argument('--freeze_direction_bank_nets', action='store_true',
                        help='Freeze all Direction Bank trainable nets during fine-tuning. '
                             'Useful when continuing from a good checkpoint and only training the flow/conditioner.')

    # ── Safe resume / stage fine-tuning ─────────────────────────────────────
    parser.add_argument('--resume_dir', default=None, type=str,
                        help='Run directory or save_models directory to resume from.')
    parser.add_argument('--resume_step', default=None, type=int,
                        help='Checkpoint step to resume from, e.g. 55000.')
    parser.add_argument('--resume_optimizer', action=argparse.BooleanOptionalAction, default=False,
                        help='Load optimizer state. Usually false for controlled stage fine-tuning.')
    parser.add_argument('--resume_direction_bank', action=argparse.BooleanOptionalAction, default=False,
                        help='Load direction_bank checkpoint state. Keep false when changing bank path/safety settings.')
    parser.add_argument('--refresh_bank_directions', nargs='+', type=int, default=None,
                        help="CelebA attribute ids (e.g. 39). With --resume_direction_bank: keep "
                             "the resumed gate / magnitude / residual nets, but take THESE "
                             "attributes' frozen direction_units from the CURRENT "
                             "--direction_bank_path instead of the checkpoint (the checkpoint "
                             "stores them as a buffer, so a plain resume silently keeps the OLD "
                             "bank's directions). Other attributes keep the checkpoint's, so "
                             "rebuilding the bank for age does not also swap glasses/male. For a "
                             "rebuilt bank of the same K, e.g. --age_k 4 instead of the tiled "
                             "--age_k 1. Default off.")
    parser.add_argument('--residual_scale_cap', type=str, default=None,
                        help="Per-attribute upper bound on the direction bank's learned "
                             "residual_scale, e.g. '39:0.05'. The residual is the part of the "
                             "flow's edit OUTSIDE every data direction. For v30, removing it at "
                             "eval (residual_scale forced to 0) made Young stop changing entirely, "
                             "so the trained aging lived almost wholly in that free-form component "
                             "(the 'fake' texture / lipstick look), not in the real-data age "
                             "directions that look right when applied raw. Capping it forces the "
                             "age edit onto the directions. Pair with --reset_bank_magnitude 39 "
                             "when resuming. Restored at eval from config.json. Default off.")
    parser.add_argument('--reset_bank_magnitude', nargs='+', type=int, default=None,
                        help="CelebA ids whose direction-bank magnitude is reset to the bank's "
                             "per-layer prior after --resume_direction_bank loads (softplus logits "
                             "that training drove very negative have almost no gradient left, so "
                             "a capped residual alone may leave the edit dead). Default off.")
    parser.add_argument('--bank_dir_layers', type=str, default=None,
                        help="Restrict an attribute's DIRECTION edit to a W+ layer range, e.g. "
                             "'39:0-10' (inclusive; 0-2 = 4-8px, 3-6 = 16-32px structure, 7-10 = "
                             "64-128px, 11-17 = 256-1024px). Pick it by comparing eval runs at "
                             "matched ID. Restored at eval. Default off.")
    parser.add_argument('--id_hinge_threshold_override', type=str, default=None,
                        help="Per-attribute --id_hinge_threshold, e.g. '39:0.72'. Real aging lowers "
                             "ArcFace similarity (the raw age direction reaches CLIP 85.8%% at "
                             "ID_ind 0.63), so the shared 0.8 floor pushes the model to age by "
                             "texture only. Choose it by comparing eval runs at matched ID. "
                             "Default off (every attribute uses --id_hinge_threshold).")
    parser.add_argument('--gate_uniform_attrs', nargs='+', type=int, default=None,
                        help="CelebA ids whose direction-bank gate is forced uniform: the edit uses "
                             "the AVERAGE of the attribute's slots (of its own stratum, with "
                             "--age_gate_by_strata) instead of the one sub-style slot the sharpness "
                             "loss makes gate_net pick. Test at eval first (evaluate_sdflow.py "
                             "--gate_uniform_attrs). Restored at eval. Default off.")
    parser.add_argument('--age_gate_by_strata', action='store_true', default=False,
                        help="Route each Young(39) edit to the bank slots of the SOURCE's own "
                             "gender x glasses stratum (read from the conditioner's Male / "
                             "Eyeglasses scores); the gate still picks among that stratum's "
                             "sub-style slots. Without it nothing ties the gate's choice to "
                             "the stratum a slot was fit on -- its sharpness / load-balance "
                             "losses are met by any split of faces -- so a male face can age "
                             "with a female direction. Needs a bank built with --age_k 4 (a "
                             "--age_k 1 bank tiles one gender-averaged direction into every "
                             "slot and is refused) and 15, 20, 39 in --attribute_index. Default off.")

    # ── Frozen pretrained diffusion guidance ───────────────────────────────
    parser.add_argument('--use_diffusion_guidance', action=argparse.BooleanOptionalAction, default=True,
                        help='Use a frozen Stable Diffusion model as auxiliary DDS semantic '
                             'guidance. DEFAULT changed from off to on -- this is what lets '
                             '--age_dds_fine_layer_start/--age_diffusion_weight/'
                             '--age_diffusion_interval (below) do anything; without it those are '
                             'silently no-ops. COST: downloads/loads --diffusion_model_id (a few '
                             'GB from HuggingFace on first run) and adds a forward/backward pass '
                             'through it every --diffusion_guidance_interval steps -- meaningfully '
                             'more VRAM and time per step. Pass --no-use_diffusion_guidance to '
                             'restore the old default if you don\'t have network access to '
                             'HuggingFace or want the old resource footprint.')
    parser.add_argument('--diffusion_model_id', default='SG161222/Realistic_Vision_V5.1_noVAE', type=str,
                        help='HuggingFace model id or local path for the frozen diffusion model.')
    parser.add_argument('--diffusion_vae_model_id', default='stabilityai/sd-vae-ft-mse', type=str,
                        help='VAE model id for noVAE diffusion checkpoints. Use empty string to disable override.')
    parser.add_argument('--diffusion_guidance_weight', type=float, default=0.01,
                        help='Weight for frozen diffusion DDS loss. Start small: 0.001-0.02.')
    parser.add_argument('--diffusion_guidance_interval', type=int, default=8,
                        help='Run diffusion guidance every N steps to reduce memory/time cost.')
    parser.add_argument('--diffusion_image_size', type=int, default=256,
                        help='Resize generated/source images before VAE encoding.')
    parser.add_argument('--diffusion_timestep_min', type=int, default=50)
    parser.add_argument('--diffusion_timestep_max', type=int, default=700)
    parser.add_argument('--diffusion_guidance_scale', type=float, default=1.0,
                        help='Classifier-free guidance scale inside diffusion noise prediction.')
    parser.add_argument('--diffusion_fp16', action=argparse.BooleanOptionalAction, default=True,
                        help='Load frozen diffusion in fp16 when CUDA is available.')

    parser.add_argument('--grad_accum_steps', type=int, default=1,
                        help='Gradient accumulation steps. Effective batch = batch * grad_accum_steps.')
    parser.add_argument('--residual_max_norm', type=float, default=10.0,
                        help='Hard clip per-sample residual norm in Direction Bank forward(). '
                             'Prevents residual explosion from large DDS gradients. DEFAULT '
                             'changed from None (off) to 10.0 (the previously-suggested value). '
                             'There is no CLI value that means "off" any more (the consuming code '
                             'in AttributeDirectionBank checks `is not None`, and a negative norm '
                             'would flip the residual\'s sign rather than disable clipping) -- pass '
                             'a very large value (e.g. 1e6) to make the clip effectively a no-op, '
                             'or edit this default back to None to fully restore the old behavior.')
    parser.add_argument('--dds_fine_layer_start', type=int, default=7,
                        help='W+ layer index from which DDS gradients are blocked (fine layers). '
                             'Set 0 to disable masking.')
    parser.add_argument('--age_diffusion_timestep_min', type=int, default=400,
                        help='Min timestep for age-specific DDS pass (coarse structure).')
    parser.add_argument('--age_diffusion_timestep_max', type=int, default=900,
                        help='Max timestep for age-specific DDS pass.')
    parser.add_argument('--age_diffusion_interval', type=int, default=8,
                        help='Run age DDS guidance every N steps (independent of --diffusion_guidance_interval). '
                             'DEFAULT lowered from 16 to 8 (matching non-age) -- 16 was LESS '
                             'frequent than non-age despite age being the hardest attribute, i.e. '
                             'the hardest attribute was getting the least diffusion supervision.')
    parser.add_argument('--age_diffusion_weight', type=float, default=0.1,
                        help='Separate loss weight for the AGE DDS pass. DEFAULT changed from -1 '
                             '(fall back to the shared --diffusion_guidance_weight, 0.01, same tiny '
                             'weight as glasses/gender) to 0.1 -- gives the diffusion teacher real '
                             'pull on aging without touching the other attributes. Pass a negative '
                             'value to restore the old fall-back-to-shared-weight behavior.')
    parser.add_argument('--age_dds_fine_layer_start', type=int, default=12,
                        help='Fine-layer cutoff for the AGE DDS pass specifically. DEFAULT changed '
                             'from -1 (fall back to the shared --dds_fine_layer_start, 7, which '
                             'blocks DDS gradients from the fine W+ layers 7-17 -- exactly the '
                             'layers that carry wrinkles/skin texture/gray hair, so the diffusion '
                             'teacher could not teach real aging texture and the model fell back on '
                             'the coarse/global color-shift shortcut) to 12: the documented '
                             'middle-ground value, letting the teacher reach most texture layers. '
                             'Set to 18 for fully unblocked (higher risk), or a negative value to '
                             'restore the old fall-back-to-7 behavior.')

    # ── Frozen CLIP semantic target loss ───────────────────────────────
    parser.add_argument('--use_clip_prompt_loss', action=argparse.BooleanOptionalAction, default=True,
                        help='Enable frozen CLIP prompt loss for semantic direction supervision. '
                             'DEFAULT changed from off to on -- required for --clip_prompt_mode/'
                             '--clip_prompt_glasses_weight/--clip_prompt_age_weight (below) to have '
                             'any effect; without it those are silently no-ops. Pass '
                             '--no-use_clip_prompt_loss to restore the old default.')
    parser.add_argument('--clip_prompt_model', type=str, default='ViT-B/32',
                        help='OpenAI CLIP model name.')
    parser.add_argument('--clip_prompt_weight', type=float, default=0.03,
                        help='Weight for CLIP prompt loss. Suggested range: 0.02–0.05.')
    parser.add_argument('--clip_prompt_temperature', type=float, default=1.0,
                        help='Temperature for softplus sharpness in CLIP loss (absolute mode only).')
    parser.add_argument('--clip_prompt_mode', default='directional', choices=['absolute', 'directional'],
                        help="'absolute' pulls the edited image toward the target prompt "
                             "regardless of the source. A visual audit (attr 39, direction rm) "
                             "found this lets the model reach a high CLIP 'looks old' score via a "
                             "red/orange color shift instead of real structural aging -- a "
                             "shortcut, not the intended edit, and the actual source of the "
                             "age color-cast artifact. 'directional' (StyleGAN-NADA style, now "
                             "DEFAULT, was 'absolute') instead rewards moving the image, from ITS "
                             "OWN source, along the same CLIP-space axis that separates the pos/"
                             "neg prompts -- closing off shortcuts that shift every image the same "
                             "way regardless of content. Costs one extra CLIP image encode per "
                             "step (source image). Pass 'absolute' to restore the old default.")
    parser.add_argument('--clip_prompt_interval', type=int, default=1,
                        help='Compute CLIP loss every N steps (1 = every step).')
    parser.add_argument('--clip_prompt_num_augs', type=int, default=4,
                        help='Number of random crop/flip views the CLIP prompt loss averages '
                             'its score over, per image. 1 = the old single fixed full-frame '
                             'view, which the generator can attack with spatially-fixed '
                             'high-frequency patterns that raise the CLIP score with no semantic '
                             'change -- the CLIP-side twin of the r34 teacher-fooling --teacher_aug '
                             'already defends against. Averaging over views forces a pattern to '
                             'survive translation/scale/flip to keep scoring. Costs this many CLIP '
                             'image encodes per step (doubled in directional mode); lower it to 2 '
                             'if step time matters, 1 to restore the old behavior.')
    parser.add_argument('--clip_prompt_aug_min_scale', type=float, default=0.75,
                        help='Smallest random crop side, as a fraction of the image, for '
                             '--clip_prompt_num_augs. Too small and the crop can miss the '
                             'attribute entirely (e.g. crop out the eyes on a glasses edit).')
    parser.add_argument('--clip_prompt_age_weight', type=float, default=3.0,
                        help='Per-sample weight multiplier for age (attr 39) in CLIP loss.')
    parser.add_argument('--clip_prompt_gender_weight', type=float, default=1.0,
                        help='Per-sample weight multiplier for gender (attr 20) in CLIP loss.')
    parser.add_argument('--clip_prompt_bangs', action=argparse.BooleanOptionalAction, default=False,
                        help='Give Bangs (5) its own CLIP prompt pair in the training CLIP loss '
                             '(models/clip_prompt_loss.py _OPTIONAL_PROMPTS). Without it Bangs falls '
                             'back to the generic "a face photo" / "a distorted face photo" pair, so '
                             'its CLIP loss has no bangs signal at all. Off by default so earlier '
                             'runs reproduce.')
    parser.add_argument('--clip_prompt_bangs_weight', type=float, default=1.0,
                        help='Per-sample CLIP loss weight for Bangs under --clip_prompt_bangs.')
    parser.add_argument('--clip_prompt_glasses_weight', type=float, default=3.0,
                        help='Per-sample weight multiplier for eyeglasses (attr 15) in CLIP '
                             'loss. Eyeglasses-add is the biggest independent-judge gap (r34 '
                             'teacher ~91%% but CLIP judge ~44%%, i.e. teacher-fooling) AND '
                             'was historically the attribute that got the LEAST semantic help '
                             '(age has a 3x CLIP weight and its own diffusion guidance; '
                             'glasses had neither). DEFAULT raised from 1.0 to 3.0 to force '
                             'real, CLIP-visible glasses instead of a decision-boundary trick '
                             'the frozen r34 classifier alone rewards. Try up to 5.0 if '
                             'eyeglasses structure is still incomplete.')

    # ── EMA (exponential moving average) of trainable weights ──────────────
    parser.add_argument('--use_ema', action=argparse.BooleanOptionalAction, default=True,
                        help='Track an EMA shadow copy of prior/conditioner/attr_scales/'
                             'reg_loss_weights/direction_bank, saved alongside the live '
                             'checkpoints under save_models_ema/. Point --ckpt_dir at that '
                             'directory at eval time to use the EMA weights instead of the '
                             'raw (noisier) live weights; no eval code changes needed since '
                             'the file naming matches save_models/ exactly.')
    parser.add_argument('--ema_decay', type=float, default=0.999,
                        help='EMA decay per optimizer step. 0.999 ~= averaging over the last '
                             '~1000 steps. Higher = smoother but slower to reflect recent training.')

    # ── Hinge identity loss ─────────────────────────────────────────────────
    parser.add_argument('--id_attr_subspace', default=None,
                        help='Attribute subspace of the training ID embedding (facenet VGGFace2), '
                             'from scripts/id_attr_subspace.py --out_subspace. The identity '
                             'similarity of id_loss is then taken after projecting that subspace out of '
                             'both unit embeddings (and re-normalising): the loss no longer charges '
                             'the change an edit must make along gender/age/glasses/beard directions '
                             '(stage 1: 30-51%% of the embedding change of an edit lies there), so a '
                             'higher --id_hinge_threshold can hold the rest of the identity without '
                             'fighting the edit. Default off.')
    parser.add_argument('--id_loss_hinge', action=argparse.BooleanOptionalAction, default=False,
                        help='Replace the continuous id_loss (1 - cosine_sim, always pulling) with '
                             'a hinge loss that is exactly zero once id cosine similarity is at or '
                             'above --id_hinge_threshold, and only pulls below that floor. Lets the '
                             'model spend its full editing budget above the safety line instead of '
                             'constantly fighting a continuous pull, without weakening the floor '
                             'itself. This threshold is a fixed safety policy, not a per-attribute '
                             'learnable target -- a learnable floor could degenerate toward 0 and '
                             'remove the safety net it exists to provide.')
    parser.add_argument('--id_hinge_threshold', type=float, default=0.8,
                        help='Identity cosine-similarity floor for --id_loss_hinge.')
    parser.add_argument('--adaptive_layer_gate', action='store_true',
                        help='G1: learn per-example W+ layer gains on the no-bank flow edit')
    args = parser.parse_args()
    if args.adaptive_layer_gate and args.direction_bank_path:
        parser.error('G1 requires a no-bank run')
    if args.direction_bank_path:
        args.bank_sha256 = check_training_bank(args, resolve_resume_save_dir(args.resume_dir))
    prior_factors = parse_attr_spec(args.bank_prior_factors)
    if args.bank_reliability or prior_factors:
        if not args.direction_bank_path or args.bank_mode not in ('prior', 'anneal') or args.bank_prior_weight <= 0:
            parser.error('Reliability needs a bank, prior/anneal mode and positive prior weight')
        if args.bank_reliability and prior_factors:
            parser.error('Choose either sample reliability or fixed per-attribute factors')
        if any(i not in args.attribute_index or not (0 <= v <= 1) for i, v in prior_factors.items()):
            parser.error('Prior factors must be in [0,1] for the selected attribute ids')
    if args.soft_target_override:
        for _chunk in args.soft_target_override.split(','):
            _a, _lo, _hi = _chunk.strip().split(':')
            SOFT_TARGET_TABLE[int(_a)] = (float(_lo), float(_hi))
    COUPLED_TARGETS = parse_coupled_targets(args.coupled_targets)
    if args.flow_bn_stats == 'dataset' and args.resume_dir:
        raise ValueError('--flow_bn_stats dataset replaces the flow BatchNorm stats a resumed flow '
                         'was trained with; use --flow_bn_stats freeze with --resume_dir')
    DDS_PROJECT = [x for x in args.dds_project.split(',') if x]
    if set(DDS_PROJECT) - {'tgt', 'id', 'pres'}:
        raise ValueError(f'--dds_project {args.dds_project}: names are tgt, id, pres')
    if DDS_PROJECT and args.dds_grad_ratio <= 0:
        raise ValueError('--dds_project works on the gradients --dds_grad_ratio computes; set it > 0')
    torch.manual_seed(args.seed)
    if args.adaptive_layer_gate:
        import random
        import numpy as np
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    args.code_version = code_version()
    print(f'** code version {args.code_version}, seed {args.seed}')

    os.environ['WANDB_MODE'] = args.wandb_mode

    # Settled before wandb and config.json record the args, so the saved config
    # is what runs.
    if args.age_gender_balance:
        if not (args.score_balanced_sampling and args.attribute_sampling == 'cycle'):
            raise ValueError('--age_gender_balance needs score-balanced cycle sampling '
                             '(--attribute_sampling cycle with --score_balanced_sampling, the default)')
        if 39 not in [int(a) for a in args.attribute_index] or 20 not in [int(a) for a in args.attribute_index]:
            raise ValueError('--age_gender_balance needs both 39 (Young) and 20 (Male) in --attribute_index')
        args.align_sampler_global_step = True

    wandb_kwargs = dict(
        project=args.wandb_project,
        name='{}_{}'.format(args.model_name,args.run_name),
    )
    if args.wandb_entity:
        wandb_kwargs['entity'] = args.wandb_entity
    
    save_root = os.path.join('./output', args.model_name, args.run_name)
    logger = WANDBLoggerX(save_root=save_root,
                          print_freq=args.print_freq,
                          config=args,
                          **wandb_kwargs)
    # Persist the full run config next to the checkpoints. evaluate_sdflow.py
    # auto-loads this file so eval model-structure flags can never silently
    # drift from what was trained (the strict=False loads would otherwise hide
    # such a mismatch completely).
    os.makedirs(save_root, exist_ok=True)
    with open(os.path.join(save_root, 'config.json'), 'w') as _f:
        json.dump(vars(args), _f, indent=2, default=str)
    print(f'** run config saved to {os.path.join(save_root, "config.json")}')
    _mechanism_report(args)
    attribute_index = torch.tensor(args.attribute_index,dtype=int)
    # Local column of src_probs (ordered by attribute_index)
    # that holds the source image's Male probability, for the age DDS
    # prompt's gender-conditioned wording. None when 20 isn't being trained.
    gender_local_idx = args.attribute_index.index(20) if 20 in args.attribute_index else None
    base_condition_dim = args.id_cond_dim + len(args.attribute_index)
    condition_dim = base_condition_dim
    prior = cnf(
        512,
        args.flow_modules,
        condition_dim,
        args.num_blocks,
        velocity_field=args.velocity_field,
        num_layers=18,
        gate_hidden_dim=args.lag_gate_hidden_dim,
        gate_init_bias=args.lag_gate_init_bias,
        attr_context_dim=len(args.attribute_index),
        train_T=False,
        layer_embed=args.velocity_layer_embed,
    ).cuda()
    if args.adaptive_layer_gate:
        attach_gate(prior, len(args.attribute_index))
        print('** G1 adaptive layer gate enabled (18 layers, initial gain 0.95)')
    _transport_on = args.transport_kinetic_weight > 0 or args.transport_jacobian_weight > 0
    if _transport_on:
        print(f'** transport regularizer on {set_transport_reg(prior, True, args.transport_target)} CNF block(s) '
              f'({args.transport_target} velocity): kinetic {args.transport_kinetic_weight:g}, '
              f'jacobian {args.transport_jacobian_weight:g}')
    # prior.load_state_dict(torch.load('./pretrained_models/ffhq_prior.pth',map_location='cpu'),strict=True)
    
    img_transform = T.Compose([
        T.ToTensor(),
        T.Resize((args.img_size,args.img_size)),
        T.Normalize(mean=0.5,std=0.5)
    ])
    train_dataset = SDFlowDataset(index_file=args.index_file,
                                         image_root=args.image_root,
                                         latents_file=args.latent_file,
                                         preds_file=args.preds_file,
                                         train=True,
                                         transform=img_transform)
    
    test_dataset = SDFlowDataset(index_file=args.index_file,
                                        image_root=args.image_root,
                                        latents_file=args.latent_file,
                                        preds_file=args.preds_file,
                                        train=False,
                                        transform=img_transform)
    
    if args.score_balanced_sampling and args.attribute_sampling == 'cycle':
        train_attr_scores = _collect_dataset_attr_scores(train_dataset, args.attribute_index)
        _gender_scores = None
        _gender_attrs = None
        if args.age_gender_balance:
            _local = [int(a) for a in args.attribute_index]
            _gender_scores = train_attr_scores[:, _local.index(20)]
            _gender_attrs = [_local.index(39)]
        # step_offset is filled in once start_step is known (after --resume_dir
        # is parsed further down); the sampler is not iterated before that.
        train_sampler = ScoreBalancedBatchSampler(
            train_attr_scores,
            batch_size=args.batch,
            steps_per_epoch=len(train_dataset) // args.batch,
            low_threshold=args.score_balance_low,
            high_threshold=args.score_balance_high,
            seed=args.seed,
            align_global_step=args.align_sampler_global_step,
            gender_scores=_gender_scores,
            gender_balance_attrs=_gender_attrs,
        )
        if args.age_gender_balance:
            _ai = _gender_attrs[0]
            for _side in ('low', 'high'):
                _gp = train_sampler.gender_pools.get((_ai, _side))
                if _gp is None:
                    print(f'** age_gender_balance: Young {_side} pool has no male or no female '
                          f'sources; drawing it unsplit.')
                else:
                    print(f'** age_gender_balance: Young {_side} pool male={len(_gp["m"])} '
                          f'female={len(_gp["f"])} -> drawn 50/50')
        train_loader = data.DataLoader(IndexedDataset(train_dataset),
                                       batch_sampler=train_sampler,
                                       num_workers=args.num_workers,
                                       pin_memory=True)
        low_counts = [len(p) for p in train_sampler.low_pools]
        high_counts = [len(p) for p in train_sampler.high_pools]
        print(f'** score-balanced sampler enabled. low pools: {low_counts}, high pools: {high_counts}')
    else:
        train_sampler = None
        train_loader = data.DataLoader(IndexedDataset(train_dataset),
                                       shuffle=True,
                                       batch_size=args.batch,
                                       num_workers=args.num_workers,
                                       pin_memory=True,
                                       drop_last=True)
    test_batch = args.batch if args.batch<=8 else 8
    test_loader = data.DataLoader(test_dataset, 
                                   shuffle=False, 
                                   batch_size=test_batch,
                                   pin_memory=False,
                                   drop_last=True)
    print('** dataloader initialized successfully !')
    
    
    conditioner = IdentityAttributeConditioner(
        attr_dim=len(args.attribute_index),
        id_dim=args.id_cond_dim,
        id_scale=args.id_cond_scale,
        attr_backbone=args.attr_backbone,
        conditioner_backbone=args.conditioner_backbone,
        clip_model=args.clip_model,
        fused_hidden_dim=args.fused_hidden_dim,
    ).cuda()
    attr_scales = LearnableAttributeScales(len(args.attribute_index)).cuda()
    reg_fine_min_overrides_global = parse_reg_fine_weight_min_override(
        args.reg_fine_weight_min_override)
    reg_fine_min_overrides = {}
    for attr, floor in reg_fine_min_overrides_global.items():
        if attr not in args.attribute_index:
            raise ValueError(f'--reg_fine_weight_min_override lists attr {attr}, which is not '
                             f'in --attribute_index {args.attribute_index}.')
        reg_fine_min_overrides[args.attribute_index.index(attr)] = floor
    if reg_fine_min_overrides:
        print(f'** per-attribute fine reg-loss floor override: '
             f'{reg_fine_min_overrides_global} (global attr idx -> min_value)')
    reg_loss_weights = LearnableRegLossWeights(
        len(args.attribute_index),
        init_global=args.reg_global_weight_init,
        init_coarse=args.reg_coarse_weight_init,
        init_fine=args.reg_fine_weight,
        min_weight=args.reg_weight_min,
        fine_min_overrides=reg_fine_min_overrides,
    ).cuda()
    trainable_params = list(prior.parameters()) + list(conditioner.parameters())
    if args.direction_bank_path:
        # Read K from the bank file itself rather than trusting --direction_k:
        # editor.py and evaluate_sdflow.py both do the same at load time, so
        # --direction_k silently disagreeing with the bank's real K would build
        # a checkpoint here (e.g. K truncated 4->1, discarding 3 of 4 stratified
        # directions per attribute) that those scripts then fail to load with a
        # direction_units shape mismatch. There is only one correct K per bank
        # file; don't let two independently-set numbers disagree about it.
        _bank_meta = torch.load(args.direction_bank_path, map_location='cpu')
        _bank_num_k = bank_num_k(_bank_meta, default=args.direction_k) if isinstance(_bank_meta, dict) else args.direction_k
        if _bank_num_k != args.direction_k:
            print(f'** Direction Bank: --direction_k={args.direction_k} ignored, '
                  f'using num_k={_bank_num_k} from {args.direction_bank_path}')
        # No per-attribute direction_scale/layer_scale/delta_max_norm. Age,
        # glasses, and gender DO get their own residual_scale INIT
        # (--age_residual_scale, --glasses_residual_scale,
        # --male_residual_scale) -- every other attribute still starts from
        # the same shared --direction_residual_scale. All of them keep
        # learning their own value from that starting point via gradient
        # descent (see AttributeDirectionBank.residual_scale_raw); the only
        # magnitude safety net fixed in advance is guided_delta_max_norm.
        _per_attr_residual_scale = [
            args.age_residual_scale if (idx == 39 and args.age_residual_scale >= 0)
            else args.glasses_residual_scale if (idx == 15 and args.glasses_residual_scale >= 0)
            else args.male_residual_scale if (idx == 20 and args.male_residual_scale >= 0)
            else args.direction_residual_scale
            for idx in args.attribute_index
        ]
        direction_bank = AttributeDirectionBank(
            num_attrs=len(args.attribute_index),
            num_layers=18,
            latent_dim=512,
            num_k=_bank_num_k,
            bank_path=args.direction_bank_path,
            attribute_index=args.attribute_index,
            residual_scale=args.direction_residual_scale,
            per_attr_residual_scale=_per_attr_residual_scale,
            freeze_directions=args.direction_freeze,
            residual_max_norm=args.residual_max_norm,
            guided_delta_max_norm=(
                args.direction_guided_delta_max_norm
                if args.direction_guided_delta_max_norm > 0 else None
            ),
            use_attr_lora=args.use_attr_lora,
            attr_lora_rank=args.attr_lora_rank,
            signed_magnitude_input=args.signed_magnitude_input,
            magnitude_latent_cond=args.magnitude_latent_cond,
            gate_usage_ema_decay=args.gate_usage_ema_decay,
            bank_mode=args.bank_mode,
            bank_mix=args.bank_mix_start if args.bank_mode == 'anneal' else 1.0,
        ).cuda()
        if args.freeze_direction_bank_nets:
            for p in direction_bank.parameters():
                p.requires_grad_(False)
            print('** Direction Bank trainable nets frozen for safe fine-tuning')
        trainable_params += [
            p for p in direction_bank.parameters()
            if p.requires_grad and p is not direction_bank.residual_scale_raw
        ]
        print(f'** Direction Bank enabled: {args.direction_bank_path} (bank_mode={args.bank_mode})')
        if args.age_gate_by_strata:
            if not all(a in args.attribute_index for a in (15, 20, 39)):
                raise ValueError('--age_gate_by_strata needs 15, 20 and 39 in --attribute_index')
            _per = direction_bank.enable_strata_routing(
                args.attribute_index.index(39), args.attribute_index.index(20),
                args.attribute_index.index(15))
            print(f'** Age strata routing ON: each Young edit uses only the {_per} slot(s) of '
                  f'its source\'s gender x glasses stratum.')
        for _a in (args.gate_uniform_attrs or []):
            direction_bank.set_uniform_gate(args.attribute_index.index(_a))
            print(f'** direction-bank gate for attr {_a} forced uniform (averaged slots)')
        for _a, _c in parse_attr_spec(args.residual_scale_cap).items():
            direction_bank.set_residual_cap(args.attribute_index.index(_a), _c)
            print(f'** residual_scale for attr {_a} capped at {_c:g}')
        for _a, (_lo, _hi) in parse_attr_spec(args.bank_dir_layers, 'range').items():
            direction_bank.set_dir_layers(args.attribute_index.index(_a), _lo, _hi)
            print(f'** direction edit for attr {_a} restricted to W+ layers {_lo}-{_hi}')
    else:
        direction_bank = None
    trainable_params += list(attr_scales.parameters())
    trainable_params += list(reg_loss_weights.parameters())

    # Magnitude-controlling meta-parameters (edit-strength center, direction-bank
    # residual trust, reg_loss layer-group weights). The old hardcoded 0.1x lr,
    # combined with the softplus/exp reparam shrinking gradients near small
    # values, froze all of these at their init for the entire run (wandb:
    # residual_scale 0.05->0.0525 and attr_scale 1.0->1.02 over 65k steps) --
    # "learnable" in name only. Default multiplier is now 1.0 so they actually
    # learn; pass --meta_lr_mult 0.1 to reproduce the old frozen behavior.
    low_lr_params = [attr_scales.attr_log_scales, reg_loss_weights.log_weights_raw]
    if direction_bank is not None and direction_bank.residual_scale_raw.requires_grad:
        low_lr_params.append(direction_bank.residual_scale_raw)
    low_lr_ids = {id(p) for p in low_lr_params}
    # Everything the optimizer steps is gradient-clipped together (the bank's
    # residual_scale_raw is only in the low-lr group, and used to be left out).
    _tp_ids = {id(p) for p in trainable_params}
    clip_params = trainable_params + [p for p in low_lr_params if id(p) not in _tp_ids]

    param_groups = [
        {'params': [p for p in trainable_params if id(p) not in low_lr_ids],
         'lr': args.lr},
        {'params': low_lr_params, 'lr': args.lr * args.meta_lr_mult, 'weight_decay': 0.0},
    ]

    optimizer = optim.Adam(param_groups)
    # --max_steps: the cosine spans exactly this run, so its last checkpoint
    # is annealed. Otherwise the old behavior -- T_max over --epochs, which no
    # run in this project has ever reached (see --max_steps help).
    if args.max_steps is not None:
        _sched_T = max(1, args.max_steps // args.grad_accum_steps)
    else:
        _sched_T = args.epochs * len(train_loader) // args.grad_accum_steps
    if args.lr_schedule == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=_sched_T, eta_min=1e-6
        )
    else:
        # --lr_schedule wsd: flat at --lr, then the same cosine down to 1e-6 over
        # the last --lr_decay_frac of the run.
        _flat = int(round(_sched_T * (1.0 - args.lr_decay_frac)))
        _eta = 1e-6 / max(args.lr, 1e-12)

        def _wsd(step, _flat=_flat, _T=_sched_T, _eta=_eta):
            if step < _flat:
                return 1.0
            p = min(1.0, (step - _flat) / max(1, _T - _flat))
            return _eta + (1.0 - _eta) * 0.5 * (1.0 + math.cos(math.pi * p))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _wsd)
        print(f'** LR schedule wsd: flat for {_flat} optimizer steps, cosine to 1e-6 over the last {_sched_T - _flat}')

    ema_pairs = []       # [(live_module, ema_module, save_name), ...]
    ema_modules_for_save = {}
    if args.use_ema:
        prior_ema = make_ema_copy(prior)
        conditioner_ema = make_ema_copy(conditioner)
        attr_scales_ema = make_ema_copy(attr_scales)
        reg_loss_weights_ema = make_ema_copy(reg_loss_weights)
        ema_pairs = [
            (prior, prior_ema, 'prior'),
            (conditioner, conditioner_ema, 'conditioner'),
            (attr_scales, attr_scales_ema, 'attr_scales'),
            (reg_loss_weights, reg_loss_weights_ema, 'reg_loss_weights'),
        ]
        ema_modules_for_save = {name: ema for _, ema, name in ema_pairs}
        if direction_bank is not None:
            direction_bank_ema = make_ema_copy(direction_bank)
            ema_pairs.append((direction_bank, direction_bank_ema, 'direction_bank'))
            ema_modules_for_save['direction_bank'] = direction_bank_ema
        print(f'** EMA enabled (decay={args.ema_decay}); shadow weights saved to '
              f'save_models_ema/, point --ckpt_dir there at eval time to use them.')

    start_step = 0
    if args.resume_dir is not None:
        if args.resume_step is None:
            raise ValueError('--resume_step is required when --resume_dir is set')
        resume_save_dir = resolve_resume_save_dir(args.resume_dir)
        start_step = int(args.resume_step)
        print(f'[Resume] fine-tuning from {resume_save_dir} at step {start_step}')
        load_module_checkpoint(prior, resume_save_dir, 'prior', start_step, strict=False)
        load_module_checkpoint(conditioner, resume_save_dir, 'conditioner', start_step, strict=False)
        try:
            load_module_checkpoint(attr_scales, resume_save_dir, 'attr_scales', start_step, strict=False)
        except FileNotFoundError:
            print('[Resume] attr_scales checkpoint not found; using default adaptive scales.')
        try:
            load_module_checkpoint(reg_loss_weights, resume_save_dir, 'reg_loss_weights', start_step, strict=False)
        except FileNotFoundError:
            print('[Resume] reg_loss_weights checkpoint not found; using default init weights.')
        if reg_fine_min_overrides:
            # A resumed checkpoint saved AFTER this feature existed carries its own
            # min_floor buffer, which the strict=False load above just loaded verbatim --
            # silently reverting this run's --reg_fine_weight_min_override if the value
            # differs (e.g. tightening/loosening it partway through a run). Re-apply so
            # the CLI flag always wins over whatever a resumed checkpoint happened to save.
            with torch.no_grad():
                for local_idx, floor in reg_fine_min_overrides.items():
                    reg_loss_weights.min_floor[local_idx, 2] = float(floor)
        if direction_bank is not None and args.resume_direction_bank:
            _fresh_units = direction_bank.direction_units.detach().clone()
            load_module_checkpoint(direction_bank, resume_save_dir, 'direction_bank', start_step, strict=False)
            if args.bank_sha256 and args.direction_freeze and not torch.equal(
                    direction_bank.direction_units, _fresh_units):
                raise ValueError('Frozen checkpoint directions differ from verified bank')
            for _a in (args.reset_bank_magnitude or []):
                _before, _after = direction_bank.reset_magnitude(args.attribute_index.index(_a))
                print(f'[Resume] attr {_a} direction magnitude reset to the bank prior '
                      f'(mean per-layer magnitude {_before:.4f} -> {_after:.4f})')
            if args.refresh_bank_directions:
                for _a in args.refresh_bank_directions:
                    if _a not in args.attribute_index:
                        raise ValueError(f'--refresh_bank_directions {_a}: not in --attribute_index')
                    _r = args.attribute_index.index(_a)
                    with torch.no_grad():
                        _cos = (F.normalize(direction_bank.direction_units[_r], dim=-1)
                                * F.normalize(_fresh_units[_r], dim=-1)).sum(-1).mean().item()
                        direction_bank.direction_units[_r].copy_(_fresh_units[_r])
                    print(f'[Resume] attr {_a} direction_units refreshed from '
                          f'{args.direction_bank_path} (mean cos to the checkpoint\'s old '
                          f'units: {_cos:.3f}); other attributes keep the checkpoint\'s.')
        elif direction_bank is not None:
            print('[Resume] direction_bank checkpoint not loaded; using current bank path and safety controls.')
        if args.resume_optimizer:
            opt_path = os.path.join(resume_save_dir, 'optimizer-{}'.format(str(start_step).zfill(7)))
            if not os.path.exists(opt_path):
                raise FileNotFoundError(f'[Resume] missing optimizer checkpoint: {opt_path}')
            _opt_state = torch.load(opt_path, map_location='cpu')
            optimizer.load_state_dict(_opt_state)
            print(f'[Resume] loaded optimizer from {opt_path}')
            if args.max_steps is not None:
                # load_state_dict also restored each group's saved 'lr' (the
                # previous run's mid-cosine value). Under --max_steps this run
                # is its own cycle starting at --lr, so put that back; the
                # scheduler was built before this load and holds base_lrs.
                for _g, _base in zip(optimizer.param_groups, scheduler.base_lrs):
                    _g['lr'] = _base
        else:
            print('[Resume] optimizer state not loaded; using fresh optimizer for controlled fine-tuning.')

        if args.use_ema:
            # EMA shadow copies were made from the pre-resume (freshly constructed)
            # weights above; now that the live weights have been resumed, either
            # resume the EMA shadow too (if it was saved) or re-sync it to match
            # the resumed live weights so it isn't stuck at the old init.
            ema_resume_dir = os.path.join(os.path.dirname(resume_save_dir), 'save_models_ema')
            for live_module, ema_module, name in ema_pairs:
                if name == 'direction_bank' and not args.resume_direction_bank:
                    ema_module.load_state_dict(live_module.state_dict())
                    continue
                try:
                    load_module_checkpoint(ema_module, ema_resume_dir, name, start_step, strict=False)
                    if (name == 'direction_bank' and args.bank_sha256 and args.direction_freeze
                            and not torch.equal(ema_module.direction_units, live_module.direction_units)):
                        raise ValueError('EMA checkpoint directions differ from verified bank')
                except FileNotFoundError:
                    ema_module.load_state_dict(live_module.state_dict())
                    print(f'[Resume] {name}_ema checkpoint not found; re-synced EMA to resumed live weights.')

    log_modules = [prior, conditioner, attr_scales, reg_loss_weights, optimizer]
    if direction_bank is not None:
        log_modules.insert(-1, direction_bank)

    attr_disc = attr_disc_optim = None
    if args.attr_disc_weight > 0:
        if not args.losses_vs_recon:
            raise ValueError('--attr_disc_weight needs --losses_vs_recon (its real samples are the '
                             'source reconstructions)')
        from models.attr_discriminator import AttrConditionalDiscriminator
        attr_disc = AttrConditionalDiscriminator(len(args.attribute_index),
                                                 embed_sn=args.attr_disc_embed_sn).cuda().train()
        attr_disc_optim = optim.Adam(attr_disc.parameters(), lr=args.attr_disc_lr, betas=(0.0, 0.99))
        if args.resume_dir:
            try:
                load_module_checkpoint(attr_disc, resume_save_dir, 'attr_disc', start_step, strict=True)
                _opt_path = os.path.join(resume_save_dir, f'attr_disc_optim-{str(start_step).zfill(7)}')
                if os.path.exists(_opt_path):
                    attr_disc_optim.load_state_dict(torch.load(_opt_path, map_location='cpu'))
            except FileNotFoundError:
                print('[Resume] no attr_disc checkpoint; the attribute discriminator starts fresh '
                      f'(the editor gets no loss from it for {args.attr_disc_warmup} iterations).')
        log_modules += [attr_disc, attr_disc_optim]
        print(f'** Attribute-conditional discriminator (weight={args.attr_disc_weight}, '
              f'conf={args.attr_disc_conf}, warmup={args.attr_disc_warmup}) initialization success !')

    # Best-checkpoint tracking. The metric is the AccCeleb monitor, smoothed --
    # the raw value scores one small batch and lands on 0/0.5/1, so selecting on
    # it unsmoothed would just pick a lucky batch.
    best_metric_ema = None
    best_metric_seen = float('-inf')
    if args.save_best and not args.celeba_attr_judge_weights:
        print('** --save_best ignored: it selects on judge_celeb_acc_mean, which needs '
              '--celeba_attr_judge_weights')
    logger.modules = log_modules
    
    # Initialization for stylegan2 model
    ckpt = torch.load(args.stygan2_weights,map_location='cpu')
    G = Generator(size=1024,style_dim=512,n_mlp=8)
    G.load_state_dict(ckpt['g_ema'])
    G.cuda().eval()
    for p in G.parameters():
        p.requires_grad_(False)
    print('** StyleGAN2 model initialization success !')
    if args.conditioner_input == 'recon':
        # every make_condition call (BN calibration, previews, the EMA copy) reads the reconstruction;
        # the training step passes it in directly to reuse the one it renders anyway
        from models.conditioner import make_recon_fn
        conditioner.recon_fn = make_recon_fn(G)
        if args.use_ema:
            conditioner_ema.recon_fn = conditioner.recon_fn
        print('** conditioner reads the attributes off the reconstruction G(latent) (--conditioner_input recon)')

    discriminator = None
    if args.disc_realism_weight > 0:
        # Same checkpoint file as G, loaded from its "d" key -- adversarially
        # trained against THIS G's own artifact distribution, which is what
        # makes it a faithful realism signal (see --disc_realism_weight help).
        discriminator = Discriminator(size=1024, channel_multiplier=2)
        discriminator.load_state_dict(ckpt['d'])
        discriminator.cuda().eval()
        for p in discriminator.parameters():
            p.requires_grad_(False)
        print(f'** Frozen StyleGAN2 discriminator (realism regularizer, '
              f'weight={args.disc_realism_weight}) initialization success !')

    id_criterion = IDLoss(crop=True).cuda()
    id_criterion.eval()
    for p in id_criterion.parameters():
        p.requires_grad_(False)
    print('** IDLoss (ArcFace) initialization success !')

    attr_teacher = make_attr_classifier(args.attribute_backbone)
    attr_teacher.load_state_dict(load_network(args.attribute_weights))
    attr_teacher.cuda().eval()
    for p in attr_teacher.parameters():
        p.requires_grad_(False)
    print(f'** Frozen attribute teacher initialization success ! ({args.attribute_backbone})')
    teachers = [attr_teacher]
    if args.extra_teacher_weights:
        if args.celeba_attr_judge_weights and \
                os.path.abspath(args.celeba_attr_judge_weights) == os.path.abspath(args.extra_teacher_weights):
            raise SystemExit('--extra_teacher_weights is the CelebA judge: training on it would grade '
                             'the edits by the model they were optimized against')
        _extra = make_attr_classifier(args.extra_teacher_backbone)
        _extra.load_state_dict(load_network(args.extra_teacher_weights))
        _extra.cuda().eval()
        for p in _extra.parameters():
            p.requires_grad_(False)
        teachers.append(_extra)
        print(f'** Extra training teacher: {args.extra_teacher_weights} '
              f'({args.extra_teacher_backbone}), combine={args.teacher_combine}')

    def teacher_probs_each(x):
        """(K, B, 40) sigmoid probabilities of every training teacher."""
        return torch.stack([torch.sigmoid(t(x)[0][:, :40]) for t in teachers])

    def teacher_probs(x):
        """(B, 40+) combined probabilities; with one teacher exactly the sigmoid of
        its logits, as before."""
        if len(teachers) == 1:
            return torch.sigmoid(attr_teacher(x)[0])
        return teacher_probs_each(x).mean(0)

    # Independent AccCeleb monitor. Deliberately outside the loss: this is the
    # same classifier evaluate_sdflow.py reports AccCeleb with, so feeding it
    # gradients would turn the headline metric into self-grading. It exists
    # only so the real number is visible during a run instead of after it --
    # the training teacher saturates far earlier (AccT* 100% on Eyeglasses
    # against AccCeleb 88%), which is why loss curves kept looking healthy
    # while the independent judge disagreed.
    celeb_monitor = None
    if args.celeba_attr_judge_weights:
        from evaluation.evaluate_sdflow import CelebAAttrClassifierJudge
        celeb_monitor = CelebAAttrClassifierJudge(args.celeba_attr_judge_weights, 'cuda')
        for p_ in celeb_monitor.parameters():
            p_.requires_grad_(False)
        print(f'** AccCeleb monitor enabled (logging only, every '
              f'{args.celeba_judge_interval} steps): {args.celeba_attr_judge_weights}')

    face_parser = None
    if args.local_region_loss_weight > 0 or args.dds_face_mask \
            or args.hair_gray_loss_weight > 0 or args.hair_extent_loss_weight > 0:
        from common.face_parser import FaceParser
        try:
            face_parser = FaceParser(weights_path=args.face_parser_weights).cuda().eval()
            if args.local_region_loss_weight > 0:
                local_attrs = [a for a in args.attribute_index if a in LOCAL_REGION_CLASSES]
                print(f'** Face-parser locality loss enabled (weight='
                      f'{args.local_region_loss_weight}) for local attrs {local_attrs}')
                if args.local_region_head:
                    print(f'   ... and, with --local_region_head, for '
                          f'{[a for a in args.attribute_index if a not in LOCAL_REGION_CLASSES]}: '
                          f'nothing outside face+hair (dilate '
                          f'{args.local_region_head_dilate}px) may change.')
            if args.dds_face_mask:
                print('** DDS face mask enabled: diffusion-guidance gradient restricted to '
                      'the region each attribute is allowed to touch.')
            if args.hair_gray_loss_weight > 0:
                print(f'** Hair-graying loss enabled (weight={args.hair_gray_loss_weight}, '
                      f'target={args.hair_gray_relative_ratio}x source sat, capped at '
                      f'{args.hair_gray_abs_cap}) for age(39) removal edits')
            if args.hair_extent_loss_weight > 0:
                print(f'** Hair-EXTENT loss enabled (weight={args.hair_extent_loss_weight}, '
                      f'+/-{args.hair_extent_relative_change:.0%} of source coverage, '
                      f'capped [{args.hair_extent_min_frac}, {args.hair_extent_max_frac}]) '
                      f'for gender(20) edits -- uses the DIFFERENTIABLE FaceParser.region_prob, '
                      f'so it adds a BiSeNet backward pass on the steps it fires')
        except (FileNotFoundError, RuntimeError) as exc:
            face_parser = None
            _needs = [n for n, on in (('--hair_gray_loss_weight', args.hair_gray_loss_weight > 0),
                                      ('--hair_extent_loss_weight', args.hair_extent_loss_weight > 0))
                      if on]
            if _needs:
                # the hair losses would silently be 0
                raise RuntimeError(f'BiSeNet face parser failed to load ({exc}) but '
                                   f'{", ".join(_needs)} need(s) it.') from exc
            print(f'[WARN] Face parser unavailable ({exc}); DISABLED: local_region_loss '
                  f'(Eyeglasses locality) and the DDS face mask.')

    diffusion_guidance = None
    dds_tgt_norm_ema = {}     # --dds_ratio_ema: running target-gradient norm per attribute
    if args.use_diffusion_guidance:
        try:
            from models.diffusion_guidance import FrozenDiffusionDDSGuidance
            diffusion_guidance = FrozenDiffusionDDSGuidance(
                model_id=args.diffusion_model_id,
                vae_model_id=args.diffusion_vae_model_id or None,
                image_size=args.diffusion_image_size,
                timestep_min=args.diffusion_timestep_min,
                timestep_max=args.diffusion_timestep_max,
                guidance_scale=args.diffusion_guidance_scale,
                fp16=args.diffusion_fp16,
            ).cuda()
            print(f'** Frozen diffusion DDS guidance enabled: {args.diffusion_model_id}  '
                  f'weight={args.diffusion_guidance_weight}  interval={args.diffusion_guidance_interval}')
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                f'--use_diffusion_guidance is on by default but failed to load '
                f'{args.diffusion_model_id} ({exc}). This needs the `diffusers` package plus '
                f'either network access to HuggingFace or a local cache of the model. Pass '
                f'--no-use_diffusion_guidance to train without it (age gets less diffusion '
                f'supervision but everything else is unaffected).'
            ) from exc

    clip_prompt_loss_fn = None
    if args.use_clip_prompt_loss:
        try:
            from models.clip_prompt_loss import FrozenCLIPPromptLoss
        except ImportError as exc:
            raise RuntimeError(
                f'--use_clip_prompt_loss is on by default but failed to import ({exc}). Install '
                f'OpenAI CLIP (pip install git+https://github.com/openai/CLIP.git) or pass '
                f'--no-use_clip_prompt_loss to train without it.'
            ) from exc
        clip_prompt_loss_fn = FrozenCLIPPromptLoss(
            clip_model=args.clip_prompt_model,
            temperature=args.clip_prompt_temperature,
            mode=args.clip_prompt_mode,
            num_augs=args.clip_prompt_num_augs,
            aug_min_scale=args.clip_prompt_aug_min_scale,
            extra_attrs=[5] if args.clip_prompt_bangs else [],
        ).cuda().eval()
        for p in clip_prompt_loss_fn.parameters():
            p.requires_grad_(False)
        print(f'** CLIP prompt loss enabled: {args.clip_prompt_model}  '
              f'weight={args.clip_prompt_weight}  interval={args.clip_prompt_interval}')

    test_loader_iter = iter(test_loader)
    fixed_preview_batch = None
    if args.preview_mode == 'fixed_balanced':
        fixed_preview_batch = _build_fixed_preview_batch(
            test_dataset,
            args.attribute_index,
            test_batch,
        )
        print(f'** fixed preview indices: {fixed_preview_batch[-1]}')

    # --max_steps overrides --epochs: enough epochs to cover it, and the loop
    # below stops at exactly max_steps (inclusive, so n_iter reaches
    # start_step + max_steps and that step is checkpointed).
    if args.max_steps is not None:
        _n_epochs = -(-(args.max_steps + 1) // len(train_loader))
        print(f'** --max_steps {args.max_steps}: run ends at step {start_step + args.max_steps}; '
              f'cosine LR {args.lr:g} -> 1e-6 over this run.')
    else:
        _n_epochs = args.epochs
    if train_sampler is not None:
        train_sampler.step_offset = start_step
        _misaligned = (start_step % len(args.attribute_index) != 0
                       or len(train_loader) % len(args.attribute_index) != 0)
        if train_sampler.align_global_step:
            print(f'** sampler aligned to global step (offset {start_step}).')
        elif _misaligned:
            print(f'** WARNING: score-balanced sampler is NOT aligned with the edited attribute '
                  f'(start_step {start_step}, {len(train_loader)} steps/epoch, '
                  f'{len(args.attribute_index)} attrs): batches are balanced for a different '
                  f'attribute than the one being edited. Pass --align_sampler_global_step.')
    # --id_hinge_threshold_override: per-LOCAL-attribute hinge floor, indexed
    # by mid_idx in the loop. None = the shared --id_hinge_threshold.
    _id_attr_Q = None
    if args.id_attr_subspace:
        _sub = torch.load(args.id_attr_subspace, map_location='cpu')
        _id_attr_Q = _sub['basis'].float().cuda()                    # (512, k), orthonormal columns
        _qerr = (_id_attr_Q.T @ _id_attr_Q - torch.eye(_id_attr_Q.shape[1], device='cuda')).abs().max()
        if _qerr > 1e-3:
            raise ValueError(f'{args.id_attr_subspace}: basis columns are not orthonormal ({_qerr:.2e})')
        print(f'** ID loss outside the attribute subspace: {_id_attr_Q.shape[1]} dims '
              f'({_sub.get("space", "?")}; attrs {_sub.get("attrs")})')
    _id_thr_by_local = None
    _id_over = parse_attr_spec(args.id_hinge_threshold_override)
    if _id_over:
        _id_thr_by_local = torch.full((len(args.attribute_index),), float(args.id_hinge_threshold))
        for _a, _t in _id_over.items():
            _id_thr_by_local[args.attribute_index.index(_a)] = float(_t)
        print(f'** ID hinge floor per attribute: '
              f'{dict(zip(args.attribute_index, _id_thr_by_local.tolist()))}')
        if not args.id_loss_hinge:
            print('[WARN] --id_hinge_threshold_override only applies with --id_loss_hinge')
    if args.reset_bank_magnitude and not (args.resume_dir and args.resume_direction_bank):
        print('[WARN] --reset_bank_magnitude does nothing without --resume_dir + '
              '--resume_direction_bank (a fresh bank already starts at the prior).')
    if args.flow_bn_stats == 'dataset':
        calibrate_flow_bn(prior, conditioner, id_criterion, train_dataset, train_loader,
                          args.flow_bn_calib_batches)
    if args.flow_bn_stats != 'update':
        _n_bn = len(freeze_flow_bn(prior))
        print(f'** flow BatchNorm stats frozen ({_n_bn} layers, --flow_bn_stats {args.flow_bn_stats})')
        if args.use_ema and args.flow_bn_stats == 'dataset':
            # fresh run (dataset excludes --resume_dir): the EMA equals the
            # live flow except for the stats just set
            prior_ema.load_state_dict(prior.state_dict())
    _stop_training = False
    for epoch in range(_n_epochs):
        if _stop_training:
            break
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        for i, datas in tqdm(enumerate(train_loader),total=len(train_loader)):
            local_step = epoch*len(train_loader)+i
            n_iter = start_step + local_step
            # Interval-gated terms count steps PER ATTRIBUTE when attributes are
            # cycled (attribute = n_iter % A): with n_iter % K, any K sharing a
            # factor with A only ever fired for some attributes (5 attributes and
            # --celeba_judge_interval 50 judged Eyeglasses only).
            _attr_step = (n_iter // len(args.attribute_index)
                          if args.attribute_sampling == 'cycle' else n_iter)
            if args.max_steps is not None and local_step > args.max_steps:
                _stop_training = True
                break

            # 4th item: the dataset index IndexedDataset appends (unused here).
            img,latent,pred,_ = datas
            if args.conditioner_bn == 'freeze' and local_step >= args.conditioner_bn_freeze_after:
                if local_step == args.conditioner_bn_freeze_after:
                    print(f'** conditioner BatchNorm frozen at step {n_iter}')
                freeze_conditioner_bn(conditioner)
            img = img.cuda()
            latent = latent.cuda()
            pred = pred.cuda()
            attributes = pred[:,attribute_index]
            zero_pad = torch.zeros(args.batch, 18, 1, device=latent.device, dtype=latent.dtype)
            
            _early_recon = None                  # G(latent) at img_size, rendered once and reused below
            if args.conditioner_input == 'recon':
                with torch.no_grad():
                    _recon_full = G([latent], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
                    _early_recon = resize_generated(_recon_full, (args.img_size, args.img_size), args.train_resize)
                    _cond_in = F.interpolate(_recon_full, (img.shape[-2], img.shape[-1]), mode='area')
                    # the condition describes the reconstruction, so does its distillation target
                    _kd_target = torch.sigmoid(attr_teacher(F.interpolate(
                        _recon_full, (256, 256), mode='area'))[0])[:, attribute_index.to(latent.device)]
                    del _recon_full
                _, id_cond, attr_cond = conditioner.make_condition(img, latent, id_criterion, attr_images=_cond_in)
                kd_loss = F.mse_loss(attr_cond, _kd_target)
            else:
                _, id_cond, attr_cond = conditioner.make_condition(img, latent, id_criterion)
                kd_loss = F.mse_loss(attr_cond, attributes)
            id_cond_train = apply_id_condition_dropout(id_cond, args.id_cond_dropout)

            if args.attribute_sampling == 'cycle':
                modify_idx = torch.full(
                    (args.batch,),
                    n_iter % len(args.attribute_index),
                    dtype=torch.long,
                    device=attributes.device,
                )
            else:
                modify_idx, _ = modify_one_attribute(attributes, mode='negative')
            batch_indices = torch.arange(args.batch, device=latent.device)
            mid_idx = modify_idx.to(latent.device).view(-1)
            if mid_idx.numel() == 1:
                mid_idx = mid_idx.expand(args.batch)
            # Edit direction (True = remove): see --train_edit_direction. The
            # flow edits from the conditioner's own reading of the source.
            _cond_src = attr_cond[batch_indices, mid_idx].detach()
            _cr_mask = None                      # which edits the reading rule may touch (None = all)
            _abstain = None                      # verified mode: edits with no direction supervision
            train_verified_frac = torch.zeros([], device=latent.device)
            train_abstain_frac = torch.zeros([], device=latent.device)
            if args.train_edit_direction == 'teacher':
                edit_is_rm = attributes[batch_indices, mid_idx] > 0.5
            elif args.train_edit_direction == 'verified':
                # correct the conditioner only where it is shown wrong: all teachers clear and on one
                # side, the precomputed r34 reading agreeing, the conditioner on the other side (or
                # within the margin of 0.5)
                if args.train_consistent_reading is None:
                    raise SystemExit('--train_edit_direction verified needs --train_consistent_reading')
                with torch.no_grad():
                    _gabs = attribute_index.to(mid_idx.device)[mid_idx]
                    _views = []
                    if 'photo' in args.verify_views or 'flip' in args.verify_views:
                        _ph = F.interpolate(img, (256, 256), mode='bilinear', align_corners=False)
                        if 'photo' in args.verify_views:
                            _views.append(_ph)
                        if 'flip' in args.verify_views:
                            _views.append(torch.flip(_ph, dims=[3]))
                    if 'recon' in args.verify_views:
                        _early_recon = _early_recon if _early_recon is not None else resize_generated(
                            G([latent], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1),
                            (args.img_size, args.img_size), args.train_resize)
                        _views.append(F.interpolate(_early_recon, (256, 256), mode='bilinear',
                                                    align_corners=False))
                    _reads = [attributes[batch_indices, mid_idx].float()]
                    for _v in _views:
                        _reads += list(teacher_probs_each(_v)[:, batch_indices, _gabs].float())
                    _vd = verified_direction(_cond_src.float(), torch.stack(_reads),
                                             margin=args.train_consistent_reading,
                                             clear=args.verify_clear, beat=args.verify_beat)
                    _cr_mask = _vd['correct']
                    _abstain = _vd['abstain']
                    edit_is_rm = _vd['rm']
                    train_verified_frac = _vd['verified'].float().mean()
                    train_abstain_frac = _abstain.float().mean()
            else:
                edit_is_rm = _cond_src > 0.5
            src_cond = torch.cat([id_cond_train, attr_cond], dim=1)
            src_attr_flow = attr_cond[batch_indices, mid_idx].detach()
            train_cr_frac = torch.zeros([], device=latent.device)
            if args.train_consistent_reading is not None:
                # --train_consistent_reading: the inference rule, in the encoding and the target
                _m = args.train_consistent_reading
                _col = attr_cond[batch_indices, mid_idx]
                _crv = torch.where(edit_is_rm, _col.clamp(min=0.5 + _m), _col.clamp(max=0.5 - _m))
                if _cr_mask is not None:
                    _crv = torch.where(_cr_mask, _crv, _col)
                _attr_cond_flow = attr_cond.clone()
                _attr_cond_flow[batch_indices, mid_idx] = _crv
                src_cond = torch.cat([id_cond_train, _attr_cond_flow], dim=1)
                src_attr_flow = _crv.detach()
                train_cr_frac = (_crv.detach() != _col.detach()).float().mean()
            approx21, delta_log_p2 = prior(latent, src_cond, zero_pad)
            transport_enc = collect_transport(prior)
            nfe_enc = flow_nfe(prior)

            # make base distribution standard normal distibution
            approx2 = standard_normal_logprob(approx21).view(args.batch, -1).sum(1, keepdim=True)
            delta_log_p2 = delta_log_p2.view(args.batch, -1).sum(1, keepdim=True)
            log_p2 = -(approx2 - delta_log_p2).mean() / (18*512)

            scale_noise = (args.train_scale_max - args.train_scale_min) / 2.0
            train_scale = attr_scales.get_attr_train_scale(mid_idx, base_noise=scale_noise).to(
                device=latent.device,
                dtype=latent.dtype,
            )
            _s_tgt = train_scale
            hard_flow_target = compute_soft_targets(src_attr_flow, mid_idx, args.attribute_index,
                                                    is_rm=edit_is_rm)
            soft_flow_target = src_attr_flow + _s_tgt * (hard_flow_target - src_attr_flow)
            target_out_of_range = ((soft_flow_target < 0) | (soft_flow_target > 1)).float().mean().detach()
            new_attr_cond = attr_cond.detach().clone()
            new_attr_cond = new_attr_cond.scatter(1, mid_idx.view(-1, 1), soft_flow_target.view(-1, 1))
            new_cond = torch.cat([id_cond_train.detach(), new_attr_cond], dim=1)
            new_latents_raw, _ = prior(approx21, new_cond, zero_pad, reverse=True)
            lag_dof_losses = collect_lag_dof_losses(prior)
            transport_dec = collect_transport(prior)
            nfe_dec = flow_nfe(prior)
            transport_kin = transport_jac = torch.zeros([], device=latent.device, dtype=latent.dtype)
            for _tr in (transport_enc, transport_dec):
                if _tr is not None:
                    transport_kin = transport_kin + _tr[0]
                    transport_jac = transport_jac + _tr[1]
            transport_loss = (args.transport_kinetic_weight * transport_kin
                              + args.transport_jacobian_weight * transport_jac)
            flow_delta = new_latents_raw - latent
            direction_bank_applied = False

            if direction_bank is not None:
                attr_delta = new_attr_cond - attr_cond.detach()
                direction_bank_applied = True
                if args.bank_mode == 'anneal':
                    direction_bank.set_mix(bank_mix_at(
                        n_iter, args.bank_mix_start, args.bank_mix_end,
                        args.bank_anneal_start_step, args.bank_anneal_steps))
                guided_delta = direction_bank(flow_delta, attr_delta, attr_idx=mid_idx, latent=latent,
                                              route_scores=attr_cond.detach())
            else:
                # Use the actual forward condition, including source recentering.
                guided_delta, layer_gains = gate_delta(
                    prior, latent, flow_delta, src_cond[:, -attr_cond.size(1):], new_attr_cond)

            loss_bank_prior = torch.zeros([], device=latent.device, dtype=latent.dtype)
            bank_prior_weight = 0.0
            if direction_bank_applied and args.bank_mode in ('prior', 'anneal'):
                bank_prior_weight = args.bank_prior_weight
                if args.bank_mode == 'anneal':
                    bank_prior_weight *= 1.0 - direction_bank.bank_mix

            final_delta_norm_pre_clip = guided_delta.reshape(guided_delta.shape[0], -1).norm(dim=1).mean().detach()
            guided_delta, final_delta_clip = cap_delta_norm(guided_delta, args.final_delta_max_norm)
            final_delta_norm = guided_delta.reshape(guided_delta.shape[0], -1).norm(dim=1).mean().detach()
            final_delta_clip_factor = final_delta_clip.mean().detach()
            safe_delta = guided_delta
            new_latents = latent + safe_delta

            # ── Source RECONSTRUCTION, G(latent) ────────────────────────────
            # Computed at most once per step and reused by every consumer
            # (--losses_vs_recon, the face-parser losses).
            src_recon = _early_recon
            if src_recon is None and (args.losses_vs_recon or face_parser is not None or args.bank_reliability):
                with torch.no_grad():
                    src_recon = G([latent], input_is_latent=True,
                                  randomize_noise=False)[0].clamp(-1, 1)
                    src_recon = resize_generated(src_recon, (args.img_size, args.img_size), args.train_resize)
            bank_metrics = {}
            if bank_prior_weight > 0:
                factors = None
                if args.bank_reliability:
                    bank_metrics = measure_bank(
                        G, id_criterion, teachers, latent, src_recon, direction_bank._last_dir_delta,
                        args.attribute_index, mid_idx, attr_delta[batch_indices, mid_idx], args.train_resize)
                    factors = bank_metrics['reliability']
                elif prior_factors:
                    factors = flow_delta.new_tensor([prior_factors.get(a, 1.) for a in args.attribute_index])[mid_idx]
                loss_bank_prior = direction_bank.prior_loss(flow_delta, args.bank_prior_margin, factors)

            # Reference image for id_loss / directional CLIP / DDS.
            loss_ref_img = src_recon if (args.losses_vs_recon and src_recon is not None) else img

            new_face_tensors = G([new_latents], input_is_latent=True,
                                 randomize_noise=False)[0].clamp(-1, 1)
            new_face_tensors = resize_generated(new_face_tensors, (args.img_size, args.img_size),
                                                args.train_resize)

            # ── Realism regularizer (frozen StyleGAN2 discriminator) ─────────
            # Every other loss here measures a specific proxy (classifier score,
            # feature distance, W+ displacement, diffusion noise residual), none
            # asks "does this look like a real photo" -- see --disc_realism_weight
            # help for the visual-audit evidence motivating this. Upsampled to
            # 1024 (D's native training resolution) rather than loading D at
            # img_size via strict=False, so the loaded weights match exactly.
            #
            # --disc_realism_attrs restricts which samples feed the discriminator
            # this step, same masking pattern as the hair-graying/local-region
            # losses below: map this step's LOCAL mid_idx to absolute CelebA ids,
            # then select. None (default) = no restriction, every sample counts.
            disc_realism_loss = torch.zeros([], device=latent.device, dtype=latent.dtype)
            if discriminator is not None:
                _disc_sel = new_face_tensors
                if args.disc_realism_attrs is not None:
                    _mid_abs_r = [args.attribute_index[int(j)] for j in mid_idx.detach().cpu().tolist()]
                    _realism_mask = torch.tensor(
                        [a in args.disc_realism_attrs for a in _mid_abs_r], device=latent.device)
                    _disc_sel = new_face_tensors[_realism_mask]
                if _disc_sel.shape[0] > 0:
                    _disc_input = F.interpolate(_disc_sel, (1024, 1024),
                                                mode='bilinear', align_corners=False)
                    disc_realism_loss = F.softplus(-discriminator(_disc_input)).mean()

            # ── Face-parser locality loss (local attributes only) ────────────
            # Outside the attribute's allowed facial region, the edited image
            # must match the source reconstruction. Compared against G(latent)
            # (not the real photo) so the inversion gap is not charged to the
            # edit. In cycle mode this fires on the local attribute's steps only.
            #
            # Both directions, with a direction-dependent mask (below). The
            # region mask is computed from the SOURCE
            # reconstruction. For a face that does not yet have glasses, BiSeNet
            # only labels the bare eyes/brows (no "glasses" class pixels exist
            # yet), which is much smaller than the actual frame footprint (it
            # extends toward the temples/cheeks). Enforcing "no change outside
            # this tight mask" on an add-glasses edit makes it geometrically
            # impossible to paint a full frame, and the model just gives up
            # drawing one (observed: v11 preview grid stopped adding glasses
            # entirely). For a face that already has glasses, the source mask
            # correctly covers the full frame, so removal edits are safe.
            # Direction-aware masking:
            #   removal (source HAS the attribute): BiSeNet sees the full frame
            #     on the source, so a precise mask (default blur) is safe.
            #   addition (source LACKS it): no glasses pixels exist yet, so the
            #     precise mask is far smaller than a real frame's footprint and
            #     would make painting one impossible (v11 stopped adding glasses
            #     entirely). Instead use a heavily dilated eye/brow mask
            #     (--local_region_add_blur) as a geometric prior for where a
            #     frame may appear; hair/mouth/background stay forbidden.
            local_region_loss = torch.zeros([], device=latent.device, dtype=latent.dtype)
            local_region_head_loss = torch.zeros([], device=latent.device, dtype=latent.dtype)
            hair_gray_loss = torch.zeros([], device=latent.device, dtype=latent.dtype)
            hair_extent_loss = torch.zeros([], device=latent.device, dtype=latent.dtype)

            # src_recon / loss_ref_img: computed earlier (right after the edit),
            # reused here unchanged.

            if face_parser is not None:
                _mid_abs = [args.attribute_index[int(j)] for j in mid_idx.detach().cpu().tolist()]
                _is_removal = edit_is_rm
                _is_local = torch.tensor([a in LOCAL_REGION_CLASSES for a in _mid_abs],
                                         device=latent.device)
                if _is_local.any():
                    _terms = []
                    for _abs_idx in set(a for a in _mid_abs if a in LOCAL_REGION_CLASSES):
                        _attr_sel = torch.tensor([a == _abs_idx for a in _mid_abs],
                                                 device=latent.device)
                        for _dir_sel, _sigma, _frac in [
                            (_attr_sel & _is_removal, 5, args.local_region_rm_dilate_frac),
                            (_attr_sel & ~_is_removal, int(args.local_region_add_blur),
                             args.local_region_add_dilate_frac),
                        ]:
                            if not _dir_sel.any():
                                continue
                            with torch.no_grad():
                                if args.local_region_true_dilate:
                                    # get_region_mask's blur is a NORMALIZED
                                    # gaussian: on a region as small as the
                                    # eyes it lowers the inside (~0.5 at sigma
                                    # 15) instead of growing the outside, so
                                    # the add-glasses mask allowed LESS change
                                    # at the eyes than the removal one. A
                                    # max-pool dilation grows it as intended.
                                    region = face_parser.get_region_mask(
                                        src_recon[_dir_sel], LOCAL_REGION_CLASSES[_abs_idx],
                                        blur_sigma=0)
                                    region = dilate_mask(region, max(1, round(_frac * region.shape[-1])))
                                else:
                                    region = face_parser.get_region_mask(
                                        src_recon[_dir_sel],
                                        LOCAL_REGION_CLASSES[_abs_idx],
                                        blur_sigma=_sigma,
                                    )
                            _terms.append(outside_region_preservation_loss(
                                new_face_tensors[_dir_sel], src_recon[_dir_sel], region))
                    if _terms:
                        local_region_loss = torch.stack(_terms).mean()

                # ── Head locality (--local_region_head) ──────────────────────
                # The same output-side constraint for attributes with no tight
                # region: nothing outside face+hair may change. Folded into
                # local_region_loss (one locality loss, one weight).
                if args.local_region_head and args.local_region_loss_weight > 0:
                    _head_sel = ~_is_local
                    if _head_sel.any():
                        with torch.no_grad():
                            # union of source and EDITED face+hair: hair that an
                            # edit grows into the background stays allowed
                            _src_face = face_parser.get_region_mask(
                                src_recon[_head_sel], FACE_CLASSES, blur_sigma=0)
                            _edit_face = face_parser.get_region_mask(
                                new_face_tensors[_head_sel].detach(), FACE_CLASSES, blur_sigma=0)
                            _allowed = dilate_mask(torch.maximum(_src_face, _edit_face),
                                                   args.local_region_head_dilate)
                        local_region_head_loss = outside_region_preservation_loss(
                            new_face_tensors[_head_sel], src_recon[_head_sel], _allowed)
                        # weight the two parts by how many samples each covers
                        _n_loc = int(_is_local.sum())
                        _n_head = int(_head_sel.sum())
                        local_region_loss = (local_region_loss * _n_loc
                                             + local_region_head_loss * _n_head) / (_n_loc + _n_head)

                # ── Hair-graying (age/39 removal direction only) ────────────
                # See --hair_gray_loss_weight help for the failure-audit evidence
                # motivating this. Only touches samples where THIS step's edited
                # attribute is age AND the edit direction is removal (src already
                # Young -> aging).
                #
                # Target is RELATIVE to each sample's OWN source saturation, not
                # a fixed absolute constant -- a single hardcoded target (e.g.
                # "saturation must drop below 0.15") implicitly assumes one
                # numerical definition of "gray" that does not fit every source
                # hair color/lighting condition equally: a person who starts
                # with vivid dyed-red hair and one who starts with dark brown
                # both need real desaturation, but by different absolute
                # amounts, while someone whose hair is already close to gray
                # needs almost none. Scaling the target off src_recon's own
                # measured saturation generalizes across any starting hair
                # color instead of encoding an assumption about what "old hair"
                # numerically looks like. The abs cap is a floor under that
                # scaling: without it, a sample that starts only mildly
                # saturated could satisfy the loss while remaining visibly
                # colored, since relative_ratio alone never asks for MORE than
                # proportional change.
                _is_attr_age = torch.tensor([a == 39 for a in _mid_abs], device=latent.device)
                if args.hair_gray_loss_weight > 0:
                    _is_age_rm = _is_attr_age & _is_removal
                    if _is_age_rm.any():
                        with torch.no_grad():
                            src_hair_mask = face_parser.get_region_mask(
                                src_recon[_is_age_rm], HAIR_REGION_CLASS, blur_sigma=3,
                            )
                            edit_hair_mask = face_parser.get_region_mask(
                                new_face_tensors[_is_age_rm], HAIR_REGION_CLASS, blur_sigma=3,
                            )
                        # Skip each sample where BiSeNet found ~no hair pixels in
                        # EITHER pass (bald, hat, hair out of frame) -- its mean
                        # would be dominated by a handful of misclassified pixels.
                        # Per sample (it used to be one check on the batch total).
                        _min_px = 0.01 * src_hair_mask[0].numel()
                        _ok_hair = ((src_hair_mask.flatten(1).sum(1) > _min_px)
                                    & (edit_hair_mask.flatten(1).sum(1) > _min_px))
                        if _ok_hair.any():
                            hair_gray_loss = directional_region_saturation_loss(
                                src_recon[_is_age_rm][_ok_hair], new_face_tensors[_is_age_rm][_ok_hair],
                                src_hair_mask[_ok_hair], edit_hair_mask[_ok_hair],
                                push=-1, relative_ratio=args.hair_gray_relative_ratio,
                                bound=args.hair_gray_abs_cap,
                            )

                # ── Hair EXTENT (gender/20, both directions) ─────────────
                # See --hair_extent_loss_weight for the audit this responds
                # to. Unlike the two blocks above this one optimises the
                # SIZE of the region, so it cannot use face_parser's
                # argmax'd, no_grad mask -- that would give it exactly zero
                # gradient. region_prob is the differentiable softmax
                # version; the cost is a BiSeNet backward pass here.
                if args.hair_extent_loss_weight > 0:
                    _is_gender = torch.tensor([a == 20 for a in _mid_abs],
                                              device=latent.device)
                    _terms_extent = []
                    for _sel, _push, _bound in (
                        (_is_gender & _is_removal, +1, args.hair_extent_max_frac),
                        (_is_gender & ~_is_removal, -1, args.hair_extent_min_frac),
                    ):
                        if not _sel.any():
                            continue
                        with torch.no_grad():
                            _src_prob = face_parser.region_prob(
                                src_recon[_sel], HAIR_REGION_CLASS)
                        _edit_prob = face_parser.region_prob(
                            new_face_tensors[_sel], HAIR_REGION_CLASS)
                        _terms_extent.append(directional_region_area_loss(
                            _src_prob, _edit_prob, push=_push,
                            relative_change=args.hair_extent_relative_change,
                            bound=_bound,
                        ))
                    if _terms_extent:
                        hair_extent_loss = torch.stack(_terms_extent).mean()

            reg_loss_global = (new_latents[:, :2, :] - latent[:, :2, :]).pow(2).mean(dim=(1, 2))
            reg_loss_coarse = (new_latents[:, 2:4, :] - latent[:, 2:4, :]).pow(2).mean(dim=(1, 2))
            reg_loss_fine = (new_latents[:, 4:, :] - latent[:, 4:, :]).pow(2).mean(dim=(1, 2))
            reg_weights = reg_loss_weights.weights_for(mid_idx)   # (B, 3): [global, coarse, fine]
            reg_loss = (
                reg_weights[:, 0] * reg_loss_global
                + reg_weights[:, 1] * reg_loss_coarse
                + reg_weights[:, 2] * reg_loss_fine
            ).mean()

            # Identity loss: edited face should preserve identity of original.
            # Hinge mode (--id_loss_hinge) is exactly zero once id cosine similarity
            # is at or above --id_hinge_threshold, so the model can spend its full
            # editing budget above that floor instead of a continuous pull fighting
            # counter_attr_loss even when identity is already well preserved.
            # Reference is the source RECONSTRUCTION by default (--losses_vs_recon),
            # not the real photo: otherwise the fixed inversion gap sits inside
            # id_loss as a constant penalty the edit cannot remove, and training
            # optimizes a different quantity than evaluate_sdflow.py reports
            # (which measures edited-vs-reconstruction identity).
            id_src_feat = F.normalize(id_criterion.extract_features(loss_ref_img), dim=1).detach()
            id_edit_feat = F.normalize(id_criterion.extract_features(new_face_tensors), dim=1)
            id_cos_sim = F.cosine_similarity(id_edit_feat, id_src_feat, dim=1)
            id_cos_raw = id_cos_sim.detach()
            if _id_attr_Q is not None:
                if _id_attr_Q.shape[0] != id_edit_feat.shape[1]:
                    raise ValueError(f'--id_attr_subspace is {_id_attr_Q.shape[0]}-dim, the ID '
                                     f'embedding {id_edit_feat.shape[1]}-dim')
                _po = lambda x: x - (x @ _id_attr_Q) @ _id_attr_Q.T
                id_cos_sim = F.cosine_similarity(_po(id_edit_feat), _po(id_src_feat), dim=1)
            if args.id_loss_hinge:
                if _id_thr_by_local is not None:
                    _thr = _id_thr_by_local.to(id_cos_sim.device)[mid_idx].to(id_cos_sim.dtype)
                    id_loss = F.relu(_thr - id_cos_sim).mean()
                else:
                    id_loss = F.relu(args.id_hinge_threshold - id_cos_sim).mean()
            else:
                id_loss = 1.0 - id_cos_sim.mean()

            # Frozen counterfactual teacher: external supervision on visual attribute change.
            # Shared-parameter augmentation before the teacher breaks adversarial
            # teacher-fooling (see teacher_augment docstring).
            # The source RECONSTRUCTION gets the same crop/flip/noise, for the
            # preservation loss below (with --losses_vs_recon).
            _pres_ref = src_recon if (args.losses_vs_recon and src_recon is not None) else None
            # --teacher_eot: every probability below is the mean over that many
            # independent augmentation draws (one draw = the old behavior).
            _n_eot = max(1, args.teacher_eot)
            _aug_strong = args.teacher_aug_strong
            if args.teacher_eot_skip_attrs:
                _mid_abs = attribute_index.to(mid_idx.device)[mid_idx]
                _skip = torch.zeros_like(_mid_abs, dtype=torch.bool)
                for _a in args.teacher_eot_skip_attrs:
                    _skip |= _mid_abs == _a
                if bool(_skip.all()):
                    _n_eot, _aug_strong = 1, False
            src_all = gen_all = gen_each = recon_all = None
            for _k in range(_n_eot):
                _aug = teacher_augment(
                    img, new_face_tensors,
                    enabled=args.teacher_aug,
                    noise_std=args.teacher_aug_noise,
                    ref_images=_pres_ref,
                    strong=_aug_strong,
                )
                src_face_256, new_face_256 = _aug[0], _aug[1]
                recon_face_256 = _aug[2] if _pres_ref is not None else None
                _src = teacher_probs(src_face_256) / _n_eot
                if len(teachers) == 1:
                    _each = None
                    _gen = teacher_probs(new_face_256) / _n_eot
                else:
                    _each = teacher_probs_each(new_face_256) / _n_eot   # (K, B, 40)
                    _gen = _each.sum(0) / len(teachers)
                _rec = None
                if recon_face_256 is not None:
                    with torch.no_grad():
                        _rec = teacher_probs(recon_face_256) / _n_eot
                src_all = _src if src_all is None else src_all + _src
                gen_all = _gen if gen_all is None else gen_all + _gen
                if _each is not None:
                    gen_each = _each if gen_each is None else gen_each + _each
                if _rec is not None:
                    recon_all = _rec if recon_all is None else recon_all + _rec
            src_probs = src_all[:, attribute_index].detach()
            gen_probs = gen_all[:, attribute_index]
            src_attr = src_probs[batch_indices, mid_idx]
            if args.target_src_from_recon and recon_face_256 is not None:
                src_attr = recon_all[:, attribute_index][batch_indices, mid_idx]
            # The FLOW was told which way to go by edit_is_rm (above: the
            # conditioner's reading, or the precomputed teacher reading with
            # --train_edit_direction teacher); this loss picks its direction
            # from the teacher's score on the augmented photo. Near 0.5 they
            # can disagree, and then the flow is asked to go one way while this
            # loss pulls the output the other: contradictory gradient on exactly
            # the ambiguous samples. dir_disagree_frac measures how often.
            # --target_direction_from_cond (or --train_edit_direction teacher)
            # makes the loss follow the flow's direction.
            dir_disagree = ((src_attr > 0.5) != edit_is_rm).float()
            if args.target_direction_from_cond or args.train_edit_direction in ('teacher', 'verified'):
                hard_teacher_target = compute_soft_targets(src_attr, mid_idx, args.attribute_index,
                                                           is_rm=edit_is_rm)
            else:
                hard_teacher_target = compute_soft_targets(src_attr, mid_idx, args.attribute_index)
            soft_target = src_attr + _s_tgt * (hard_teacher_target - src_attr)
            soft_target_for_loss = soft_target.detach()
            # Which end this edit moves toward, for the losses that only need a
            # direction (CLIP, DDS prompts read target >= 0.5).
            edit_end = hard_teacher_target.detach()
            edited_probs = gen_probs[batch_indices, mid_idx]
            if gen_each is not None and args.teacher_combine == 'min':
                # the teacher LEAST convinced the edit reached its end
                _gidx_t = attribute_index.to(mid_idx.device)[mid_idx]
                _per_t = gen_each[:, batch_indices, _gidx_t]                     # (K, B)
                edited_probs = torch.where(edit_end >= 0.5, _per_t.min(0).values,
                                           _per_t.max(0).values)
            # squared error to the soft target (a hinge variant had no effect at
            # matched identity and was removed)
            changed_mse_per_sample = (edited_probs - soft_target_for_loss).pow(2)
            if _abstain is not None:            # verified mode: no direction supervision there
                changed_mse_per_sample = changed_mse_per_sample * (~_abstain).to(changed_mse_per_sample.dtype)
            changed_loss = changed_mse_per_sample.mean()

            _zero = torch.zeros([], device=latent.device, dtype=latent.dtype)
            # Vectorized: build a boolean mask [B, num_attrs] where True = non-target attr.
            # In cycle mode all samples share the same mid_idx, but this handles random mode too.
            attr_range = torch.arange(len(args.attribute_index), device=latent.device)
            preserve_mask = attr_range.unsqueeze(0) != mid_idx.unsqueeze(1)  # [B, num_attrs]
            if preserve_mask.any():
                # Reference: the source reconstruction (--losses_vs_recon), like
                # the ID / CLIP / DDS losses. Against the real photo the other
                # attributes' scores differ by the inversion gap even with no
                # edit, a floor this loss could never get below.
                if recon_face_256 is not None:
                    _pres_probs = recon_all[:, attribute_index]
                else:
                    _pres_probs = src_probs
                diff_sq = (gen_probs - _pres_probs).pow(2)  # [B, num_attrs]
                preserve_loss = (diff_sq * preserve_mask.float()).sum() / preserve_mask.float().sum()
            else:
                preserve_loss = _zero.clone()
            counter_attr_loss = changed_loss + args.preserve_attr_weight * preserve_loss

            # --coupled_targets: attributes the edit must move along with it.
            coupled_loss = _zero.clone()
            if COUPLED_TARGETS and args.coupled_target_weight > 0:
                _gen_all = gen_all
                _mid_abs_c = torch.tensor([args.attribute_index[int(j)] for j in mid_idx.tolist()],
                                          device=latent.device)
                _terms = []
                for (_a, _add), _targets in COUPLED_TARGETS.items():
                    _sel = (_mid_abs_c == _a) & (edit_is_rm != _add)
                    if not _sel.any():
                        continue
                    for _b, _up in _targets:
                        _p = _gen_all[_sel, _b]
                        _terms.append((F.relu(0.7 - _p) if _up else F.relu(_p - 0.3)).pow(2))
                if _terms:
                    coupled_loss = torch.cat(_terms).mean()

            # ── Frozen CLIP semantic target loss ──────────────────────
            clip_semantic_loss = _zero.clone()
            clip_logs = {}
            if (
                clip_prompt_loss_fn is not None
                and args.clip_prompt_weight > 0
                and (args.clip_prompt_interval <= 1 or _attr_step % args.clip_prompt_interval == 0)
            ):
                _clip_abs_idx = torch.tensor(
                    [args.attribute_index[int(j)] for j in mid_idx.detach().cpu().tolist()],
                    device=latent.device, dtype=torch.long,
                )
                clip_loss_each, clip_logs = clip_prompt_loss_fn(
                    images=new_face_tensors,
                    attr_abs_idx=_clip_abs_idx,
                    # the END the edit moves toward (only its side of 0.5 is
                    # read): the soft target sits on the SOURCE side whenever
                    # train_scale is small, which used to flip the push
                    target_values=edit_end,
                    reduction='none',
                    # Directional CLIP measures cos(clip(edit) - clip(src), text_delta).
                    # The source MUST be the reconstruction, not the real photo:
                    # with the real photo, every img_delta carries the same
                    # inversion-gap offset in CLIP space on top of the actual
                    # edit direction, which drags the cosine toward that offset
                    # and away from the pos/neg text axis the loss is supposed
                    # to align to. That is very likely why this file's own notes
                    # record "directional CLIP loss left the color-cast
                    # unchanged" -- the directional signal was diluted, so it
                    # never got a fair test.
                    src_images=loss_ref_img if args.clip_prompt_mode == 'directional' else None,
                )   # clip_loss_each: (B,)
                clip_sample_weight = torch.ones_like(clip_loss_each)
                clip_sample_weight[_clip_abs_idx == 39] = args.clip_prompt_age_weight
                clip_sample_weight[_clip_abs_idx == 20] = args.clip_prompt_gender_weight
                clip_sample_weight[_clip_abs_idx == 15] = args.clip_prompt_glasses_weight
                if args.clip_prompt_bangs:
                    clip_sample_weight[_clip_abs_idx == 5] = args.clip_prompt_bangs_weight

                if _abstain is not None:
                    clip_sample_weight = clip_sample_weight * (~_abstain).to(clip_sample_weight.dtype)
                clip_semantic_loss = (clip_sample_weight * clip_loss_each).mean()

            if lag_dof_losses is None:
                lag_orth = _zero.clone()
                lag_gate_smooth = _zero.clone()
                lag_gate_sparse = _zero.clone()
            else:
                lag_orth = lag_dof_losses['orth']
                lag_gate_smooth = lag_dof_losses['gate_smooth']
                lag_gate_sparse = lag_dof_losses['gate_sparse']
            # Fixed relative weights are the three terms' pre-merge individual
            # defaults (0.005 / 0.003 / 0.01) -- see --lag_reg_weight help.
            # Individual terms above are kept (and still logged below) purely
            # for diagnostics; only this combined value is trained on.
            lag_reg_loss = 0.005 * lag_orth + 0.003 * lag_gate_smooth + 0.01 * lag_gate_sparse

            id_warmup_steps = 1500
            id_weight = args.id_loss_weight * min(1.0, n_iter / max(1, id_warmup_steps))
            if direction_bank is not None:
                dir_logs = direction_bank.last_logs if direction_bank_applied else {}
                # gate_load_balance_loss() returns a value computed INSIDE the
                # most recent direction_bank(...) forward call (see
                # _last_gate_diversity_loss in direction_bank.py) -- only valid
                # to read/backward through when that forward call actually
                # happened THIS step (direction_bank_applied). Reading it on a
                # step where direction_bank wasn't called would reuse a stale
                # tensor from a previous step whose autograd graph has already
                # been freed by that step's own .backward().
                dir_gate_diversity_loss = (
                    direction_bank.gate_load_balance_loss()
                    if (args.dir_gate_reg_weight > 0 and direction_bank_applied)
                    else _zero.clone()
                )
                # Same stale-tensor caveat as dir_gate_diversity_loss above --
                # gate_sharpness_loss() also reads a value computed inside
                # THIS step's direction_bank(...) forward call.
                dir_gate_sharpness_loss = (
                    direction_bank.gate_sharpness_loss()
                    if (args.dir_gate_reg_weight > 0 and direction_bank_applied)
                    else _zero.clone()
                )
            else:
                dir_logs = {}
                dir_gate_diversity_loss = _zero.clone()
                dir_gate_sharpness_loss = _zero.clone()
            # Marginal + conditional entropy, the standard mixture-of-experts
            # load-balancing pair -- see --dir_gate_reg_weight help for why
            # both terms are needed together.
            dir_gate_reg_loss = dir_gate_diversity_loss + dir_gate_sharpness_loss

            diffusion_loss = _zero.clone()       # non-age DDS (glasses/gender)
            age_diffusion_loss = _zero.clone()   # age DDS, separately weighted
            diffusion_logs = {}
            _age_dds_w = (args.age_diffusion_weight if args.age_diffusion_weight >= 0
                          else args.diffusion_guidance_weight)
            # Each DDS term is gated by its OWN weight: age DDS used to be
            # skipped whenever --diffusion_guidance_weight was 0.
            if diffusion_guidance is not None and (args.diffusion_guidance_weight > 0 or _age_dds_w > 0):
                mid_abs_idx = torch.tensor(
                    [args.attribute_index[int(j)] for j in mid_idx.detach().cpu().tolist()],
                    device=latent.device,
                    dtype=torch.long,
                )
                is_age = mid_abs_idx == 39
                # --dds_skip_attrs: these attributes get no non-age DDS at all
                dds_skip = torch.zeros_like(is_age)
                for _a in args.dds_skip_attrs:
                    dds_skip |= mid_abs_idx == _a
                if _abstain is not None:        # verified mode: abstained edits get no DDS either
                    dds_skip |= _abstain
                    is_age = is_age & ~_abstain

                non_age_fires = (
                    (~is_age & ~dds_skip).any()
                    and args.diffusion_guidance_weight > 0
                    and args.diffusion_guidance_interval > 0
                    and _attr_step % args.diffusion_guidance_interval == 0
                )
                age_fires = (
                    is_age.any()
                    and _age_dds_w > 0
                    and args.age_diffusion_interval > 0
                    and _attr_step % args.age_diffusion_interval == 0
                )

                # Fine-layer masking: DDS gradients only flow through W+ layers below
                # the cutoff; layers at/above it are detached. A separate G forward
                # avoids contaminating id/reg gradients that need fine layer info.
                # Age can use a DIFFERENT cutoff (--age_dds_fine_layer_start) so the
                # diffusion teacher can reach the fine layers that carry wrinkle/skin
                # texture, which the default cutoff (7) blocks -- see arg help.
                def _dds_face(fine_start):
                    if fine_start > 0 and fine_start < new_latents.size(1):
                        _nl = torch.cat([
                            new_latents[:, :fine_start, :],
                            new_latents[:, fine_start:, :].detach(),
                        ], dim=1)
                        _ft = G([_nl], input_is_latent=True,
                               randomize_noise=False)[0].clamp(-1, 1)
                        return resize_generated(_ft, (args.img_size, args.img_size), args.train_resize)
                    return new_face_tensors

                # --dds_face_mask: restrict the DDS gradient to the region each
                # attribute is allowed to touch, per-sample (a batch can mix
                # glasses and gender). Eyeglasses gets the narrow
                # LOCAL_REGION_CLASSES mask; everything else gets FaceParser's
                # default FACE_CLASSES mask, which already includes hair.
                def _dds_mask(images, abs_idx_1d):
                    if face_parser is None or not args.dds_face_mask:
                        return None
                    mask = torch.zeros(images.shape[0], 1, images.shape[2], images.shape[3],
                                       device=images.device, dtype=images.dtype)
                    for _a in set(abs_idx_1d.detach().cpu().tolist()):
                        _sel = abs_idx_1d == _a
                        if _a in LOCAL_REGION_CLASSES:
                            mask[_sel] = face_parser.get_region_mask(
                                images[_sel], LOCAL_REGION_CLASSES[_a])
                        else:
                            mask[_sel] = face_parser.get_mask(images[_sel])
                    return mask

                # Non-age samples (glasses, gender): standard cutoff and timestep range
                non_age_mask = ~is_age & ~dds_skip
                if non_age_fires:
                    # Gender may ask for its own fine-layer cutoff
                    # (--gender_dds_fine_layer_start), exactly as age does. A
                    # different cutoff means a different detach point, so it
                    # needs its own generator pass -- hence the split. When the
                    # flag is left at its default this collapses back to the
                    # single call it has always been, at the same cost.
                    _gender_fine = (args.gender_dds_fine_layer_start
                                    if args.gender_dds_fine_layer_start >= 0
                                    else args.dds_fine_layer_start)
                    if _gender_fine == args.dds_fine_layer_start:
                        _non_age_groups = [(non_age_mask, args.dds_fine_layer_start)]
                    else:
                        _is_gender_dds = mid_abs_idx == 20
                        _non_age_groups = [
                            (non_age_mask & ~_is_gender_dds, args.dds_fine_layer_start),
                            (non_age_mask & _is_gender_dds, _gender_fine),
                        ]
                    # DDS subtracts the source branch's noise residual as a bias
                    # correction; that cancellation is only valid when src and
                    # edit differ ONLY by the edit. Passing the real photo makes
                    # the residual difference also contain the inversion gap,
                    # leaving an uncancelled "fix the reconstruction" component
                    # in the gradient. See --losses_vs_recon.
                    for _grp_mask, _grp_fine in _non_age_groups:
                        if not _grp_mask.any():
                            continue
                        _face_non_age = _dds_face(_grp_fine)
                        _loss, _logs = diffusion_guidance(
                            src_images=loss_ref_img[_grp_mask],
                            edit_images=_face_non_age[_grp_mask],
                            attr_abs_idx=mid_abs_idx[_grp_mask],
                            target_values=edit_end[_grp_mask],
                            face_mask=_dds_mask(_face_non_age[_grp_mask], mid_abs_idx[_grp_mask]),
                            gender_rm_texture_cue=args.gender_rm_prompt_cue,
                            contrast_source=args.dds_contrast_prompt,
                            n_samples=args.dds_n_samples,
                        )
                        diffusion_loss = diffusion_loss + _loss
                        diffusion_logs.update(_logs)

                # Age samples: coarse timestep range, own interval, own fine-layer
                # cutoff (may reach fine layers), accumulated into age_diffusion_loss
                # so it can carry its own --age_diffusion_weight.
                if age_fires:
                    _age_fine_start = (args.age_dds_fine_layer_start
                                       if args.age_dds_fine_layer_start >= 0
                                       else args.dds_fine_layer_start)
                    _face_age = _dds_face(_age_fine_start)
                    _loss, _logs = diffusion_guidance(
                        src_images=loss_ref_img[is_age],
                        edit_images=_face_age[is_age],
                        attr_abs_idx=mid_abs_idx[is_age],
                        target_values=edit_end[is_age],
                        timestep_min=args.age_diffusion_timestep_min,
                        timestep_max=args.age_diffusion_timestep_max,
                        face_mask=_dds_mask(_face_age[is_age], mid_abs_idx[is_age]),
                        gender_prob=(src_probs[is_age, gender_local_idx].detach()
                                    if gender_local_idx is not None else None),
                        young_add_hair_cue=args.age_add_hair_prompt_cue,
                        contrast_source=args.dds_contrast_prompt,
                        n_samples=args.dds_n_samples,
                    )
                    age_diffusion_loss = age_diffusion_loss + _loss
                    diffusion_logs.update({f'age_{k}': v for k, v in _logs.items()})

            # --dds_grad_ratio: DDS weight set so its gradient on the edited W+
            # latent is a fixed fraction of the target loss's gradient there.
            _dds_w, _age_dds_w_eff = args.diffusion_guidance_weight, _age_dds_w
            dds_projected = _zero.clone()     # --dds_project: DDS as a projected W+ gradient
            if args.dds_grad_ratio > 0 and diffusion_logs:
                _g_dds = torch.autograd.grad(diffusion_loss + age_diffusion_loss, new_latents,
                                             retain_graph=True, allow_unused=True)[0]
                _g_tgt = torch.autograd.grad(args.counter_attr_weight * changed_loss, new_latents,
                                             retain_graph=True, allow_unused=True)[0]
                if _g_dds is not None and _g_tgt is not None and _g_dds.norm() > 0:
                    _tgt_norm = _g_tgt.norm().detach()
                    _mid_abs = mid_abs_idx.unique()
                    if args.dds_ratio_ema > 0:
                        _key = int(_mid_abs[0]) if _mid_abs.numel() == 1 else -1
                        _prev = dds_tgt_norm_ema.get(_key)
                        _tgt_norm = _tgt_norm if _prev is None else \
                            args.dds_ratio_ema * _prev + (1 - args.dds_ratio_ema) * _tgt_norm
                        dds_tgt_norm_ema[_key] = _tgt_norm
                    _dds_w = _age_dds_w_eff = (args.dds_grad_ratio * _tgt_norm
                                               / _g_dds.norm()).detach()
                    diffusion_logs['dds_adaptive_w'] = _dds_w
                    # Direction of DDS against the target loss on W+: ~1 repeats
                    # the teachers, ~0 is noise or unrelated, <0 fights them.
                    _cos = F.cosine_similarity(_g_dds.flatten(), _g_tgt.flatten(), dim=0).detach()
                    diffusion_logs['dds_tgt_cos'] = _cos
                    if _mid_abs.numel() == 1:
                        _a = int(_mid_abs)
                        diffusion_logs[f'dds_adaptive_w/attr_{_a}'] = _dds_w
                        diffusion_logs[f'dds_tgt_cos/attr_{_a}'] = _cos
                    if DDS_PROJECT:
                        _others = {'tgt': _g_tgt}
                        for _name, _l in (('id', id_weight * id_loss),
                                          ('pres', args.counter_attr_weight * args.preserve_attr_weight
                                           * preserve_loss)):
                            if _name in DDS_PROJECT and torch.is_tensor(_l) and _l.requires_grad:
                                _others[_name] = torch.autograd.grad(
                                    _l, new_latents, retain_graph=True, allow_unused=True)[0]
                        _g = (_dds_w * _g_dds).flatten(1)
                        for _name in DDS_PROJECT:
                            _o = _others.get(_name)
                            if _o is None:
                                continue
                            _o = _o.flatten(1)
                            _dot = (_g * _o).sum(1, keepdim=True)
                            _cut = _dot < 0
                            _g = _g - torch.where(_cut, _dot / _o.pow(2).sum(1, keepdim=True).clamp(min=1e-12),
                                                  torch.zeros_like(_dot)) * _o
                            diffusion_logs[f'dds_conflict_frac/{_name}'] = _cut.float().mean()
                            if _mid_abs.numel() == 1:
                                diffusion_logs[f'dds_conflict_frac/{_name}/attr_{int(_mid_abs)}'] = \
                                    _cut.float().mean()
                        # gradient of this term on new_latents is exactly the projected DDS gradient
                        dds_projected = (new_latents * _g.view_as(new_latents).detach()).sum()
                        _dds_w = _age_dds_w_eff = _zero.clone()

            # ── Attribute-conditional discriminator (--attr_disc_weight) ─────
            # Real: source reconstructions the teachers read confidently, with
            # their state for this step's attribute. Fake: the edits, with their
            # target state. One hinge D step here (its own optimizer and graph),
            # then the editor's hinge loss on the samples the teachers already
            # pass -- whether the attribute changed is the teachers' call.
            attr_disc_g_loss = _zero.clone()
            attr_disc_logs = {}
            if attr_disc is not None and src_recon is not None:
                _slot = mid_idx.long()
                _rr = (recon_all[:, attribute_index][batch_indices, mid_idx] if recon_all is not None
                       else src_attr).detach()
                _real_ok = (_rr > args.attr_disc_conf) | (_rr < 1 - args.attr_disc_conf)
                _c_real = 2 * _slot + (_rr > 0.5).long()
                _c_fake = 2 * _slot + (edit_end >= 0.5).long()
                _pass = torch.where(edit_end >= 0.5, edited_probs > 0.5, edited_probs < 0.5).detach()
                for _p in attr_disc.parameters():
                    _p.requires_grad_(True)
                for _ in range(max(1, args.attr_disc_d_steps)):
                    _d_fake = attr_disc(new_face_tensors.detach(), _c_fake)
                    _d_loss = F.relu(1 + _d_fake).mean()
                    if _real_ok.any():
                        _d_real = attr_disc(src_recon[_real_ok], _c_real[_real_ok])
                        _d_loss = _d_loss + F.relu(1 - _d_real).mean()
                        attr_disc_logs['attr_disc_real_acc'] = (_d_real > 0).float().mean().detach()
                    attr_disc_optim.zero_grad(set_to_none=True)
                    _d_loss.backward()
                    attr_disc_optim.step()
                for _p in attr_disc.parameters():
                    _p.requires_grad_(False)
                attr_disc_logs['attr_disc_d_loss'] = _d_loss.detach()
                attr_disc_logs['attr_disc_fake_acc'] = (_d_fake < 0).float().mean().detach()
                attr_disc_logs['attr_disc_pass_frac'] = _pass.float().mean()
                if local_step >= args.attr_disc_warmup and _pass.any():
                    attr_disc_g_loss = -attr_disc(new_face_tensors[_pass], _c_fake[_pass]).mean()
                attr_disc_logs['attr_disc_g_loss'] = attr_disc_g_loss.detach()

            loss = args.kd_loss_weight * kd_loss +\
                args.nll_loss_weight * log_p2 +\
                args.reg_loss_weight * reg_loss +\
                id_weight * id_loss +\
                args.counter_attr_weight * counter_attr_loss +\
                args.coupled_target_weight * coupled_loss +\
                args.lag_reg_weight * lag_reg_loss +\
                args.dir_gate_reg_weight * dir_gate_reg_loss +\
                _dds_w * diffusion_loss +\
                _age_dds_w_eff * age_diffusion_loss +\
                dds_projected +\
                args.clip_prompt_weight * clip_semantic_loss +\
                args.local_region_loss_weight * local_region_loss +\
                args.hair_gray_loss_weight * hair_gray_loss +\
                args.hair_extent_loss_weight * hair_extent_loss +\
                args.disc_realism_weight * disc_realism_loss +\
                args.attr_disc_weight * attr_disc_g_loss +\
                bank_prior_weight * loss_bank_prior +\
                transport_loss

            attr_scale_grad_norm = _zero.detach().clone()
            (loss / args.grad_accum_steps).backward()
            if (i + 1) % args.grad_accum_steps == 0:
                if attr_scales.attr_log_scales.grad is None:
                    attr_scale_grad_norm = _zero.detach().clone()
                else:
                    attr_scale_grad_norm = attr_scales.attr_log_scales.grad.detach().norm()
                if args.adaptive_layer_gate and (local_step < args.grad_accum_steps
                                                 or n_iter % 500 < len(args.attribute_index)):
                    grad = prior.layer_gate.head.weight.grad
                    if grad is None or not torch.isfinite(grad).all():
                        raise RuntimeError('G1 head has missing or non-finite gradients')
                    gains = layer_gains.detach().squeeze(-1)
                    gate_attr = args.attribute_index[n_iter % len(args.attribute_index)] if args.attribute_sampling == 'cycle' else 'mixed'
                    print(f'[G1] step={n_iter} attr={gate_attr} head_grad={grad.norm().item():.3e} '
                          f'mean={gains.mean().item():.5f} '
                          f'batch_std={gains.std(0, unbiased=False).mean().item():.5f} '
                          f'layer_std={gains.std(1, unbiased=False).mean().item():.5f}')
                torch.nn.utils.clip_grad_norm_(clip_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                if args.use_ema:
                    for live_module, ema_module, _name in ema_pairs:
                        update_ema(ema_module, live_module, args.ema_decay)
            
            
            _final_step = args.max_steps is not None and local_step == args.max_steps
            if n_iter % args.save_freq==0 or _final_step:
                if fixed_preview_batch is not None:
                    test_img, test_latent, test_pred, _ = fixed_preview_batch
                else:
                    try:
                        _tb = next(test_loader_iter)
                    except StopIteration:
                        test_loader_iter = iter(test_loader)
                        _tb = next(test_loader_iter)
                    test_img, test_latent, test_pred = _tb
                test_img = test_img.cuda()
                test_latent = test_latent.cuda()
                test_attributes = test_pred[:, attribute_index].cuda()
                # Preview in eval mode: in train mode the bank updated its
                # gate-usage EMA (and any BatchNorm its running stats) from the
                # preview batch. Modes are restored afterwards.
                _modes = [(m, m.training) for m in (prior, conditioner, direction_bank)
                          if m is not None]
                for _mod, _ in _modes:
                    _mod.eval()
                try:
                    with torch.no_grad():
                        test_cond, test_id_cond, test_attr_cond = conditioner.make_condition(
                            test_img, test_latent, id_criterion
                        )
                        test_mid_latent, _ = prior(test_latent, test_cond, torch.zeros(test_batch, 18, 1).to(test_latent))
                        grid_img = generate_test_image(
                            prior, G, test_id_cond, test_attr_cond, test_img, test_latent, test_attributes,
                            test_mid_latent, direction_bank=direction_bank,
                            preview_scale=args.preview_scale,
                            args=args,
                        )
                        logger.save_image(grid_img,n_iter,'test')
                finally:
                    for _mod, _was in _modes:
                        _mod.train(_was)
                logger.checkpoints(n_iter)
                if args.use_ema:
                    save_ema_checkpoints(logger.save_root, n_iter, ema_modules_for_save)

                if (args.save_best and best_metric_ema is not None
                        and n_iter >= args.best_min_step
                        and best_metric_ema > best_metric_seen):
                    best_metric_seen = best_metric_ema
                    save_best_checkpoints(
                        logger.save_root, n_iter, logger,
                        ema_modules_for_save if args.use_ema else None,
                        best_metric_ema, 'judge_celeb_acc_ema')
                    
            # AccCeleb monitor: same success rule as evaluate_sdflow.strict_success
            # (did the edited score cross 0.5), scored by the independent judge.
            # No gradient -- purely a readout.
            celeb_acc_log = {}
            if celeb_monitor is not None and _attr_step % args.celeba_judge_interval == 0:
                with torch.no_grad():
                    _src_c = celeb_monitor.scores(
                        F.interpolate(src_face_256, (256, 256)))[:, attribute_index]
                    _edit_c = celeb_monitor.scores(
                        F.interpolate(new_face_256, (256, 256)))[:, attribute_index]
                    _s = _src_c[batch_indices, mid_idx]
                    _e = _edit_c[batch_indices, mid_idx]
                    _ok = torch.where(_s > 0.5, _e < 0.5, _e > 0.5).float()
                    for _local in torch.unique(mid_idx):
                        _m = mid_idx == _local
                        _abs = int(args.attribute_index[int(_local.item())])
                        celeb_acc_log[f'judge_celeb_acc/attr_{_abs}'] = _ok[_m].mean()
                        # Also split by direction. The per-attribute mean hid a
                        # 58.7pp add/rm gap for a whole run; logging both halves
                        # makes that visible in wandb as it happens instead of
                        # only in the eval afterwards.
                        # rm/add by the JUDGE's own source reading, the same one
                        # _ok is scored against (was the teacher's).
                        for _rm in (False, True):
                            _md = _m & ((_s > 0.5) == _rm)
                            if _md.any():
                                celeb_acc_log[
                                    f'judge_celeb_acc/attr_{_abs}_{"rm" if _rm else "add"}'
                                ] = _ok[_md].mean()
                    celeb_acc_log['judge_celeb_acc_mean'] = _ok.mean()
                    _m = float(_ok.mean())
                    best_metric_ema = _m if best_metric_ema is None else (
                        args.best_metric_ema * best_metric_ema
                        + (1.0 - args.best_metric_ema) * _m)
                    celeb_acc_log['judge_celeb_acc_ema'] = torch.tensor(best_metric_ema)

            _row_stats = row_offset_stats(prior) if args.velocity_layer_embed else None
            _log_dict = {
                'loss_total': loss,
                'loss_kd': kd_loss,
                'loss_nll': log_p2,
                'loss_target': changed_loss,
                'loss_coupled': coupled_loss,
                'loss_leakage': preserve_loss,
                'loss_reg': reg_loss,
                'loss_id': id_loss,
                'id_cos_raw': id_cos_raw.mean(),
                'id_cos_used': id_cos_sim.detach().mean(),
                'id_weight': torch.tensor(id_weight),
                'reg_loss_global': reg_loss_global.mean(),
                'reg_loss_coarse': reg_loss_coarse.mean(),
                'reg_loss_fine': reg_loss_fine.mean(),
                'lag_orth': lag_orth,
                'lag_gate_smooth': lag_gate_smooth,
                'lag_gate_sparse': lag_gate_sparse,
                'edit_scale': train_scale.detach().mean(),
                'attr_scale_grad_norm': attr_scale_grad_norm,
                'final_delta_norm_pre_clip': final_delta_norm_pre_clip,
                'final_delta_norm': final_delta_norm,
                'final_delta_clip_factor': final_delta_clip_factor,
                'final_delta_max_norm': torch.tensor(args.final_delta_max_norm),
                'dir_bank_flow_delta_norm': dir_logs.get('dir_bank_flow_delta_norm', _zero.detach().clone()),
                'dir_bank_dir_delta_norm': dir_logs.get('dir_bank_dir_delta_norm', _zero.detach().clone()),
                'dir_bank_flow_share': dir_logs.get('dir_bank_flow_share', _zero.detach().clone()),
                'dir_bank_flow_bank_cos': dir_logs.get('dir_bank_flow_bank_cos', _zero.detach().clone()),
                'dir_bank_mix': dir_logs.get('dir_bank_mix', _zero.detach().clone()),
                'loss_bank_prior': loss_bank_prior.detach(),
                **{f'bank/{k}': v.mean() for k, v in bank_metrics.items()},
                'transport_kinetic': transport_kin.detach(),
                'transport_jacobian': transport_jac.detach(),
                'nfe_encode': torch.tensor(float(nfe_enc)),
                'nfe_decode': torch.tensor(float(nfe_dec)),
                'bank_prior_weight': torch.tensor(bank_prior_weight),
                'dir_bank_residual_norm': dir_logs.get('dir_bank_residual_norm', _zero.detach().clone()),
                'dir_bank_guided_delta_norm_pre_clip': dir_logs.get('dir_bank_guided_delta_norm_pre_clip', _zero.detach().clone()),
                'dir_bank_guided_delta_norm': dir_logs.get('dir_bank_guided_delta_norm', _zero.detach().clone()),
                'dir_bank_residual_scale': dir_logs.get('dir_bank_residual_scale', _zero.detach().clone()),
                'dir_gate_entropy': dir_logs.get('dir_gate_entropy', _zero.detach().clone()),
                'dir_gate_diversity_loss': dir_gate_diversity_loss,
                'dir_gate_sharpness_loss': dir_gate_sharpness_loss,
                'dir_gate_reg_loss': dir_gate_reg_loss,
                'lag_reg_loss': lag_reg_loss,
                'loss_diffusion_dds': diffusion_loss,
                'loss_age_diffusion_dds': age_diffusion_loss,
                'loss_clip_prompt':   clip_semantic_loss,
                'loss_local_region':  local_region_loss,
                'loss_local_region_head': local_region_head_loss,
                'loss_hair_gray':     hair_gray_loss,
                'loss_hair_extent':   hair_extent_loss,
                'loss_disc_realism':  disc_realism_loss,
                'dir_disagree_frac':  dir_disagree.mean(),
                'train_cr_frac':      train_cr_frac,
                **({} if _row_stats is None else {'row_gate_abs': _row_stats[0], 'row_bias_abs': _row_stats[1],
                                                  'row_spread': _row_stats[2]}),
                'train_verified_frac': train_verified_frac,
                'train_abstain_frac': train_abstain_frac,
                'target_out_of_range_frac': target_out_of_range,
                'clip_prompt_weight':  torch.tensor(args.clip_prompt_weight),
            }
            # Only what the CLIP loss measured this step: clip_directional_cos in
            # directional mode, clip_score_* in absolute mode, clip_direction_mean
            # in both. (They used to be logged as constant 0 in the other mode.)
            _log_dict.update(clip_logs)
            _log_dict.update(attr_disc_logs)
            # Sampler check, from the same dataset preds the sampler pools on:
            # with the sampler aligned, sampler_src_high_frac is exactly 0.5
            # on every step (half low, half high for the attribute being
            # edited); anything else means the batch was balanced for another
            # attribute. sampler_src_male_frac_young is logged on Young steps
            # only (averaging it over every step would mix in Glasses/Male
            # batches) and should sit at 0.5 under --age_gender_balance.
            with torch.no_grad():
                _edited_scores = attributes[batch_indices, mid_idx]
                _log_dict['sampler_src_high_frac'] = (_edited_scores >= 0.5).float().mean()
                if 20 in args.attribute_index and 39 in args.attribute_index:
                    _young_steps = mid_idx == args.attribute_index.index(39)
                    if _young_steps.any():
                        _log_dict['sampler_src_male_frac_young'] = (
                            pred[_young_steps, 20] >= 0.5).float().mean()
            current_attr_scales = attr_scales.current_scales()
            for _i, _attr_abs_idx in enumerate(args.attribute_index):
                _log_dict[f'attr_scale/attr_{_attr_abs_idx}'] = current_attr_scales[_i]
            if direction_bank is not None:
                current_residual_scales = direction_bank.current_residual_scale().detach()
                for _i, _attr_abs_idx in enumerate(args.attribute_index):
                    _log_dict[f'residual_scale/attr_{_attr_abs_idx}'] = current_residual_scales[_i]
                _cos_per_attr = dir_logs.get('dir_bank_flow_bank_cos_per_attr')
                if _cos_per_attr is not None:
                    for _i, _attr_abs_idx in enumerate(args.attribute_index):
                        if not torch.isnan(_cos_per_attr[_i]):
                            _log_dict[f'flow_bank_cos_ema/attr_{_attr_abs_idx}'] = _cos_per_attr[_i]
                _gate_entropy_per_attr = dir_logs.get('dir_gate_entropy_per_attr')
                if _gate_entropy_per_attr is not None:
                    for _i, _attr_abs_idx in enumerate(args.attribute_index):
                        _log_dict[f'dir_gate_entropy_ema/attr_{_attr_abs_idx}'] = _gate_entropy_per_attr[_i]
            current_reg_weights = reg_loss_weights.current_weights()
            for _i, _attr_abs_idx in enumerate(args.attribute_index):
                _log_dict[f'reg_weight_global/attr_{_attr_abs_idx}'] = current_reg_weights[_i, 0]
                _log_dict[f'reg_weight_coarse/attr_{_attr_abs_idx}'] = current_reg_weights[_i, 1]
                _log_dict[f'reg_weight_fine/attr_{_attr_abs_idx}'] = current_reg_weights[_i, 2]
            for _k, _v in diffusion_logs.items():
                _log_dict[_k] = _v
            for _k, _v in celeb_acc_log.items():
                _log_dict[_k] = _v
            logger.msg(_log_dict, n_iter)
            
