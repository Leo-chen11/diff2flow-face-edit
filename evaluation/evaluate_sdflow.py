"""
SDFlow Evaluation Script (v2 — independent judges)

Fixes over v1:
  1. Independent judges. The training-time attribute teacher (r34 classifier)
     and training-time ArcFace are still reported, but only as *reference*
     columns. The headline metrics come from models never used in training:
       - Attribute:  CLIP zero-shot judge (default ViT-L/14, different from the
         ViT-B/32 used by --use_clip_prompt_loss / clip conditioner), or an
         optional second classifier checkpoint via --independent_attr_weights.
       - Identity:   facenet-pytorch InceptionResnetV1 (VGGFace2), different
         from the insightface ArcFace used by id_loss during training.
  2. Strict success definition: the edited score must cross the 0.5 decision
     boundary (optionally with --success_margin), instead of merely moving
     0.05 in the right direction. The old lenient accuracy is still logged
     as acc_lenient for comparison with previous runs.
  3. --bypass_glasses_direction_bank now defaults to False, so all attributes
     are evaluated through the SAME pipeline. Pass the flag explicitly if you
     want the old behavior.
  4. Perceptual quality: LPIPS between the source reconstruction and the
     edited image, plus an "inversion gap" reference (real image vs e4e
     reconstruction, both LPIPS and independent-ID) so you can see how much
     of the quality ceiling is eaten by inversion before any editing happens.
     Optional FID via --compute_fid (needs torchmetrics + torch-fidelity).

Optional extra dependencies (script degrades gracefully without them):
  pip install lpips facenet-pytorch
  pip install git+https://github.com/openai/CLIP.git
  pip install torchmetrics torch-fidelity        # only for --compute_fid

Usage:
  python evaluation/evaluate_sdflow.py \
      --checkpoint_dir ./output/SDFlow/v13_stratified_k4 \
      --step 20000 \
      --num_samples 500 \
      --eval_scales 0.80 0.85 0.90 0.95
"""

import argparse
import os
import sys
import json
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'models', 'stylegan2'))
sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils import data
from tqdm import tqdm
import numpy as np
from collections import defaultdict

from common.attr_tables import (CELEBA_ALL_ATTRS, DEFAULT_SOFT_TARGET, PRESERVE40_ALLOW,
                                SOFT_TARGET_TABLE, bank_num_k)
from common.id_loss import IDLoss
from common.ops import load_network
from common.version import code_version
from models.dataset import SDFlowDataset
from models.flows.flow import cnf, state_has_layer_embed
from models.layer_gate import gate_delta, prepare_gate
from models.attribute_estimator import AttributeClassifier
from models.conditioner import IdentityAttributeConditioner
from models.stylegan2.model import Generator


ATTR_NAMES = {15: 'Eyeglasses', 20: 'Male', 24: 'No_Beard', 31: 'Smiling',
              33: 'Wavy_Hair', 39: 'Young'}

# Every CelebA attribute gets a readable name (e.g. Bangs, not attr5).
for _i, _n in enumerate(CELEBA_ALL_ATTRS):
    ATTR_NAMES.setdefault(_i, _n)


# ---------------------------------------------------------------------------
# Independent judges (never used as training losses)
# ---------------------------------------------------------------------------

def parse_clip_calibration(spec):
    """Parse '--clip_calibration 24:0.42:0.15,33:0.60:0.20' into
    {24: (0.42, 0.15), 33: (0.60, 0.20)}. Returns {} for None/empty."""
    if not spec:
        return {}
    out = {}
    for chunk in spec.split(','):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.split(':')
        if len(parts) != 3:
            raise ValueError(
                f"--clip_calibration entry {chunk!r} must be 'attr_idx:thresh:sharpness'")
        idx, thresh, sharp = parts
        out[int(idx)] = (float(thresh), float(sharp))
    return out


class CLIPAttributeJudge(nn.Module):
    """Zero-shot CLIP attribute scorer, independent from the training teacher.

    Deliberately uses prompt wording different from models/clip_prompt_loss.py
    and (by default) a different CLIP architecture, to reduce judge/teacher
    overlap when the run was trained with --use_clip_prompt_loss.
    """

    # (positive = "attribute present" in CelebA polarity, negative)
    PROMPTS = {
        5: ("a headshot of a person with bangs covering the forehead",
            "a headshot of a person with no bangs and a visible forehead"),
        15: ("a headshot of a person who is wearing glasses",
             "a headshot of a person who is not wearing glasses"),
        20: ("a headshot of a man",
             "a headshot of a woman"),
        24: ("a headshot of a clean-shaven person with no beard",
             "a headshot of a person with a full beard"),
        31: ("a headshot of a smiling person",
             "a headshot of a person with a neutral expression"),
        33: ("a headshot of a person with wavy hair",
             "a headshot of a person with straight hair"),
        39: ("a headshot of a young adult",
             "a headshot of an elderly senior person"),
    }
    DEFAULT_PROMPTS = ("a headshot of a person",
                       "a headshot of a person")

    def __init__(self, attribute_index, model_name='ViT-L/14', device='cuda', calibration=None):
        """
        calibration: optional {attr_idx: (thresh, sharpness)}. The raw
            softmax(pos vs neg) score is remapped through
            sigmoid((raw - thresh) / sharpness) so the *recalibrated* score's
            0.5 boundary lines up with the attribute's real visual decision
            boundary, instead of assuming CLIP's raw pos/neg tie point (0.5
            on the un-remapped score) is already correct. Mirrors how
            GlassesParserJudge calibrates its own area_thresh/sharpness.
            Attributes not in the dict pass through unchanged
            (thresh=0.5, sharpness->0 i.e. identity).
        """
        super().__init__()
        import clip  # raises ImportError -> caller decides how to degrade
        self.model, _ = clip.load(model_name, device=device, jit=False)
        self.model = self.model.float().eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.attribute_index = [int(i) for i in attribute_index]
        self.calibration = {int(k): (float(v[0]), float(v[1]))
                             for k, v in (calibration or {}).items()}

        with torch.no_grad():
            text_feats = []
            for idx in self.attribute_index:
                pos, neg = self.PROMPTS.get(idx, self.DEFAULT_PROMPTS)
                tokens = clip.tokenize([pos, neg]).to(device)
                feats = self.model.encode_text(tokens).float()
                text_feats.append(F.normalize(feats, dim=-1))
            # (A, 2, D)
            self.register_buffer('text_feats', torch.stack(text_feats, dim=0))

    @torch.no_grad()
    def _image_feat(self, images):
        x = (images + 1.0) * 0.5
        x = F.interpolate(x, (224, 224), mode='bicubic', align_corners=False)
        mean = x.new_tensor((0.48145466, 0.4578275, 0.40821073)).view(1, 3, 1, 1)
        std = x.new_tensor((0.26862954, 0.26130258, 0.27577711)).view(1, 3, 1, 1)
        x = (x - mean) / std
        return F.normalize(self.model.encode_image(x).float(), dim=-1)  # (B, D)

    @torch.no_grad()
    def target_similarity(self, images, local_idx, add):
        """Raw cosine similarity (not x100) between each image and the prompt of the
        TARGET state of attribute number `local_idx` (its position in the list this
        judge was built with): the 'present' prompt where `add` (bool, (B,)) is True,
        else the 'absent' prompt. The CLIP score of papers' SSIM/FID/LPIPS/CLIP tables;
        read it as a change from the unedited face, since the raw value is narrow."""
        t = self.text_feats[local_idx]                                   # (2, D)
        target = torch.where(add.view(-1, 1), t[0], t[1])
        return (self._image_feat(images) * target).sum(-1)

    @torch.no_grad()
    def scores(self, images):
        """images: [-1, 1] tensor (B, 3, H, W) -> (B, A) prob attribute present."""
        img_feat = self._image_feat(images)
        # (B, A, 2) similarity to pos/neg prompt of each attribute
        logits = 100.0 * torch.einsum('bd,akd->bak', img_feat, self.text_feats)
        raw = torch.softmax(logits, dim=-1)[:, :, 0]   # (B, A)
        if not self.calibration:
            return raw
        out = raw.clone()
        for a, idx in enumerate(self.attribute_index):
            if idx not in self.calibration:
                continue
            thresh, sharpness = self.calibration[idx]
            out[:, a] = torch.sigmoid((raw[:, a] - thresh) / max(sharpness, 1e-4))
        return out


class CelebAAttrClassifierJudge(nn.Module):
    """Independent supervised CelebA-40-attribute classifier (ResNet18 +
    MLP head, trained with BCE loss directly on CelebA labels), used as a
    generic replacement for CLIPAttributeJudge that doesn't need a
    per-attribute prompt or a hand-tuned decision threshold.

    Unlike CLIP zero-shot (a raw pos/neg similarity with no guarantee that
    0.5 means anything), this network's sigmoid output is directly trained
    to cross 0.5 at "attribute present" by construction, so it generalizes
    to new attributes without the prompt-wording / threshold-calibration
    fights CLIP required for glasses (thin frames) and beard (only
    recognized "full beard", missing stubble/partial growth).

    Architecture and CelebA-order output match
    https://github.com/Hawaii0821/FaceAttr-Analysis (ResNet18 backbone,
    512->512->128->40 MLP head, sigmoid). Weights are a different
    architecture/training run than this project's r34 training teacher, so
    it stays a genuinely independent judge.
    """

    def __init__(self, weights_path, device='cuda'):
        super().__init__()
        from torchvision import models as tv_models

        backbone = tv_models.resnet18(weights=None)
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
        self.classifier = nn.Sequential(
            nn.Linear(512, 512), nn.ReLU(True), nn.Dropout(p=0.5),
            nn.Linear(512, 128), nn.ReLU(True), nn.Dropout(p=0.5),
            nn.Linear(128, len(CELEBA_ALL_ATTRS)),
        )
        self.sigmoid = nn.Sigmoid()

        # Re-key the upstream checkpoint's featureExtractor.model.* /
        # featureClassfier.fc.* names onto this module's names.
        raw = torch.load(weights_path, map_location='cpu')
        state = raw.get('state_dict', raw) if isinstance(raw, dict) else raw
        state = {k[len('module.'):] if k.startswith('module.') else k: v
                 for k, v in state.items()}
        remapped = {}
        for k, v in state.items():
            if k.startswith('featureExtractor.model.'):
                remapped['feature_extractor.' + k[len('featureExtractor.model.'):]] = v
            elif k.startswith('featureClassfier.fc.'):
                remapped['classifier.' + k[len('featureClassfier.fc.'):]] = v
        missing, unexpected = self.load_state_dict(remapped, strict=False)
        print(f'[Judge] CelebAAttrClassifierJudge loaded {weights_path}: '
              f'{len(missing)} missing, {len(unexpected)} unexpected keys'
              + ('' if not missing else f' (missing e.g. {missing[:3]})'))

        self.to(device).eval()
        for p in self.parameters():
            p.requires_grad_(False)

        self.register_buffer(
            'mean', torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer(
            'std', torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    @torch.no_grad()
    def scores(self, images):
        """images: [-1, 1] tensor (B, 3, H, W) -> (B, 40) prob attribute
        present, in official CelebA column order (index directly with the
        project's own attribute indices, e.g. [:, 15] for Eyeglasses)."""
        x = (images + 1.0) * 0.5
        x = F.interpolate(x, (224, 224), mode='bilinear', align_corners=False)
        x = (x - self.mean) / self.std
        feat = self.feature_extractor(x)
        feat = feat.view(feat.size(0), -1)
        return self.sigmoid(self.classifier(feat))


class GlassesParserJudge(nn.Module):
    """Purpose-built eyeglasses detector using the BiSeNet face parser's
    dedicated glasses class (label 6), to REPLACE CLIP zero-shot scoring for
    eyeglasses.

    WHY: a visual audit (scripts/dump_glasses_failures.py) showed the CLIP
    zero-shot judge scores genuine THIN / rimless eyeglasses around 0.4 --
    just under a 0.5 threshold -- so ~44% of glasses-add edits that VISIBLY
    had glasses were counted as failures. CLIP zero-shot is weak on thin,
    high-frequency structures like eyeglass frames. BiSeNet has a dedicated
    'eyeglasses' segmentation class and detects the frames at the pixel level,
    which matches the eye far better than a text-prompt similarity. The
    presence score is a smooth function of the glasses-pixel AREA fraction,
    crossing 0.5 at --glasses_area_thresh, so it plugs into the same
    strict_success / add-rm-split machinery as every other judge.

    INDEPENDENCE: BiSeNet segmentation is a different model and task from both
    the r34 attribute teacher and the facenet/ArcFace id judge, so it is an
    independent glasses judge -- UNLESS the run trained with
    --local_region_loss_weight > 0 (which uses this same parser). v16 trained
    with it at 0, so it is independent there; note the caveat for runs that
    used the locality loss.

    CALIBRATION: after changing --glasses_area_thresh, re-run the dumper to
    confirm the new successes really have glasses and the new failures really
    do not. This is calibration grounded in the image audit, not number
    inflation.
    """
    GLASSES_CLASS = 6

    def __init__(self, weights_path, device='cuda', area_thresh=0.0010, sharpness=0.5,
                 min_component_frac=0.00015):
        super().__init__()
        from common.face_parser import FaceParser
        self.parser = FaceParser(weights_path=weights_path).to(device).eval()
        for p in self.parser.parameters():
            p.requires_grad_(False)
        self.area_thresh = float(area_thresh)
        self.sharpness = float(sharpness)
        # Drop connected components smaller than this fraction of the 512x512
        # mask before summing the glasses area. WHY: with the raw whole-mask
        # area fraction, denom = sharpness*area_thresh ~= 5e-4, so a dozen
        # stray pixels BiSeNet mislabels as class 6 (reflections, hair strands,
        # a compression artifact near the eye) alone saturate the sigmoid to
        # ~1.0 -- the score reads "confidently has glasses" even when nothing
        # glasses-shaped was ever drawn, which is exactly the "score is fake"
        # failure mode reported from visually auditing high-scoring samples.
        # A real frame (even thin/rimless) forms a connected blob far larger
        # than sensor noise, so filtering by component size removes the noise
        # without needing to blunt area_thresh/sharpness (which would also
        # suppress genuine thin-frame detections).
        self.min_component_px = max(1, int(round(min_component_frac * 512 * 512)))

    @torch.no_grad()
    def glasses_prob(self, images):
        """images: [-1,1] (B,3,H,W) -> (B,) probability eyeglasses are present."""
        import cv2
        inp = F.interpolate(images, 512, mode='bilinear', align_corners=False)
        inp = (inp * 0.5 + 0.5 - self.parser.mean) / self.parser.std
        seg = self.parser.net(inp).argmax(dim=1)                     # (B,512,512)
        glasses_mask = (seg == self.GLASSES_CLASS)

        fracs = []
        for b in range(glasses_mask.size(0)):
            m = glasses_mask[b].byte().cpu().numpy()
            if m.sum() == 0:
                fracs.append(0.0)
                continue
            num, _labels, stats, _cent = cv2.connectedComponentsWithStats(m, connectivity=8)
            areas = stats[1:, cv2.CC_STAT_AREA]   # component 0 is background
            kept = areas[areas >= self.min_component_px].sum() if num > 1 else 0
            fracs.append(float(kept) / (512 * 512))
        frac = glasses_mask.new_tensor(fracs, dtype=torch.float32)   # (B,) filtered area fraction

        denom = self.sharpness * self.area_thresh + 1e-8
        return torch.sigmoid((frac - self.area_thresh) / denom)      # 0.5 at frac==thresh


class IndependentIDJudge(nn.Module):
    """FaceNet (InceptionResnetV1) identity embedder.

    NOTE ON INDEPENDENCE: common/id_loss.py tries insightface ArcFace first,
    but common/nn/insightface.py does not exist in this repo, so IDLoss
    ALWAYS falls back to facenet-pytorch (InceptionResnetV1, vggface2
    weights) on every machine -- id_arc is never actually ArcFace here.
    To keep this judge from being a literal duplicate of the training-time
    identity loss (same architecture AND same weights AND same training
    set), default to the 'casia-webface' pretrained weights instead of
    'vggface2': same architecture as the training-time fallback, but a
    different training dataset, so embeddings are not identical. This is
    a partial-independence compromise, not true architectural independence
    (that would need a real ArcFace/insightface install) -- chosen because
    it keeps the batched-GPU-tensor extract() interface eval relies on,
    instead of switching to a CPU/PIL-based library like deepface that
    would require rewriting the calling convention and be much slower
    over 500 samples x multiple scales x multiple attributes.
    """

    def __init__(self, device='cuda', pretrained='casia-webface'):
        super().__init__()
        from facenet_pytorch import InceptionResnetV1  # ImportError handled by caller
        self.net = InceptionResnetV1(pretrained=pretrained).to(device).eval()
        self.pretrained = pretrained
        for p in self.net.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def extract(self, x):
        """x: [-1, 1] tensor. Same center-face crop convention as IDLoss."""
        w = x.size(-1)
        scale = lambda v: int(v * w / 256)
        crop_h, x1, x2 = scale(188), scale(35), scale(32)
        x = x[:, :, x1:x1 + crop_h, x2:x2 + crop_h]
        x = F.interpolate(x, size=160, mode='bilinear', align_corners=False)
        return F.normalize(self.net(x), dim=1)


def build_optional_judges(args, attribute_index, id_criterion):
    """Instantiate independent judges; degrade gracefully with clear warnings."""
    device = 'cuda'
    clip_judge, indep_id, lpips_fn, indep_teacher, glasses_parser, celeb_judge = \
        None, None, None, None, None, None

    try:
        clip_calibration = parse_clip_calibration(getattr(args, 'clip_calibration', None))
        clip_judge = CLIPAttributeJudge(attribute_index, args.clip_judge_model, device,
                                         calibration=clip_calibration)
        print(f'[Judge] CLIP attribute judge: {args.clip_judge_model}')
        if clip_calibration:
            print(f'[Judge] CLIP score recalibration active: {clip_calibration}')
    except ImportError:
        print('[WARN] OpenAI CLIP not installed -> no independent attribute judge. '
              'pip install git+https://github.com/openai/CLIP.git')

    try:
        indep_id = IndependentIDJudge(device, pretrained=args.id_indep_pretrained)
        # If the training IDLoss itself fell back to facenet (input_size 160),
        # this judge shares the SAME architecture as id_arc -- say so loudly
        # instead of silently reporting a number that looks independent.
        if getattr(id_criterion, 'input_size', 112) == 160:
            same_weights = (args.id_indep_pretrained == 'vggface2')
            if same_weights:
                print('[WARN] Training IDLoss is ALSO facenet/vggface2 (insightface '
                      'unavailable) and id_indep uses the SAME weights -- id_indep is '
                      'a literal duplicate of id_arc, not independent at all.')
            else:
                print(f'[WARN] Training IDLoss is ALSO facenet (insightface unavailable). '
                      f'id_indep uses facenet/{args.id_indep_pretrained} (different training '
                      f'set) so it is PARTIALLY independent -- same architecture as id_arc, '
                      f'different weights. Not a substitute for a true architectural '
                      f'independent judge (e.g. real ArcFace/insightface).')
        else:
            print(f'[Judge] Independent ID judge: facenet InceptionResnetV1 '
                  f'({args.id_indep_pretrained}) -- architecturally independent from '
                  f'training id_arc (insightface ArcFace).')
    except ImportError:
        print('[WARN] facenet-pytorch not installed -> no independent ID metric. '
              'pip install facenet-pytorch')

    try:
        import lpips
        lpips_fn = lpips.LPIPS(net='alex').to(device).eval()
        for p in lpips_fn.parameters():
            p.requires_grad_(False)
        print('[Judge] LPIPS (alex) enabled')
    except ImportError:
        print('[WARN] lpips not installed -> no perceptual metric. pip install lpips')

    if args.independent_attr_weights:
        indep_teacher = AttributeClassifier(backbone=args.independent_attr_backbone)
        indep_teacher.load_state_dict(load_network(args.independent_attr_weights))
        indep_teacher.to(device).eval()
        for p in indep_teacher.parameters():
            p.requires_grad_(False)
        print(f'[Judge] Independent classifier: {args.independent_attr_weights}')

    if getattr(args, 'glasses_judge', 'clip') == 'parser' \
            and 15 in [int(i) for i in attribute_index]:
        try:
            glasses_parser = GlassesParserJudge(
                args.face_parser_weights, device,
                area_thresh=args.glasses_area_thresh,
                sharpness=args.glasses_area_sharpness,
                min_component_frac=getattr(args, 'glasses_min_component_frac', 0.00015),
            )
            print(f'[Judge] Eyeglasses scored by BiSeNet parser (class 6, '
                  f'area_thresh={args.glasses_area_thresh}) -- REPLACES CLIP for '
                  f'glasses only. CLIP zero-shot under-detects thin frames; the '
                  f'AccCLIP glasses cell is now parser-scored (label it as such).')
        except (FileNotFoundError, RuntimeError) as exc:
            print(f'[WARN] --glasses_judge parser requested but face parser '
                  f'unavailable ({exc}); falling back to CLIP for glasses.')

    if getattr(args, 'celeba_attr_judge_weights', None):
        try:
            celeb_judge = CelebAAttrClassifierJudge(args.celeba_attr_judge_weights, device)
            print('[Judge] CelebAAttrClassifierJudge active -- independent supervised '
                  '40-attribute classifier, generalizes to any attribute without '
                  'per-attribute prompt/threshold tuning.')
        except (FileNotFoundError, RuntimeError) as exc:
            print(f'[WARN] --celeba_attr_judge_weights given but failed to load ({exc}); '
                  f'continuing without it.')

    return clip_judge, indep_id, lpips_fn, indep_teacher, glasses_parser, celeb_judge


def build_fid(args):
    if not args.compute_fid:
        return None
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        fid = FrechetInceptionDistance(feature=2048, normalize=True).cuda()
        print('[Judge] FID enabled (source recon = real set, edited = fake set)')
        return fid
    except ImportError:
        print('[WARN] --compute_fid requires torchmetrics + torch-fidelity; skipping FID.')
        return None


# ---------------------------------------------------------------------------
# Run-config auto-load
# ---------------------------------------------------------------------------

# Model-structure keys that MUST match training; anything here silently loaded
# wrong under strict=False used to produce plausible-looking garbage metrics.
RUN_CONFIG_KEYS = [
    'adaptive_layer_gate',
    'attribute_index', 'flow_modules', 'num_blocks', 'velocity_field',
    'lag_gate_hidden_dim', 'lag_gate_init_bias', 'id_cond_dim', 'id_cond_scale',
    'attr_backbone', 'conditioner_backbone', 'clip_model', 'fused_hidden_dim',
    'img_size', 'direction_residual_scale', 'direction_bank_path',
    'use_attr_lora', 'attr_lora_rank', 'signed_magnitude_input',
    'magnitude_latent_cond',
    'age_gate_by_strata', 'residual_scale_cap', 'bank_dir_layers', 'gate_uniform_attrs',
    # training's caps on the edit (the eval applies them as training did;
    # --no_train_caps turns them off to reproduce numbers from before)
    'residual_max_norm', 'direction_guided_delta_max_norm', 'final_delta_max_norm',
    # how the bank combines with the flow (--bank_mode) and anneal's schedule
    'bank_mode', 'bank_mix_start', 'bank_mix_end', 'bank_anneal_start_step', 'bank_anneal_steps',
    # what the conditioner reads the attributes off (train --conditioner_input)
    'conditioner_input',
]

# Old eval flag names -> the training name they now share (apply_run_config
# treats either spelling on the command line as explicit).
_FLAG_ALIASES = {'guided_delta_max_norm': 'direction_guided_delta_max_norm'}


def apply_run_config(args):
    """If the run saved a config.json (train_sdflow.py writes one), use it as
    the source of truth for model-structure flags. CLI flags you pass
    explicitly still win; --ignore_run_config disables the whole mechanism."""
    global CKPT_SUBDIR
    CKPT_SUBDIR = 'save_models_ema' if getattr(args, 'ema_weights', False) else 'save_models'
    if CKPT_SUBDIR != 'save_models':
        print(f'[RunConfig] loading the EMA weights: {os.path.join(args.checkpoint_dir, CKPT_SUBDIR)}')
    cfg_path = os.path.join(args.checkpoint_dir, 'config.json')
    if getattr(args, 'ignore_run_config', False):
        return args
    if not os.path.exists(cfg_path):
        print(f'[RunConfig] no config.json in {args.checkpoint_dir} — falling back to CLI '
              f'flags. Make sure they match training exactly (strict-load checks below '
              f'will catch structural mismatches, but not value-only ones like '
              f'lag_gate_init_bias).')
        return args
    with open(cfg_path) as f:
        cfg = json.load(f)
    # Only RUN_CONFIG_KEYS are read below; any other key in an old config.json
    # (flags training no longer has) is ignored.
    if cfg.get('content_bank_path') or cfg.get('content_film'):
        raise SystemExit(f'{args.checkpoint_dir} was trained with content conditioning '
                         f'(--content_bank_path), which this code no longer has; evaluate it '
                         f'with a checkout from before content conditioning was removed.')
    check_removed_mechanisms(args.checkpoint_dir, cfg)
    explicit = set()
    for tok in sys.argv[1:]:
        if tok.startswith('--'):
            name = tok.split('=')[0].lstrip('-').replace('-', '_')
            explicit.add(_FLAG_ALIASES.get(name, name))
    for key in RUN_CONFIG_KEYS:
        if key not in cfg or key in explicit:
            continue
        old = getattr(args, key, None)
        new = cfg[key]
        if old != new:
            print(f'[RunConfig] {key}: {old} -> {new} (from config.json)')
            setattr(args, key, new)
    return args


def check_removed_mechanisms(checkpoint_dir, cfg=None, step=None):
    """Refuse to evaluate a run that depends on a mechanism this branch no
    longer has, instead of silently evaluating a different model.

    ControlNet-style feature injection (train --use_controlnet_injection, the
    control_encoder checkpoint) was removed: an old ControlNet run evaluated
    here would render the W+ edit alone, never what it was trained to do.
    Detected from config.json and, so --ignore_run_config / a missing
    config.json cannot hide it, from a control_encoder checkpoint file."""
    if cfg is not None and cfg.get('use_controlnet_injection'):
        raise SystemExit(f'{checkpoint_dir} was trained with ControlNet feature injection '
                         f'(use_controlnet_injection: true in config.json). ControlNet support '
                         f'was removed in this branch; evaluate it with a checkout from before '
                         f'ControlNet was removed.')
    if step is not None and os.path.exists(_ckpt_path(checkpoint_dir, 'control_encoder', step)):
        raise SystemExit(f'{checkpoint_dir} has a control_encoder checkpoint at step {step} (a '
                         f'ControlNet run). ControlNet support was removed in this branch; '
                         f'evaluate it with a checkout from before ControlNet was removed.')


def _check_load(result, name):
    """strict=False load, but missing keys are a hard error: they mean the eval
    model structure does not match the checkpoint and every metric would be
    garbage. Unexpected keys (extra buffers from newer training code) only warn."""
    if result.missing_keys:
        raise RuntimeError(
            f'{name} checkpoint does not match the eval model structure. '
            f'Missing keys: {result.missing_keys[:8]} ... '
            f'Fix the model-structure flags (or rely on config.json auto-load).'
        )
    if result.unexpected_keys:
        print(f'[WARN] {name} unexpected keys (ignored): {result.unexpected_keys[:8]}')


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

CKPT_SUBDIR = 'save_models'      # --ema_weights: 'save_models_ema' (training's EMA shadow weights)


def apply_ode_args(flow, args, name='flow'):
    """--ode_solver / --ode_tol / --ode_steps / --fast_edit on a loaded flow (models.flows.flow.
    configure_inference). Without any of them the flow solves as trained."""
    solver, tol, steps = getattr(args, 'ode_solver', None), getattr(args, 'ode_tol', None), getattr(args, 'ode_steps', None)
    fast = bool(getattr(args, 'fast_edit', False))
    if solver is None and tol is None and steps is None and not fast:
        return
    from models.flows.flow import configure_inference
    print(f'[ODE] {name}: ' + configure_inference(flow, solver=solver, tol=tol, steps=steps, skip_divergence=fast))


def _ckpt_path(checkpoint_dir, module_name, step):
    """Return path like save_models/prior-0017000 (no .pth extension)."""
    return os.path.join(checkpoint_dir, CKPT_SUBDIR,
                        f'{module_name}-{str(step).zfill(7)}')


def _latest_step(checkpoint_dir, module_name='prior'):
    """Auto-detect the highest saved step for a given module."""
    d = os.path.join(checkpoint_dir, 'save_models')
    if not os.path.isdir(d):
        return None
    steps = []
    for f in os.listdir(d):
        if f.startswith(f'{module_name}-'):
            try:
                steps.append(int(f.split('-')[1]))
            except ValueError:
                pass
    return max(steps) if steps else None


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_models(args):
    global _EDIT_TARGET_MODE
    _EDIT_TARGET_MODE = getattr(args, 'edit_target', None) or 'mirror'
    global _FINAL_DELTA_MAX_NORM
    check_removed_mechanisms(args.checkpoint_dir, step=getattr(args, 'step', None))
    set_edit_gain(getattr(args, 'edit_gain', None) or 1.0)
    caps = train_caps(args)
    _FINAL_DELTA_MAX_NORM = caps['final']
    print(f'[Caps] residual max norm {caps["residual"]}, guided delta max norm {caps["guided"]}, '
          f'final delta max norm {caps["final"]}'
          + (' (--no_train_caps: training caps off)' if getattr(args, 'no_train_caps', False)
             else ' (as in training)'))
    set_preserve_boundaries(getattr(args, 'preserve_boundaries', None),
                            getattr(args, 'preserve_strength', 1.0),
                            getattr(args, 'preserve_min_auc', 0.8))
    set_id_project(getattr(args, 'id_project_gamma', 0.0), getattr(args, 'id_project_steps', 1),
                   getattr(args, 'id_project_chunk', 4), getattr(args, 'id_project_one_sided', True))
    if _EDIT_TARGET_MODE != 'mirror':
        print(f'[EditTarget] {_EDIT_TARGET_MODE}: edits aim at the training targets '
              f'(0.2/0.8, Eyeglasses 0.1/0.9) -- not comparable with mirror-mode numbers.')
    global _LEARNED_SCALE, _CLAMP_TARGET
    _CLAMP_TARGET = bool(getattr(args, 'clamp_edit_target', False))
    _LEARNED_SCALE = {}
    if getattr(args, 'scale_by_learned', False):
        if _EDIT_TARGET_MODE != 'train':
            raise SystemExit('--scale_by_learned needs --edit_target train: the learned strengths '
                             'are strengths of the training rule, not of mirror')
        _LEARNED_SCALE = load_learned_scales(args.checkpoint_dir, args.step, args.attribute_index)
        print('[EditTarget] scale x learned strength: '
              + ', '.join(f'{a}:{v:.3f}' for a, v in _LEARNED_SCALE.items()))
    device = 'cuda'
    attribute_index = torch.tensor(args.attribute_index, dtype=torch.long)
    num_attrs = len(args.attribute_index)
    condition_dim = args.id_cond_dim + num_attrs

    # ── Flow ──────────────────────────────────────────────────────────────
    prior_ckpt = _ckpt_path(args.checkpoint_dir, 'prior', args.step)
    _prior_state = load_network(prior_ckpt)
    prior = cnf(
        512, args.flow_modules, condition_dim, args.num_blocks,
        velocity_field=args.velocity_field, num_layers=18,
        gate_hidden_dim=args.lag_gate_hidden_dim,
        gate_init_bias=args.lag_gate_init_bias,
        attr_context_dim=num_attrs,
        train_T=False,
        layer_embed=state_has_layer_embed(_prior_state),     # --velocity_layer_embed runs
    ).to(device).eval()

    prepare_gate(prior, _prior_state, num_attrs, getattr(args, 'adaptive_layer_gate', None),
                 args.direction_bank_path)
    if hasattr(prior, 'layer_gate'):
        # Full ODE solves draw Hutchinson noise. Repeat the same evaluation
        # with the same seed, batch order and solver (including B0 defaults).
        torch.manual_seed(1)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        print('[G1] adaptive layer gate enabled for editing (evaluation seed 1)')
    print(f'Loading prior  ← {prior_ckpt}')
    _check_load(prior.load_state_dict(_prior_state, strict=False), 'prior')
    apply_ode_args(prior, args, 'prior')

    # ── Conditioner ───────────────────────────────────────────────────────
    conditioner = IdentityAttributeConditioner(
        attr_dim=num_attrs,
        id_dim=args.id_cond_dim,
        id_scale=args.id_cond_scale,
        attr_backbone=args.attr_backbone,
        conditioner_backbone=args.conditioner_backbone,
        clip_model=args.clip_model,
        fused_hidden_dim=args.fused_hidden_dim,
    ).to(device).eval()

    cond_ckpt = _ckpt_path(args.checkpoint_dir, 'conditioner', args.step)
    print(f'Loading cond   ← {cond_ckpt}')
    _check_load(conditioner.load_state_dict(load_network(cond_ckpt), strict=False),
                'conditioner')

    # ── Direction Bank (optional, loads trained weights if saved) ─────────
    direction_bank = None
    db_ckpt_path = _ckpt_path(args.checkpoint_dir, 'direction_bank', args.step)
    bank_path = args.direction_bank_path
    if bank_path:
        from models.direction_bank import AttributeDirectionBank
        bank_meta = torch.load(bank_path, map_location='cpu')
        num_k = bank_num_k(bank_meta) if isinstance(bank_meta, dict) else 1
        _per_attr_rs = [
            args.glasses_residual_scale if idx == 15 else args.direction_residual_scale
            for idx in args.attribute_index
        ]
        direction_bank = AttributeDirectionBank(
            num_attrs=num_attrs,
            num_layers=18,
            latent_dim=512,
            num_k=num_k,
            bank_path=bank_path,
            attribute_index=args.attribute_index,
            residual_scale=args.direction_residual_scale,
            per_attr_residual_scale=_per_attr_rs,
            freeze_directions=True,
            guided_delta_max_norm=caps['guided'],
            residual_max_norm=caps['residual'],
            use_attr_lora=getattr(args, 'use_attr_lora', False),
            attr_lora_rank=getattr(args, 'attr_lora_rank', 4),
            signed_magnitude_input=getattr(args, 'signed_magnitude_input', False),
            magnitude_latent_cond=getattr(args, 'magnitude_latent_cond', False),
        ).to(device).eval()
        if os.path.exists(db_ckpt_path):
            # The frozen direction_units are a registered buffer, so they live
            # in this checkpoint too. Snapshot the geometry that was just built
            # from --direction_bank_path BEFORE the checkpoint load, so we can
            # optionally restore it afterwards -- otherwise load_state_dict
            # silently overwrites a spliced/new bank's directions with the ones
            # frozen at training time, and pointing --direction_bank_path at a
            # new file would have no effect at all.
            _bank_dirs = None
            if args.force_bank_directions:
                _bank_dirs = direction_bank.direction_units.detach().clone()
            result = direction_bank.load_state_dict(load_network(db_ckpt_path), strict=False)
            if result.missing_keys:
                print(f'[WARN] Direction bank missing keys: {result.missing_keys[:8]}')
            if result.unexpected_keys:
                print(f'[WARN] Direction bank unexpected keys: {result.unexpected_keys[:8]}')
            print(f'Loading bank   ← {db_ckpt_path}')
            if _bank_dirs is not None:
                if _bank_dirs.shape != direction_bank.direction_units.shape:
                    raise ValueError(
                        f'--force_bank_directions: bank file directions '
                        f'{tuple(_bank_dirs.shape)} do not match the model '
                        f'{tuple(direction_bank.direction_units.shape)}.'
                    )
                with torch.no_grad():
                    direction_bank.direction_units.copy_(_bank_dirs)
                print(f'[ForceBank] re-injected direction_units from '
                      f'{bank_path}, overriding the frozen directions saved in '
                      f'the checkpoint. (Only the direction GEOMETRY is swapped; '
                      f'the trained magnitude_net/gate_net/residual_scale are '
                      f'kept, so use a bank spliced with --keep_original_norms to '
                      f'stay calibrated.)')
        else:
            print(f'Direction bank init (no trained weights at {db_ckpt_path})')
        from models.direction_bank import parse_attr_spec
        for _a in (getattr(args, 'gate_uniform_attrs', None) or []):
            direction_bank.set_uniform_gate(args.attribute_index.index(int(_a)))
            print(f'[Gate] attr {_a}: direction-bank gate forced uniform (averaged slots)')
        for _a, _c in parse_attr_spec(getattr(args, 'residual_scale_cap', None)).items():
            direction_bank.set_residual_cap(args.attribute_index.index(_a), _c)
            print(f'[RunConfig] residual_scale for attr {_a} capped at {_c:g} (as trained)')
        for _a, (_lo, _hi) in parse_attr_spec(getattr(args, 'bank_dir_layers', None),
                                              'range').items():
            direction_bank.set_dir_layers(args.attribute_index.index(_a), _lo, _hi)
            print(f'[RunConfig] direction edit for attr {_a} restricted to W+ layers {_lo}-{_hi}')
        if getattr(args, 'age_gate_by_strata', False):
            _per = direction_bank.enable_strata_routing(
                args.attribute_index.index(39), args.attribute_index.index(20),
                args.attribute_index.index(15))
            print(f'[Routing] age strata routing ON (trained with --age_gate_by_strata): '
                  f'{_per} slot(s) per gender x glasses stratum.')

        # Bank combination rule as trained (config.json), unless --bank_mode is
        # given: e.g. --bank_mode prior on a replace-trained run measures what
        # the flow alone can do with the same weights. anneal uses the mix the
        # schedule had at this checkpoint's step unless --bank_mix overrides it.
        from models.direction_bank import bank_mix_at
        direction_bank.set_mode(getattr(args, 'bank_mode', 'replace'))
        if direction_bank.bank_mode == 'anneal':
            _mix = getattr(args, 'bank_mix', None)
            if _mix is None:
                _mix = bank_mix_at(getattr(args, 'step', None),
                                   getattr(args, 'bank_mix_start', 1.0),
                                   getattr(args, 'bank_mix_end', 0.0),
                                   getattr(args, 'bank_anneal_start_step', 0),
                                   getattr(args, 'bank_anneal_steps', 20000))
            direction_bank.set_mix(_mix)
        print(f'[Bank] mode={direction_bank.bank_mode}'
              + (f' mix={direction_bank.bank_mix:.3f}' if direction_bank.bank_mode == 'anneal' else ''))

        if 39 in args.attribute_index and getattr(args, 'age_fine_layer_scale', None) is not None:
            # Off unless --age_fine_layer_scale is given: training never damps
            # these layers, so the default eval edits as training did.
            # StyleGAN's fine W+ layers (index >=4, matching the reg_loss_fine
            # grouping used elsewhere in this codebase) control color/texture,
            # while global/coarse layers (<4) control structure (face shape,
            # wrinkles-as-geometry, hairline). A visual audit confirmed the
            # color-cast artifact on age edits comes 100% from the precomputed
            # direction_units for attribute 39, independent of the flow/
            # residual entirely (residual=0, i.e. pure Direction Bank output,
            # still reproduces it).
            _age_local = args.attribute_index.index(39)
            _start = int(getattr(args, 'age_fine_layer_start', 10))
            _scale = getattr(args, 'age_fine_layer_scale', None)
            if _scale is not None:
                # Explicit override: flat cut, same as before.
                with torch.no_grad():
                    direction_bank.layer_scale[_age_local, _start:] = float(_scale)
                print(f'[Override] age (attr 39) direction layer scale forced to '
                      f'{_scale} for layers [{_start}:18] (layers [0:{_start}] untouched).')

    # ── StyleGAN2 ─────────────────────────────────────────────────────────
    ckpt = torch.load(args.stygan2_weights, map_location='cpu')
    G = Generator(size=1024, style_dim=512, n_mlp=8)
    G.load_state_dict(ckpt['g_ema'])
    G.to(device).eval()
    if (getattr(args, 'conditioner_input', None) or 'photo') == 'recon':
        from models.conditioner import make_recon_fn
        conditioner.recon_fn = make_recon_fn(G)
        print('[Conditioner] attributes read off the reconstruction G(latent) (--conditioner_input recon)')
    for p in G.parameters():
        p.requires_grad_(False)

    # ── IDLoss (training judge, kept as reference) ────────────────────────
    id_criterion = IDLoss(crop=True).to(device).eval()
    for p in id_criterion.parameters():
        p.requires_grad_(False)

    # ── Attribute teacher (training judge, kept as reference) ─────────────
    attr_teacher = AttributeClassifier(backbone='r34')
    attr_teacher.load_state_dict(load_network(args.attribute_weights))
    attr_teacher.to(device).eval()
    for p in attr_teacher.parameters():
        p.requires_grad_(False)

    return prior, conditioner, G, id_criterion, attr_teacher, \
           attribute_index, direction_bank


# ---------------------------------------------------------------------------
# Editing
# ---------------------------------------------------------------------------

# --edit_target, set once by load_models() so every script that edits through
# edit_single_attribute / edit_multi_attribute follows it without passing it.
_EDIT_TARGET_MODE = 'mirror'
_LEARNED_SCALE = {}         # --scale_by_learned: global attr idx -> training's learned strength
_CLAMP_TARGET = False       # --clamp_edit_target


def consistent_source(attr_cond, local_idx, direction, margin):
    """attr_cond with the edited attribute's SOURCE value moved to the far side
    of 0.5 from the requested direction: add -> min(src, 0.5 - m), rm ->
    max(src, 0.5 + m). Off (attr_cond unchanged) without a margin or a
    direction. Used by scripts/editing_curves.py --consistent_reading for the
    SDFlow and StyleFlow baselines (the same rule as our model's, which
    edit_single_attribute applies through src_value) and by
    scripts/diagnose_attr_edit.py's E<m> condition.

    Why: with a given direction the flow is asked for src + s*(end - src). When
    the conditioner already reads the source on the target side (Young: a face
    the judge calls old, conditioner 1.00) that is ~0 and the edit is a no-op
    at any scale -- 37 of 51 failed Young add edits in
    scripts/diagnose_attr_edit.py had |edit| = 0. Only the direction is used,
    which an edit request has anyway; values already on the right side and
    at least m from 0.5 are untouched."""
    if margin is None or direction is None:
        return attr_cond
    out = attr_cond.clone()
    src = out[:, local_idx]
    add = direction.to(src.device) > 0
    out[:, local_idx] = torch.where(add, src.clamp(max=0.5 - margin), src.clamp(min=0.5 + margin))
    return out


_PRESERVE = None           # --preserve_boundaries; set in load_models()
_FINAL_DELTA_MAX_NORM = None    # training's --final_delta_max_norm; set in load_models()
class ConvNeXtAttrJudge(nn.Module):
    """The ConvNeXt-B/512 40-attribute classifier (--cnx_judge_weights), as a
    judge and, with --stop_judge cnx, as the adaptive ladder's stop rule. It
    never touched training, unlike the r34 teacher the model learned to fool
    on Male/Young/Bangs. Reads G's output resized to 512 (resize_for_judge),
    not the 256 the other judges get.

    input_range '01' / 'pm1' is the range its images had before its own
    mean/std; 'auto' tries both on the first batch's source reconstructions
    and keeps the one that agrees more with the r34 teacher over all 40
    attributes (the wrong one reads near chance; sources are not edited, so
    the teacher is a fair reference there)."""

    def __init__(self, weights_path, input_range='auto', device='cuda'):
        super().__init__()
        from models.attribute_estimator import ConvNeXtB512Classifier
        self.net = ConvNeXtB512Classifier('01' if input_range == 'auto' else input_range)
        _check_load(self.net.load_state_dict(load_network(weights_path), strict=False),
                    'ConvNeXt judge')
        self.net.to(device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.input_range = None if input_range == 'auto' else input_range
        self.range_agreement = None

    @torch.no_grad()
    def scores(self, images):
        """images: [-1, 1] (B, 3, H, W), any size -> (B, 40) probabilities, CelebA order."""
        x = images if images.shape[-1] == 512 else resize_for_judge(images, (512, 512))
        return torch.sigmoid(self.net(x)[0].float())

    @torch.no_grad()
    def pick_range(self, images, ref_probs):
        """--cnx_input_range auto: keep the range that agrees more with ref_probs (B, 40)."""
        if self.input_range is not None:
            return
        agree = {}
        for r in ('01', 'pm1'):
            self.net.input_range = r
            agree[r] = float(((self.scores(images) > 0.5) == (ref_probs > 0.5)).float().mean())
        self.input_range = max(agree, key=agree.get)
        self.net.input_range = self.input_range
        self.range_agreement = agree
        print(f'[Judge] ConvNeXt input range: agreement with r34 on {images.size(0)} sources x 40 '
              f'attributes: 01 {agree["01"]:.1%}, pm1 {agree["pm1"]:.1%} -> {self.input_range}')
        if agree[self.input_range] < 0.75:
            print('[WARN] ConvNeXt agrees with r34 on under 75% of source attributes even in its '
                  'better input range: check --cnx_judge_weights.')


_EDIT_GAIN = 1.0            # --edit_gain / --adaptive_gains: W+ edit x k after the final cap
_RESIZE_MODE = 'nearest'    # --eval_resize; set in evaluate()


def resize_for_judge(x, size):
    """Downsample G's 1024 output (or a photo) for the judges. 'nearest'
    keeps 1 pixel in 16 at 1024 -> 256, so every judge reads an aliased
    image; 'area' averages each block, as the real photos' Resize does."""
    if _RESIZE_MODE == 'nearest':
        return F.interpolate(x, size)
    return F.interpolate(x, size, mode=_RESIZE_MODE)


def set_edit_gain(k):
    """Lengthen every W+ edit by k after the final cap, keeping its direction.
    Unlike a larger edit_scale (a target value past what training saw, which
    turns the edit), this only moves further along the learned edit."""
    global _EDIT_GAIN
    _EDIT_GAIN = float(k)


def train_caps(args):
    """The caps training put on the edit: residual / guided-delta max norm
    (inside the direction bank) and the final delta max norm (on the whole W+
    edit). None = no cap. All None with --no_train_caps. Also reads the old
    eval name guided_delta_max_norm for scripts with their own parser."""
    if getattr(args, 'no_train_caps', False):
        return {'residual': None, 'guided': None, 'final': None}

    def pos(v):
        return float(v) if v is not None and float(v) > 0 else None
    guided = getattr(args, 'direction_guided_delta_max_norm', None)
    if guided is None:
        guided = getattr(args, 'guided_delta_max_norm', None)
    return {'residual': pos(getattr(args, 'residual_max_norm', None)), 'guided': pos(guided),
            'final': pos(getattr(args, 'final_delta_max_norm', None))}


def cap_delta_norm(delta, max_norm):
    """training/train_sdflow.py's cap: scale each sample's W+ delta down to at
    most max_norm (None / <=0 = unchanged)."""
    if max_norm is None or max_norm <= 0:
        return delta
    n = delta.reshape(delta.shape[0], -1).norm(dim=1)
    return delta * (float(max_norm) / n.clamp(min=1e-8)).clamp(max=1.0).view(-1, 1, 1)


def bank_guided_delta(direction_bank, flow_delta, attr_delta, local_idx, latent, attr_cond, id_cond,
                      edited_globals):
    """The W+ edit the model applies for one attribute, as training builds it:
    direction bank, then the final delta cap; then (eval only, off by default)
    the --preserve_boundaries projection. Shared by edit_single_attribute,
    edit_multi_attribute and bank_edit."""
    B = latent.size(0)
    idx = torch.full((B,), local_idx, device=latent.device, dtype=torch.long)
    delta = direction_bank(flow_delta, attr_delta, attr_idx=idx, latent=latent, route_scores=attr_cond)
    delta = delta[0] if isinstance(delta, tuple) else delta
    delta = cap_delta_norm(delta, _FINAL_DELTA_MAX_NORM) * _EDIT_GAIN
    return project_preserve(delta, edited_globals)


@torch.no_grad()
def bank_edit(prior, direction_bank, latent, attr_cond, id_cond, local_idx, scale, global_idx, direction):
    """edit_single_attribute up to the W+ edit (no rendering):
    returns the applied W+ delta, the bank's residual part of it and the
    requested attribute change. Used by the analysis scripts."""
    B = latent.size(0)
    zero_pad = torch.zeros(B, 18, 1, device=latent.device)
    mid, _ = prior(latent, torch.cat([id_cond, attr_cond], 1), zero_pad)
    new_attr = attr_cond.clone()
    new_attr[:, local_idx] = edited_attr_value(attr_cond[:, local_idx], scale, global_idx, direction=direction)
    raw, _ = prior(mid, torch.cat([id_cond, new_attr], 1), zero_pad, reverse=True)
    delta = bank_guided_delta(direction_bank, raw - latent, new_attr - attr_cond, local_idx, latent,
                              attr_cond, id_cond, [global_idx])
    return delta, direction_bank._last_residual, (new_attr - attr_cond)[:, local_idx]


@torch.no_grad()
def closed_loop_edit(prior, conditioner, G, direction_bank, attr_teacher, latent, attr_cond, id_cond,
                     local_idx, global_idx, add, step, max_steps, margin, img_size):
    """Feedback-controlled flow editing (--closed_loop_steps): edit in small
    steps and, after each one, tell the flow where the face now is.

    Splitting one edit into steps with the flow's OWN running condition
    changes nothing: f^-1(f(w; c0); c1) followed by f^-1(f(w1; c1); c2) is
    f^-1(f(w; c0); c2) exactly, since f(w1; c1) is the same base point. The
    only thing a loop can add is feedback. Each step therefore re-reads the
    rendered edit: the conditioner for every attribute (as at the source),
    and, for the EDITED attribute, the training teacher's (r34) probability
    -- the flow and its conditioner read their own edits as done
    (scripts/flow_attr_likelihood.py: edits score beyond real faces of the
    target class), so they would ask for no further change. The next step then
    moves from that reading toward the target end by `step`:
        a_next = a_now + step * (end - a_now)
    A face stops at the first step where the teacher crosses 0.5 by `margin`
    (the --adaptive_ladder rule); faces that never do keep the last step.
    The identity condition stays the source's. Returns (edited faces,
    steps used per face)."""
    B = latent.size(0)
    dev = latent.device
    direction = torch.where(add, torch.ones(B, device=dev), -torch.ones(B, device=dev))
    w, ac = latent.clone(), attr_cond.clone()
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    used = torch.full((B,), float(max_steps), device=dev)
    out = None
    zero_pad = torch.zeros(B, 18, 1, device=dev)
    for k in range(max_steps):
        if direction_bank is not None:
            delta, _, _ = bank_edit(prior, direction_bank, w, ac, id_cond, local_idx, step,
                                    global_idx, direction)
        else:
            mid, _ = prior(w, torch.cat([id_cond, ac], 1), zero_pad)
            new = ac.clone()
            new[:, local_idx] = edited_attr_value(ac[:, local_idx], step, global_idx,
                                                  direction=direction)
            raw, _ = prior(mid, torch.cat([id_cond, new], 1), zero_pad, reverse=True)
            delta, _ = gate_delta(prior, w, raw - w, ac, new)
            delta = cap_delta_norm(delta, _FINAL_DELTA_MAX_NORM) * _EDIT_GAIN
        w_new = w + delta
        face = G([w_new], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        p_t = torch.sigmoid(attr_teacher(resize_for_judge(face, (256, 256)))[0])[:, global_idx]
        ok = torch.where(add, p_t > 0.5 + margin, p_t < 0.5 - margin)
        take = (~done) & (ok | (k == max_steps - 1))
        if out is None:
            out = face.clone()
        out[take] = face[take]
        used[take] = float(k + 1)
        done |= take
        if bool(done.all()):
            break
        # feedback for the faces still going
        go = ~done
        w[go] = w_new[go]
        read = conditioner.attr_estimator(resize_for_judge(face, (img_size, img_size)))
        read = read[0] if isinstance(read, tuple) else read
        ac[go] = read[go].to(ac.dtype)
        ac[go, local_idx] = p_t[go].to(ac.dtype)
    return out, used


def set_preserve_boundaries(path, strength=1.0, min_auc=0.8):
    """Load scripts/fit_attr_boundaries.py normals for project_preserve(); None = off."""
    global _PRESERVE
    if not path:
        _PRESERVE = None
        return
    d = torch.load(path, map_location='cpu')
    normals = d['normals'].float().reshape(40, -1)
    auc = d['auc'].float()
    usable = [a for a in range(40) if float(auc[a]) >= min_auc]
    _PRESERVE = {'normals': normals, 'usable': set(usable), 'strength': float(strength),
                 'allow': PRESERVE40_ALLOW,
                 'cache': {}}
    weak = [CELEBA_ALL_ATTRS[a] for a in range(40) if a not in _PRESERVE['usable']]
    print(f'[Preserve] {path}: edits lose their component along the boundaries of the attributes '
          f'they should not change (strength {strength:g}); {len(usable)}/40 boundaries with AUC >= '
          f'{min_auc:g}' + (f' (not used: {", ".join(weak)})' if weak else ''))


def preserve_basis(edited_globals):
    """Orthonormal basis (L*D, m) of the protected boundary normals for an edit
    of `edited_globals`: all 40 minus the edited attributes, minus what their
    PRESERVE40_ALLOW lists say may change with them, minus unreliable
    boundaries. Each normal first loses its component along the edited
    attributes' own normals, so the edited attributes' linear scores change
    exactly as before; a protected attribute tied to the edited one (cos of the
    normals) keeps that tied part of its change."""
    key = frozenset(int(g) for g in edited_globals)
    cache = _PRESERVE['cache']
    if key in cache:
        return cache[key]
    N = _PRESERVE['normals']
    keep_out = set(key)
    for g in key:
        keep_out |= set(_PRESERVE['allow'].get(g, []))
    protected = [a for a in sorted(_PRESERVE['usable']) if a not in keep_out]
    Q = None
    if protected:
        E = N[sorted(key)].t()                                    # (L*D, k) edited normals
        Qe, _ = torch.linalg.qr(E)
        P = N[protected].t()
        P = P - Qe @ (Qe.t() @ P)
        Q, R = torch.linalg.qr(P)
        Q = Q[:, R.diagonal().abs() > 1e-6]                       # drop normals inside the edited span
        names = [CELEBA_ALL_ATTRS[a] for a in key]
        print(f'[Preserve] {"+".join(names)}: {Q.size(1)} protected directions '
              f'({len(protected)} attributes; allowed to change: '
              f'{", ".join(CELEBA_ALL_ATTRS[a] for a in sorted(keep_out - key)) or "-"})')
    cache[key] = Q
    return Q


def project_preserve(delta, edited_globals):
    """delta (B, L, D) minus strength x its projection on preserve_basis().
    Unchanged when --preserve_boundaries is off or the edited attributes are
    unknown."""
    if _PRESERVE is None or edited_globals is None or any(g is None for g in edited_globals):
        return delta
    Q = preserve_basis(edited_globals)
    if Q is None:
        return delta
    Q = Q.to(device=delta.device, dtype=delta.dtype)
    flat = delta.reshape(delta.size(0), -1)
    flat = flat - _PRESERVE['strength'] * (flat @ Q) @ Q.t()
    return flat.view_as(delta)


_ID_PROJECT = None          # --id_project_gamma; set in load_models()


def set_id_project(gamma=0.0, steps=1, chunk=4, one_sided=True):
    """Configure id_project(); gamma <= 0 (default) = off."""
    global _ID_PROJECT
    if not gamma or float(gamma) <= 0:
        _ID_PROJECT = None
        return
    _ID_PROJECT = {'gamma': float(gamma), 'steps': max(1, int(steps)), 'chunk': max(1, int(chunk)),
                   'one_sided': bool(one_sided)}
    print(f'[IDProject] identity-gradient projection on every W+ edit: gamma {float(gamma):g}, '
          f'{_ID_PROJECT["steps"]} step(s), '
          f'{"only the part that raises the identity loss" if one_sided else "both signs"} '
          f'(training facenet, never the ArcFace evaluator)')


def id_project(G, id_net, latent, new_latents):
    """--id_project_gamma: take out of each W+ edit the part that lowers identity.

    delta = new - latent; g = grad of the training identity loss
    1 - cos(facenet(G(w)), facenet(G(latent))) at the EDITED point w = latent + delta
    (at the source itself the loss is at its minimum and g = 0, so the gradient
    must be taken where the edit lands); then
        delta <- delta - gamma * c * g,   c = <delta, g> / |g|^2
    per sample over the flattened W+. one_sided keeps only c > 0: the component of
    the edit that pushes the identity loss up; a component that lowers it is left.
    steps > 1 repeats it from the new point. The network is the TRAINING facenet
    (common/id_loss.IDLoss, id_criterion), never the ArcFace the evaluation scores
    with. The edit gets shorter, so compare methods at matched accuracy. Off (the
    latents unchanged) unless set_id_project() was given gamma > 0."""
    cfg = _ID_PROJECT
    if cfg is None or id_net is None or new_latents.shape != latent.shape:
        return new_latents
    out = []
    for s0 in range(0, latent.size(0), cfg['chunk']):
        w0 = latent[s0:s0 + cfg['chunk']].detach()
        w = new_latents[s0:s0 + cfg['chunk']].detach()
        n = w0.size(0)
        with torch.no_grad():
            ref = G([w0], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
            ref = F.normalize(id_net.extract_features(F.interpolate(ref, size=(256, 256), mode='area')), dim=1)
        for _ in range(cfg['steps']):
            with torch.enable_grad():
                wg = w.clone().requires_grad_(True)
                face = G([wg], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
                emb = F.normalize(id_net.extract_features(F.interpolate(face, size=(256, 256), mode='area')),
                                  dim=1)
                loss = (1.0 - (emb * ref).sum(dim=1)).sum()
                g, = torch.autograd.grad(loss, wg)
            delta = (w - w0).reshape(n, -1)
            gf = g.detach().reshape(n, -1).to(delta.dtype)
            c = (delta * gf).sum(dim=1) / (gf.pow(2).sum(dim=1) + 1e-12)
            if cfg['one_sided']:
                c = c.clamp(min=0)
            w = (w0.reshape(n, -1) + delta - cfg['gamma'] * c.unsqueeze(1) * gf).view_as(w0)
        out.append(w.detach())
    return torch.cat(out, dim=0)


def load_learned_scales(checkpoint_dir, step, attribute_index, min_scale=0.3, max_scale=1.5):
    """Each attribute's training edit strength at `step`: the centre of
    train_sdflow.LearnableAttributeScales, exp(attr_log_scales) clamped to
    its [0.3, 1.5] (training adds +/- noise around it). Returns
    {global attr idx: strength}."""
    path = _ckpt_path(checkpoint_dir, 'attr_scales', step)
    if not os.path.exists(path):
        raise SystemExit(f'--scale_by_learned: no {path}')
    log_scales = load_network(path)['attr_log_scales'].float()
    if log_scales.numel() != len(attribute_index):
        raise SystemExit(f'{path} has {log_scales.numel()} strengths for '
                         f'{len(attribute_index)} attributes')
    scales = torch.exp(log_scales).clamp(min_scale, max_scale)
    return {int(a): float(v) for a, v in zip(attribute_index, scales)}


def edited_attr_value(src, scale, attr_global_idx, mode=None, direction=None):
    out = _edited_attr_value(src, scale, attr_global_idx, mode, direction)
    # --clamp_edit_target: train-mode strengths above 1 can ask for slightly
    # less than 0 (Eyeglasses' 0.1 target from a source near 1)
    return out.clamp(0.0, 1.0) if _CLAMP_TARGET else out


def _edited_attr_value(src, scale, attr_global_idx, mode=None, direction=None):
    """The attribute value the flow is asked to reach at edit strength `scale`.

    'mirror' (default, what every eval so far used): src*(1-s) + (1-src)*s, so
    s=1 lands on 1-src. 'train': src + s*(hard - src) with hard = 0.20/0.80
    (0.10/0.90 for Eyeglasses), the exact rule training used (soft_flow_target
    in train_sdflow.py).

    Why it matters: the two agree for confident sources and disagree for
    ambiguous ones. A source at 0.68 gets a delta of 0.36 under mirror@1.0 but
    0.48 under train@1.0. Mirror therefore under-edits exactly the sources
    that are hardest to flip, and asks for a smaller change than training
    taught the model to make for that source. Numbers from the two modes are
    not comparable: compare checkpoints under the same mode.

    With --scale_by_learned, 'train' multiplies `scale` by the attribute's
    strength training had learned (load_learned_scales), so scale 1.0 asks
    for exactly what training asked for. Not applied with an explicit
    direction (--edit_direction other than cond, --closed_loop_steps)."""
    if direction is not None:
        # Explicit direction (+1 add, -1 rm), e.g. from the eval judge's own
        # add/rm split: move toward the matching end of [0, 1] by `scale`.
        # Always moves the requested way, even when the conditioner reads the
        # source on the other side of 0.5 (where mirror / train would edit the
        # wrong way, or not at all at src == 0.5).
        end = (direction.to(src.dtype) > 0).to(src.dtype)
        return src + scale * (end - src)
    mode = mode or _EDIT_TARGET_MODE
    if mode == 'train' and attr_global_idx is not None:
        low, high = SOFT_TARGET_TABLE.get(int(attr_global_idx), DEFAULT_SOFT_TARGET)
        hard = torch.where(src > 0.5, torch.full_like(src, low), torch.full_like(src, high))
        scale = scale * _LEARNED_SCALE.get(int(attr_global_idx), 1.0)
        return src + scale * (hard - src)
    return src * (1.0 - scale) + (1.0 - src) * scale


@torch.no_grad()
def composite_faces(face_parser, orig, edited, method='alpha', blur_sigma=15):
    """Blend `edited` face pixels into `orig`'s background/hair, using the
    BiSeNet face mask. orig, edited: (B,3,H,W) tensors in [-1,1].

    method='alpha': mask-weighted linear blend (edited*mask + orig*(1-mask)),
    feathered by `blur_sigma`. Simple, but a seam is visible wherever the
    edited face's overall brightness/color-temperature differs from the
    surrounding background at the boundary -- widening the feather only
    smooths the SHAPE of the seam, it does not fix a color/brightness
    mismatch across it.

    method='poisson': gradient-domain blending (OpenCV seamlessClone). Instead
    of blending pixel VALUES, it solves for a blend whose gradients match the
    inserted content and whose boundary matches the background -- eliminates
    the color-mismatch seam that a feathered alpha blend cannot fix. Runs
    per-sample on CPU (cv2), so it's slower than the alpha path; fine for
    eval/deployment post-processing, not for anything in the training loop.

    MASK SOURCE: the face region is taken as the UNION (elementwise max) of
    the source's and the edited image's BiSeNet face masks, not just the
    source's. Using only `orig` (as an earlier version of this function did)
    silently truncates any structure the edit ADDS that extends past the
    pre-edit face silhouette -- e.g. eyeglasses temple arms reaching past the
    ears, which a glasses-free source has no reason for BiSeNet to have
    labeled "face". Those newly-added pixels would then fall outside the
    orig-only mask and get overwritten by the ORIGINAL (glasses-less)
    background at composite time, i.e. compositing would cut the very
    structure it's supposed to only be protecting the background around --
    directly lowering eyeglasses-add accuracy, not just leaving it flat.
    Taking the union costs a small amount of background/hair protection
    right at that boundary; it does not reintroduce the leakage problem
    compositing exists to fix, since both masks still exclude everything far
    from the face on both sides.
    """
    if method == 'alpha':
        mask = torch.maximum(
            face_parser.get_mask(orig, blur_sigma=int(blur_sigma)),
            face_parser.get_mask(edited, blur_sigma=int(blur_sigma)),
        )
        return edited * mask + orig * (1.0 - mask)

    if method != 'poisson':
        raise ValueError(f'Unknown composite method: {method}')

    import cv2
    import numpy as np
    # hard silhouette (union of both masks -- see docstring); Poisson handles the boundary
    mask = torch.maximum(
        face_parser.get_mask(orig, blur_sigma=0),
        face_parser.get_mask(edited, blur_sigma=0),
    )
    out = []
    for b in range(orig.size(0)):
        o = ((orig[b].clamp(-1, 1) + 1) * 0.5 * 255).byte().permute(1, 2, 0).cpu().numpy()
        e = ((edited[b].clamp(-1, 1) + 1) * 0.5 * 255).byte().permute(1, 2, 0).cpu().numpy()
        m = (mask[b, 0].cpu().numpy() > 0.5).astype(np.uint8) * 255
        h, w = m.shape
        if m.sum() < 255 * 50:   # degenerate mask (parser found ~no face) -> keep original
            print('[Composite] warning: no face region found; keeping the UNEDITED reconstruction '
                  '(it will score as a failed edit)')
            out.append(orig[b])
            continue
        # seamlessClone places the centre of the mask's bounding box at `center`;
        # for the pasted face to stay where it is that must be the box's own
        # centre, not the image centre (the face+hair mask is not centred).
        ys, xs = np.nonzero(m)
        x0, y0 = int(xs.min()), int(ys.min())
        center = (x0 + (int(xs.max()) - x0 + 1) // 2, y0 + (int(ys.max()) - y0 + 1) // 2)
        try:
            blended = cv2.seamlessClone(
                np.ascontiguousarray(e), np.ascontiguousarray(o), m, center, cv2.NORMAL_CLONE,
            )
            t = torch.from_numpy(blended).to(orig.device).float().permute(2, 0, 1) / 255.0 * 2 - 1
        except cv2.error as err:
            print(f'[Composite] warning: seamlessClone failed ({err}); keeping the UNEDITED '
                  f'reconstruction for this face')
            t = orig[b]
        out.append(t)
    return torch.stack(out, dim=0).to(dtype=orig.dtype)


def edit_single_attribute(prior, conditioner, G, id_criterion,
                          img, latent, attr_cond, id_cond,
                          attr_local_idx, edit_scale, direction_bank=None,
                          attr_global_idx=None, bypass_glasses_direction_bank=False,
                          face_parser=None, composite_method='alpha', composite_blur_sigma=15,
                          composite=True, direction=None, src_value=None, src_value_in_encoding=False):
    """
    direction: optional (B,) tensor, +1 = add the attribute, -1 = remove it.

    src_value: optional (B,) reading of the edited attribute on the source, used
    INSTEAD of the conditioner's attr_cond[:, attr_local_idx] to compute the target
    value (scripts/edit_direction_audit.py: does a correct reading of the source fix
    the edits the conditioner's misreading leaves untouched?). With
    src_value_in_encoding the flow also ENCODES the source under that reading
    (attr_cond's entry replaced before the forward pass), not only decodes toward
    the target computed from it. None (default): unchanged behaviour.
    None (default) = the old behaviour: the direction follows the
    conditioner's own reading of the source (src > 0.5 -> remove). See
    --edit_direction.

    face_parser: if given AND composite=True (the default), composite the
    edited face back onto the SOURCE RECONSTRUCTION's background/hair (see
    composite_faces() above). A long-running complaint in this project was
    that gender/age edits move the background and hair far more than
    intended (the W+ edit is global, not local to the face). Restricting the
    visible change to the BiSeNet face region is a training-free way to cut
    that leakage for EVERY attribute at once, instead of another
    attribute-specific loss tweak. Composites against G(latent) (the source
    RECONSTRUCTION), not the raw source photo, so the blend doesn't inherit
    the encoder's inversion gap as a seam. A first attempt at plain alpha
    blending showed a visible seam (boundary color/brightness mismatch);
    composite_method='poisson' fixes that via gradient-domain blending
    instead of a wider feather.

    composite: set False to pass a face_parser WITHOUT compositing. Defaults
    True so every existing caller (which only ever passed face_parser when it
    wanted compositing) is unaffected.
    """
    B = img.size(0)
    device = img.device
    zero_pad = torch.zeros(B, 18, 1, device=device)

    # Source reconstruction, the compositing background (see face_parser).
    src_recon = None
    if face_parser is not None:
        with torch.no_grad():
            src_recon = G([latent], input_is_latent=True,
                          randomize_noise=False)[0].clamp(-1, 1)

    if src_value is not None and src_value_in_encoding:
        attr_cond = attr_cond.clone()
        attr_cond[:, attr_local_idx] = src_value.to(attr_cond.dtype)
    src_cond = torch.cat([id_cond, attr_cond], dim=1)
    mid_latent, _ = prior(latent, src_cond, zero_pad)

    new_attr_cond = attr_cond.clone()
    src = attr_cond[:, attr_local_idx] if src_value is None else src_value.to(attr_cond.dtype)
    new_attr_cond[:, attr_local_idx] = edited_attr_value(src, edit_scale, attr_global_idx,
                                                         direction=direction)
    new_cond = torch.cat([id_cond, new_attr_cond], dim=1)

    new_latents_raw, _ = prior(mid_latent, new_cond, zero_pad, reverse=True)

    bypass_bank = (
        bypass_glasses_direction_bank
        and attr_global_idx == 15
    )
    if direction_bank is not None and not bypass_bank:
        flow_delta = new_latents_raw - latent
        attr_delta = new_attr_cond - attr_cond
        guided_delta = bank_guided_delta(direction_bank, flow_delta, attr_delta, attr_local_idx,
                                         latent, attr_cond, id_cond, [attr_global_idx])
        new_latents = latent + guided_delta
    elif direction_bank is None:
        delta, _ = gate_delta(prior, latent, new_latents_raw - latent, attr_cond, new_attr_cond)
        new_latents = latent + cap_delta_norm(delta, _FINAL_DELTA_MAX_NORM)
    else:
        new_latents = new_latents_raw      # --bypass_glasses_direction_bank (eval-only)
    new_latents = id_project(G, id_criterion, latent, new_latents)   # --id_project_gamma (off by default)

    edited_face = G([new_latents], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)

    if composite and face_parser is not None:
        edited_face = composite_faces(face_parser, src_recon, edited_face,
                                      method=composite_method,
                                      blur_sigma=composite_blur_sigma)

    return edited_face


def _eval_direction(args, src_probs_clip, local_idx, src_probs_indep=None,
                    src_probs_teacher=None):
    """--edit_direction clip / indep: tell the model the direction the eval
    scores it on, taken from the source score of that judge (CLIP, or the
    independent classifier; the BiSeNet parser overrides CLIP for Eyeglasses).
    None = conditioner-chosen direction (the old behaviour).

    teacher: the TRAINING teacher's (--attribute_weights, r34) reading of the
    source -- the direction --train_edit_direction teacher trains with. It
    uses no evaluation judge, so it is a fair way to give the model a
    direction at eval.

    A direction taken from a judge that mislabels the SOURCE sends the edit
    the wrong way (CLIP calls 40% of bang-less faces "has bangs", so they are
    told to remove bangs and cannot succeed). indep avoids this when the
    independent classifier is the judge that scores the edit."""
    mode = getattr(args, 'edit_direction', 'cond')
    if mode == 'cond':
        return None
    src = {'clip': src_probs_clip, 'indep': src_probs_indep,
           'teacher': src_probs_teacher}.get(mode)
    if src is None:
        # used to fall back to the conditioner's direction silently while the
        # results still said edit_direction=<mode>
        raise ValueError(f'--edit_direction {mode} needs its judge, which is not loaded '
                         f'({"--independent_attr_weights" if mode == "indep" else "the CLIP judge"}).')
    return torch.where(src[:, local_idx] > 0.5, -1.0, 1.0)


def remove_span(v, others, eps=1e-8):
    """v minus its projection onto span(others), separately for every sample
    and W+ layer. v, others[i]: (B, L, D). Gram-Schmidt over `others` first,
    so overlapping others are not subtracted twice."""
    basis = []
    for o in others:
        u = o
        for b in basis:
            u = u - (u * b).sum(-1, keepdim=True) * b
        n = u.norm(dim=-1, keepdim=True)
        basis.append(torch.where(n > eps, u / n.clamp(min=eps), torch.zeros_like(u)))
    out = v
    for b in basis:
        out = out - (out * b).sum(-1, keepdim=True) * b
    return out


def edit_multi_attribute(prior, conditioner, G, id_criterion,
                         img, latent, attr_cond, id_cond,
                         attr_local_idxs, edit_scales, direction_bank,
                         attr_global_idxs=None, directions=None, compose='sum', return_parts=False):
    """Edit several attributes on the same face at once.

    Composes N independently-computed single-attribute guided deltas by
    summation, rather than editing all attr_cond entries in one flow pass
    and calling direction_bank with attr_idx=None. The latter would skip
    direction_bank's per-attribute direction_scale/layer_scale/delta_max_norm
    calibration (those only apply when attr_idx is a single per-sample
    index -- see AttributeDirectionBank.forward), giving untested,
    uncalibrated results. Summing calibrated single-attribute deltas instead
    reuses the exact same code path as edit_single_attribute for each
    attribute, at the cost of one flow reverse-pass per attribute instead
    of one shared pass.

    This does NOT fix the deeper issue that attribute directions aren't
    perfectly orthogonal -- summed edits can still interfere/leak into each
    other. It only avoids ALSO throwing away calibration on top of that.

    attr_local_idxs: list of local indices (into args.attribute_index) to edit.
    edit_scales: float, or list of floats matching attr_local_idxs.
    attr_global_idxs: optional list of absolute CelebA indices, same order
        as attr_local_idxs (edit targets / --preserve_boundaries);
        direction_bank itself is always used per attribute regardless.
    directions: optional list (same order as attr_local_idxs) of (B,) tensors,
        +1 = add, -1 = remove, or None entries -- as edit_single_attribute's
        `direction` (--edit_direction). None = the conditioner's own reading.
    compose: how the per-attribute W+ deltas are combined.
        'sum'  (default, old behaviour) adds them.
        'orth' first removes from each delta, per W+ layer, its component in
               the span of the OTHER attributes' deltas, then adds. Shared
               components (two edits pushing the same latent direction, e.g.
               male and old both thickening the jaw) are then not applied
               twice. Training-free.
    return_parts: also return the edited W+ latent, as (edited_face,
        new_latents) -- for callers that keep editing from the result
        (sequential composition).
    """
    if isinstance(edit_scales, (int, float)):
        edit_scales = [edit_scales] * len(attr_local_idxs)
    assert len(edit_scales) == len(attr_local_idxs)
    if compose not in ('sum', 'orth'):
        raise ValueError(f"compose must be 'sum' or 'orth', got {compose!r}")
    if directions is None:
        directions = [None] * len(attr_local_idxs)

    B = img.size(0)
    device = img.device
    zero_pad = torch.zeros(B, 18, 1, device=device)

    src_cond = torch.cat([id_cond, attr_cond], dim=1)
    mid_latent, _ = prior(latent, src_cond, zero_pad)

    deltas = []
    for i, (local_idx, scale) in enumerate(zip(attr_local_idxs, edit_scales)):
        new_attr_cond = attr_cond.clone()
        src = attr_cond[:, local_idx]
        new_attr_cond[:, local_idx] = edited_attr_value(
            src, scale, attr_global_idxs[i] if attr_global_idxs is not None else None,
            direction=directions[i])
        new_cond = torch.cat([id_cond, new_attr_cond], dim=1)

        new_latents_raw, _ = prior(mid_latent, new_cond, zero_pad, reverse=True)
        flow_delta = new_latents_raw - latent
        attr_delta = new_attr_cond - attr_cond
        if direction_bank is None:
            delta, _ = gate_delta(prior, latent, flow_delta, attr_cond, new_attr_cond)
            guided_delta = cap_delta_norm(delta, _FINAL_DELTA_MAX_NORM)
        else:
            guided_delta = bank_guided_delta(direction_bank, flow_delta, attr_delta, local_idx, latent,
                                             attr_cond, id_cond, attr_global_idxs)
        deltas.append(guided_delta)

    if compose == 'orth' and len(deltas) > 1:
        deltas = [remove_span(d, [o for j, o in enumerate(deltas) if j != i])
                  for i, d in enumerate(deltas)]
    new_latents = latent + torch.stack(deltas, 0).sum(0)
    edited_face = G([new_latents], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
    if return_parts:
        return edited_face, new_latents
    return edited_face


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def strict_success(src_score, edit_score, margin):
    """Edited score must cross the 0.5 decision boundary (by `margin`)."""
    if src_score > 0.5:
        return edit_score < (0.5 - margin)
    return edit_score > (0.5 + margin)


def lenient_success(src_score, edit_score):
    """Old v1 definition, kept for comparison with previous runs."""
    return (edit_score < src_score - 0.05) if src_score > 0.5 \
        else (edit_score > src_score + 0.05)


# Failure-progress buckets (change in judge probability toward the target).
NEAR_DELTA = 0.20
STILL_DELTA = 0.05


def is_clear(score, low=0.35, high=0.65):
    return score > high or score < low


# ── Consensus sources (--consensus) ─────────────────────────────────────────
# Every judge above splits add/rm and decides "clear" from ITS OWN reading of
# the source, and the model edits in the direction ITS conditioner reads. When
# those readings disagree (CLIP vs CelebA on Young: 39 vs 123 "old" sources;
# Male rm montages: short-haired women CelebA calls male, edited toward male
# because the conditioner reads them as female), a correct edit is scored as
# a failure. The consensus subset keeps only sources that CLIP (the parser for
# Eyeglasses) and the CelebA classifier BOTH read clearly and the same way.
# It is chosen from the source image and the two external judges only -- never
# from the model's own conditioner -- so every checkpoint is scored on the
# same faces. Report it next to the full-set numbers, with its coverage: the
# kept faces are the less ambiguous ones, so it reads higher by construction.
# The judge paired with CelebA (--consensus_second): 'clip' (CLIP / glasses
# parser, the default) or 'indep' (--independent_attr_weights). Results keep
# that judge's own key (acc_clip / acc_indep) so files never mislabel it.
_CONS_SECOND = {'key': 'clip', 'label': 'CLIP', 'desc': 'CLIP/parser'}
CONSENSUS_KEYS = ('acc_celeb', 'acc_both', 'acc_celeb_add', 'acc_celeb_rm',
                  'acc_both_add', 'acc_both_rm', 'dir_agree', 'acc_both_dir_agree',
                  'acc_both_dir_disagree', 'id_indep', 'id_arc', 'lpips')


def consensus_label(s_clip, s_celeb):
    """'add' / 'rm' when both source readings are clear and agree, else None."""
    if not (is_clear(s_clip) and is_clear(s_celeb)):
        return None
    if (s_clip < 0.5) != (s_celeb < 0.5):
        return None
    return 'add' if s_clip < 0.5 else 'rm'


def record_consensus(metrics, attr_name, s_clip, e_clip, s_celeb, e_celeb, model_adds,
                     margin, id_indep=None, id_arc=None, lpips=None):
    """Per-sample bookkeeping for --consensus. model_adds: whether the model
    was asked to ADD the attribute (the conditioner's reading under
    --edit_direction cond, else the given direction)."""
    label = consensus_label(s_clip, s_celeb)
    metrics[f'cons_cover_{attr_name}'].append(float(label is not None))
    if label is None:
        return
    ok_clip = bool(strict_success(s_clip, e_clip, margin))
    ok_celeb = bool(strict_success(s_celeb, e_celeb, margin))
    both = ok_clip and ok_celeb
    metrics[f'cons_acc_{_CONS_SECOND["key"]}_{attr_name}'].append(float(ok_clip))
    metrics[f'cons_acc_celeb_{attr_name}'].append(float(ok_celeb))
    metrics[f'cons_acc_both_{attr_name}'].append(float(both))
    metrics[f'cons_acc_celeb_{label}_{attr_name}'].append(float(ok_celeb))
    metrics[f'cons_acc_both_{label}_{attr_name}'].append(float(both))
    # Was the model even asked to go the consensus way? A "disagree" sample
    # fails because of the model's own reading of the source, not its edit.
    agree = bool(model_adds) == (label == 'add')
    metrics[f'cons_dir_agree_{attr_name}'].append(float(agree))
    metrics[f'cons_acc_both_dir_{"agree" if agree else "disagree"}_{attr_name}'].append(float(both))
    for key, val in (('id_indep', id_indep), ('id_arc', id_arc), ('lpips', lpips)):
        if val is not None:
            metrics[f'cons_{key}_{attr_name}'].append(float(val))


def summarize_consensus(metrics, attr_names):
    """Per-attribute and pooled consensus summaries; prints a table and
    returns ({attr_name: {...}}, overall) for the results JSON."""
    per_attr = {}
    sk, sl = _CONS_SECOND['key'], 'Acc' + _CONS_SECOND['label']
    print(f'  Consensus sources ({_CONS_SECOND["desc"]} and CelebA both clear and agreeing on the '
          f'source; the same faces for every model). cover = share of faces kept; '
          'dir=cons = model was asked to edit the consensus way.')
    print(f'    {"Attribute":<12} {"cover":>6} {"n":>4} {sl:>8} {"AccCeleb":>9} '
          f'{"AccBoth":>8}   {"Both add":>9} {"Both rm":>9}   {"dir=cons":>8} '
          f'{"Both|dir=cons":>13} {"Both|dir!=cons":>14}')
    for attr_name in attr_names:
        row = {'cover': _summ(metrics.get(f'cons_cover_{attr_name}', []))}
        for k in (f'acc_{sk}',) + CONSENSUS_KEYS:
            row[k] = _summ(metrics.get(f'cons_{k}_{attr_name}', []))
        per_attr[attr_name] = row
        n = row['acc_both']['n'] if row['acc_both'] else 0
        print(f'    {attr_name:<12} {_fmt(row["cover"], pct=True)} {n:>4} '
              f'{_fmt(row[f"acc_{sk}"], pct=True)} {_fmt(row["acc_celeb"], pct=True)}  '
              f'{_fmt(row["acc_both"], pct=True)}   {_fmt(row["acc_both_add"], pct=True)} '
              f'{_fmt(row["acc_both_rm"], pct=True)}   {_fmt(row["dir_agree"], pct=True)} '
              f'{_fmt(row["acc_both_dir_agree"], pct=True)}      '
              f'{_fmt(row["acc_both_dir_disagree"], pct=True)}')
    overall = {}
    for k in ('cover', f'acc_{sk}', 'acc_celeb', 'acc_both', 'dir_agree', 'id_indep', 'id_arc', 'lpips'):
        vals = [v for a in attr_names for v in metrics.get(f'cons_{k}_{a}', [])]
        overall[k] = _summ(vals)
    # Mean over attributes as well (the pooled numbers weight attributes by how
    # many of their sources are clear, which differs a lot across attributes).
    for k in (f'acc_{sk}', 'acc_celeb', 'acc_both'):
        means = [per_attr[a][k]['mean'] for a in attr_names if per_attr[a][k]]
        overall[f'{k}_attr_mean'] = float(np.mean(means)) if means else None
    print(f'    {"Overall":<12} {_fmt(overall["cover"], pct=True)} '
          f'{(overall["acc_both"] or {}).get("n", 0):>4} '
          f'{_fmt(overall[f"acc_{sk}"], pct=True)} {_fmt(overall["acc_celeb"], pct=True)}  '
          f'{_fmt(overall["acc_both"], pct=True)}   (pooled; attribute mean of AccBoth: '
          + (f'{overall["acc_both_attr_mean"] * 100:.1f}%' if overall['acc_both_attr_mean'] is not None
             else '--') + ')')
    return per_attr, overall


def _interp_at(points, x):
    """points: [(x, y)]; linear interpolation of y at x, None outside the range."""
    pts = sorted(points)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            return y0 if x1 == x0 else y0 + (x - x0) / (x1 - x0) * (y1 - y0)
    return None


def _accuracy_at_matched_id(all_results, args):
    targets = getattr(args, 'report_id_at', None) or []
    scales = [k for k in all_results if isinstance(all_results[k], dict)
              and 'overall' in all_results[k]]
    if not targets or len(scales) < 2:
        return {}
    attr_names = [ATTR_NAMES.get(i, f'attr{i}') for i in args.attribute_index]
    judges = (('acc_indep', 'AccInd'), ('acc_clip', 'AccCLIP'), ('acc_celeb', 'AccCeleb'))
    out = {}
    print(f'\n  Accuracy at matched ID_ind (interpolated over scales {", ".join(scales)}; '
          f'-- = outside the evaluated range)')
    for attr_name in attr_names:
        for t in targets:
            cells = []
            for key, label in judges:
                pts = []
                for sc in scales:
                    row = all_results[sc].get(attr_name) or {}
                    if row.get('id_indep') and row.get(key):
                        pts.append((row['id_indep']['mean'], row[key]['mean']))
                if len(pts) < 2:
                    continue
                v = _interp_at(pts, t)
                out.setdefault(attr_name, {}).setdefault(f'{t:.2f}', {})[key] = v
                cells.append(f'{label} {v * 100:5.1f}%' if v is not None else f'{label}    --')
            if cells:
                print(f'    {attr_name:<12} @ID {t:.2f}:  ' + '   '.join(cells))
    return out


def _summ(values):
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        'mean': float(arr.mean()),
        'p10': float(np.percentile(arr, 10)),
        'p50': float(np.percentile(arr, 50)),
        'p90': float(np.percentile(arr, 90)),
        'n': int(arr.size),
    }


def _fmt(summary, pct=False):
    if summary is None:
        return '     -- '
    v = summary['mean'] * (100.0 if pct else 1.0)
    return f'{v:>7.1f}%' if pct else f'{v:>7.4f} '


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

# no_grad: prior, conditioner and direction bank are not frozen, so without it
# every edit kept an autograd graph (through the 1024px synthesis too) and a
# 24GB card ran out of memory even at --batch 1. The ODE function enables
# grad locally for its divergence term, so the flow still runs.
@torch.no_grad()
def evaluate(args):
    global _RESIZE_MODE
    _RESIZE_MODE = getattr(args, 'eval_resize', 'nearest')
    print(f'Judge-input resize: {_RESIZE_MODE}')
    prior, conditioner, G, id_criterion, attr_teacher, \
        attribute_index, direction_bank = load_models(args)

    clip_judge, indep_id, lpips_fn, indep_teacher, glasses_parser, celeb_judge = \
        build_optional_judges(args, args.attribute_index, id_criterion)
    _glasses_local = args.attribute_index.index(15) if 15 in args.attribute_index else None
    cnx_judge = None
    if getattr(args, 'cnx_judge_weights', None):
        cnx_judge = ConvNeXtAttrJudge(args.cnx_judge_weights, args.cnx_input_range)
        print(f'[Judge] ConvNeXt-B/512 classifier: {args.cnx_judge_weights}')
    stop_cnx = getattr(args, 'stop_judge', 'teacher') == 'cnx'
    if stop_cnx and cnx_judge is None:
        raise SystemExit('--stop_judge cnx needs --cnx_judge_weights')
    if stop_cnx and not getattr(args, 'adaptive_ladder', None):
        raise SystemExit('--stop_judge cnx only applies to --adaptive_ladder')
    consensus_on = bool(getattr(args, 'consensus', False))
    cons_second = getattr(args, 'consensus_second', 'clip')
    _CONS_SECOND.update({'key': 'clip', 'label': 'CLIP', 'desc': 'CLIP/parser'} if cons_second == 'clip'
                        else {'key': 'indep', 'label': 'Ind',
                              'desc': f'the independent classifier ({args.independent_attr_backbone})'})
    _second_judge = clip_judge if cons_second == 'clip' else indep_teacher
    if consensus_on and (_second_judge is None or celeb_judge is None):
        raise SystemExit(f'--consensus needs the CelebA judge (--celeba_attr_judge_weights, default '
                         f'./data/celeba_attr_resnet18.pth) and its partner '
                         + ('the CLIP judge' if cons_second == 'clip' else '--independent_attr_weights')
                         + f'; loaded: partner={_second_judge is not None}, CelebA={celeb_judge is not None}.')
    bg_parser = None
    if getattr(args, 'bg_metric', False):
        from common.face_parser import FaceParser
        bg_parser = FaceParser(weights_path=args.face_parser_weights).cuda().eval()
        print('[Metric] bg_mse: pixel change outside face+hair (background, clothing, hat)')

    composite_face_parser = None
    if args.composite_face_region:
        from common.face_parser import FaceParser
        try:
            composite_face_parser = FaceParser(weights_path=args.face_parser_weights).cuda().eval()
            print('[Composite] Compositing edited face back onto source-reconstruction '
                  'background/hair (composite_faces) for ALL '
                  'attributes -- reduces background/hair leakage from global W+ edits, '
                  'training-free.')
        except (FileNotFoundError, RuntimeError) as exc:
            composite_face_parser = None
            print(f'[WARN] face parser unavailable ({exc}); compositing disabled.')

    if args.bypass_glasses_direction_bank:
        print('[WARN] --bypass_glasses_direction_bank is ON: Eyeglasses is evaluated '
              'WITHOUT the direction bank while other attributes use it. The numbers '
              'below come from two different pipelines — do not report them as one system.')

    img_transform = T.Compose([
        T.ToTensor(),
        T.Resize((args.img_size, args.img_size)),
        T.Normalize(mean=0.5, std=0.5),
    ])
    test_dataset = SDFlowDataset(
        index_file=args.index_file,
        image_root=args.image_root,
        latents_file=args.latent_file,
        preds_file=args.preds_file,
        train=False,
        transform=img_transform,
    )
    if args.sample_offset:
        test_dataset = data.Subset(test_dataset, range(args.sample_offset, len(test_dataset)))
    test_loader = data.DataLoader(
        test_dataset, shuffle=False, batch_size=args.batch,
        num_workers=4, drop_last=False,
    )
    print(f'Test set: {len(test_dataset)} images (offset {args.sample_offset}), code version {code_version()}')

    all_results = {
        'config': {
            'checkpoint_dir': args.checkpoint_dir,
            'step': args.step,
            'num_samples': args.num_samples,
            'sample_offset': args.sample_offset,
            'code_version': code_version(),
            'eval_scales': args.eval_scales,
            'success_margin': args.success_margin,
            'bypass_glasses_direction_bank': args.bypass_glasses_direction_bank,
            'clip_judge_model': args.clip_judge_model if clip_judge is not None else None,
            'independent_id': indep_id is not None,
            'lpips': lpips_fn is not None,
            'independent_attr_weights': args.independent_attr_weights,
            'edit_direction': getattr(args, 'edit_direction', 'cond'),
            'preserve_boundaries': getattr(args, 'preserve_boundaries', None),
            'preserve_strength': (getattr(args, 'preserve_strength', None)
                                  if getattr(args, 'preserve_boundaries', None) else None),
            'preserve_min_auc': (getattr(args, 'preserve_min_auc', None)
                                 if getattr(args, 'preserve_boundaries', None) else None),
            'adaptive_ladder': getattr(args, 'adaptive_ladder', None),
            'consensus_second': getattr(args, 'consensus_second', 'clip'),
            'adaptive_gains': (getattr(args, 'adaptive_gains', None)
                               if getattr(args, 'adaptive_ladder', None) else None),
            'edit_gain': getattr(args, 'edit_gain', None),
            'adaptive_margins': (getattr(args, 'adaptive_margins', None)
                                 if (getattr(args, 'adaptive_ladder', None)
                                     or getattr(args, 'closed_loop_steps', 0)) else None),
            'closed_loop_steps': getattr(args, 'closed_loop_steps', 0) or None,
            'closed_loop_step': (getattr(args, 'closed_loop_step', None)
                                 if getattr(args, 'closed_loop_steps', 0) else None),
            # everything else that changes what an edit is, so a results file
            # can be tied to the pipeline that produced it
            'train_caps': train_caps(args),
            'no_train_caps': bool(getattr(args, 'no_train_caps', False)),
            'edit_target': getattr(args, 'edit_target', 'mirror'),
            'scale_by_learned': {str(k): v for k, v in _LEARNED_SCALE.items()} or None,
            'clamp_edit_target': _CLAMP_TARGET,
            'age_fine_layer_scale': getattr(args, 'age_fine_layer_scale', None),
            'age_fine_layer_start': (getattr(args, 'age_fine_layer_start', None)
                                     if getattr(args, 'age_fine_layer_scale', None) is not None else None),
            'glasses_judge': getattr(args, 'glasses_judge', None),
            'composite_face_region': getattr(args, 'composite_face_region', False),
            'composite_method': (getattr(args, 'composite_method', None)
                                 if getattr(args, 'composite_face_region', False) else None),
            'force_bank_directions': getattr(args, 'force_bank_directions', False),
            'bank_mode': getattr(args, 'bank_mode', 'replace'),
            'bank_mix': getattr(args, 'bank_mix', None),
            'consensus': consensus_on,
            'bg_metric': bool(getattr(args, 'bg_metric', False)),
            'cnx_judge_weights': getattr(args, 'cnx_judge_weights', None),
            'stop_judge': getattr(args, 'stop_judge', 'teacher'),
        },
    }

    # ── Inversion-gap reference (scale independent, computed once) ─────────
    # Real image vs e4e/StyleGAN reconstruction: this is the quality ceiling
    # every edit inherits before the flow touches anything.
    inv_metrics = defaultdict(list)

    # --adaptive_ladder: each face gets its own edit_scale (see the edit loop);
    # the outer loop then runs over teacher margins instead of fixed scales,
    # each margin giving one point on the accuracy-vs-identity curve.
    closed_loop = int(getattr(args, 'closed_loop_steps', 0) or 0)
    if closed_loop and getattr(args, 'adaptive_ladder', None):
        raise SystemExit('--closed_loop_steps replaces --adaptive_ladder; pass one of them')
    adaptive = bool(getattr(args, 'adaptive_ladder', None))
    rungs = []          # (edit_scale, edit gain) tried in order; chosen value = scale * gain
    if closed_loop:
        rung_vals = [float(k) for k in range(1, closed_loop + 1)]   # steps used
    if adaptive:
        args.adaptive_ladder = sorted(args.adaptive_ladder)
        base_gain = _EDIT_GAIN
        rungs = [(sc, base_gain) for sc in args.adaptive_ladder] + \
            [(args.adaptive_ladder[-1], base_gain * k) for k in sorted(getattr(args, 'adaptive_gains', None) or [])]
        rung_vals = [sc * k for sc, k in rungs]
    outer = args.adaptive_margins if (adaptive or closed_loop) else args.eval_scales
    for edit_scale in outer:
        print(f'\n{"="*60}')
        print(f'adaptive edit_scale, teacher margin = {edit_scale} '
              f'(ladder {args.adaptive_ladder}'
              + (f', then edit x {args.adaptive_gains}' if getattr(args, 'adaptive_gains', None) else '') + ')'
              if adaptive else
              (f'closed-loop edit, teacher margin = {edit_scale} (up to {closed_loop} steps of '
               f'{args.closed_loop_step:g})' if closed_loop else f'edit_scale = {edit_scale}'))
        print(f'{"="*60}')

        metrics = defaultdict(list)
        # --leak40: per (edited attribute, direction) list of (delta (40,), flipped (40,),
        # clear (40,)) from the independent classifier's full 40-attribute output.
        leak40 = defaultdict(list)
        sample_count = 0
        fid = build_fid(args)
        first_scale = str(edit_scale) == str(outer[0])

        for img, latent, pred in tqdm(test_loader, desc=f'scale={edit_scale}'):
            if sample_count >= args.num_samples:
                break
            img = img.cuda()
            latent = latent.cuda()
            B = img.size(0)

            _, id_cond, attr_cond = conditioner.make_condition(img, latent, id_criterion)

            # Source reconstruction (this is what edits are compared against)
            src_face = G([latent], input_is_latent=True,
                         randomize_noise=False)[0].clamp(-1, 1)
            src_face_256 = resize_for_judge(src_face, (256, 256))
            real_256 = resize_for_judge(img, (256, 256))

            # Judges on the source
            src_id_arc = F.normalize(id_criterion.extract_features(src_face_256), dim=1)
            src_probs_teacher = torch.sigmoid(attr_teacher(src_face_256)[0])[:, attribute_index]
            src_probs_clip = clip_judge.scores(src_face_256) if clip_judge is not None else None
            if glasses_parser is not None and src_probs_clip is not None and _glasses_local is not None:
                src_probs_clip[:, _glasses_local] = glasses_parser.glasses_prob(src_face_256)
            src_probs_indep_all = torch.sigmoid(indep_teacher(src_face_256)[0]) \
                if indep_teacher is not None else None
            src_probs_indep = src_probs_indep_all[:, attribute_index] \
                if src_probs_indep_all is not None else None
            src_probs_celeb = celeb_judge.scores(src_face_256)[:, attribute_index] \
                if celeb_judge is not None else None
            src_id_indep = indep_id.extract(src_face_256) if indep_id is not None else None
            src_probs_cnx = None
            if cnx_judge is not None:
                cnx_judge.pick_range(src_face, torch.sigmoid(attr_teacher(src_face_256)[0])[:, :40])
                src_probs_cnx = cnx_judge.scores(src_face)[:, attribute_index]

            # Inversion gap (once, on the first scale pass only)
            if first_scale:
                if indep_id is not None:
                    real_feat = indep_id.extract(real_256)
                    inv_metrics['inversion_id_indep'].extend(
                        (real_feat * src_id_indep).sum(dim=1).cpu().tolist())
                if lpips_fn is not None:
                    d = lpips_fn(real_256, src_face_256).flatten()
                    inv_metrics['inversion_lpips'].extend(d.cpu().tolist())

            if fid is not None:
                fid.update(((src_face_256 + 1) * 0.5).clamp(0, 1), real=True)

            for local_idx in range(len(args.attribute_index)):
                attr_name = ATTR_NAMES.get(args.attribute_index[local_idx],
                                           f'attr{args.attribute_index[local_idx]}')

                _direction = _eval_direction(args, src_probs_clip, local_idx, src_probs_indep,
                                             src_probs_teacher)

                def _edit(scale):
                    return edit_single_attribute(
                        prior, conditioner, G, id_criterion,
                        img, latent, attr_cond, id_cond,
                        local_idx, scale, direction_bank,
                        attr_global_idx=args.attribute_index[local_idx],
                        bypass_glasses_direction_bank=args.bypass_glasses_direction_bank,
                        face_parser=composite_face_parser,
                        composite_method=args.composite_method,
                        composite_blur_sigma=args.composite_blur_sigma,
                        composite=args.composite_face_region,
                        direction=_direction,
                    )

                # Direction the edit actually takes: the given one, else the
                # conditioner's reading of the source (edit_single_attribute's
                # is_rm = src > 0.5). The stop rule and the closed loop must
                # wait for THIS crossing; reading r34 here instead sent every
                # face on which r34 and the conditioner disagree to the last
                # rung, waiting for a crossing the edit was never heading for.
                _add_edit = (_direction > 0) if _direction is not None \
                    else ~(attr_cond[:, local_idx] > 0.5)
                if closed_loop:
                    _gidx = args.attribute_index[local_idx]
                    _add = _add_edit
                    edited_face, _used = closed_loop_edit(
                        prior, conditioner, G, direction_bank, attr_teacher, latent, attr_cond,
                        id_cond, local_idx, _gidx, _add.to(img.device), args.closed_loop_step,
                        closed_loop, edit_scale, args.img_size)
                    metrics[f'chosen_scale_{attr_name}'].extend(_used.cpu().tolist())
                elif adaptive:
                    # Per-face edit strength: walk up the ladder and keep, for
                    # each face, the FIRST scale at which the training teacher
                    # (r34, not the R50 judge that scores the result; the
                    # ConvNeXt with --stop_judge cnx) sees the
                    # edit done by `edit_scale` (= the teacher margin here).
                    # Easy faces stop early and keep their identity; faces a
                    # fixed scale leaves unedited ("still" failures) get more.
                    # Faces that never get there keep the largest scale.
                    _gidx = args.attribute_index[local_idx]
                    _add = _add_edit.to(img.device)
                    edited_face, _done = None, torch.zeros(B, dtype=torch.bool, device=img.device)
                    # Rungs past the ladder (--adaptive_gains) keep the largest
                    # scale and lengthen its edit instead (see set_edit_gain).
                    _chosen = torch.full((B,), float(rung_vals[-1]), device=img.device)
                    try:
                        for _k, (_sc, _gain) in enumerate(rungs):
                            set_edit_gain(_gain)
                            _ef = _edit(_sc)
                            _ef_256 = resize_for_judge(_ef, (256, 256))
                            _pt = cnx_judge.scores(_ef)[:, _gidx] if stop_cnx \
                                else torch.sigmoid(attr_teacher(_ef_256)[0])[:, _gidx]
                            _ok = torch.where(_add, _pt > 0.5 + edit_scale, _pt < 0.5 - edit_scale)
                            _take = (~_done) & (_ok | (_k == len(rungs) - 1))
                            if edited_face is None:
                                edited_face = _ef.clone()
                            edited_face[_take] = _ef[_take]
                            _chosen[_take] = float(rung_vals[_k])
                            _done |= _take
                            if bool(_done.all()):
                                break
                    finally:
                        set_edit_gain(base_gain)
                    metrics[f'chosen_scale_{attr_name}'].extend(_chosen.cpu().tolist())
                else:
                    edited_face = _edit(edit_scale)
                edited_256 = resize_for_judge(edited_face, (256, 256))

                edit_id_arc = F.normalize(id_criterion.extract_features(edited_256), dim=1)
                edit_probs_teacher = torch.sigmoid(attr_teacher(edited_256)[0])[:, attribute_index]
                edit_probs_clip = clip_judge.scores(edited_256) if clip_judge is not None else None
                if glasses_parser is not None and edit_probs_clip is not None and _glasses_local is not None:
                    edit_probs_clip[:, _glasses_local] = glasses_parser.glasses_prob(edited_256)
                edit_probs_indep_all = torch.sigmoid(indep_teacher(edited_256)[0]) \
                    if indep_teacher is not None else None
                edit_probs_indep = edit_probs_indep_all[:, attribute_index] \
                    if edit_probs_indep_all is not None else None
                edit_probs_celeb = celeb_judge.scores(edited_256)[:, attribute_index] \
                    if celeb_judge is not None else None
                edit_id_indep = indep_id.extract(edited_256) if indep_id is not None else None
                edit_probs_cnx = cnx_judge.scores(edited_face)[:, attribute_index] \
                    if cnx_judge is not None else None
                lpips_d = lpips_fn(src_face_256, edited_256).flatten() \
                    if lpips_fn is not None else None
                bg_d = None
                if bg_parser is not None:
                    from common.face_parser import FACE_CLASSES
                    from common.region_stat_loss import dilate_mask
                    _head = dilate_mask(torch.maximum(
                        bg_parser.get_region_mask(src_face_256, FACE_CLASSES, blur_sigma=0),
                        bg_parser.get_region_mask(edited_256, FACE_CLASSES, blur_sigma=0)), 4)
                    _out = 1.0 - _head
                    bg_d = (((edited_256 - src_face_256).pow(2) * _out).sum((1, 2, 3))
                            / (_out.sum((1, 2, 3)) * 3).clamp(min=1e-6))

                if fid is not None:
                    fid.update(((edited_256 + 1) * 0.5).clamp(0, 1), real=False)

                for b in range(B):
                    # ── Attribute accuracy per judge (each judge defines its own
                    #    clear-source mask from its own source score) ───────────
                    judge_sets = [('teacher', src_probs_teacher, edit_probs_teacher)]
                    if src_probs_clip is not None:
                        judge_sets.append(('clip', src_probs_clip, edit_probs_clip))
                    if src_probs_indep is not None:
                        judge_sets.append(('indep', src_probs_indep, edit_probs_indep))
                    if src_probs_celeb is not None:
                        judge_sets.append(('celeb', src_probs_celeb, edit_probs_celeb))
                    if src_probs_cnx is not None:
                        judge_sets.append(('cnx', src_probs_cnx, edit_probs_cnx))
                        # Is the ConvNeXt fooled where r34 is? On faces all three
                        # read as clear sources on the same side, record whether
                        # each calls the edit done.
                        if src_probs_indep is not None:
                            _ss = [sp[b, local_idx].item() for sp in
                                   (src_probs_teacher, src_probs_indep, src_probs_cnx)]
                            if all(is_clear(v) for v in _ss) and len({v > 0.5 for v in _ss}) == 1:
                                metrics[f'cnx_vs_{attr_name}'].append(tuple(
                                    bool(strict_success(sv, ep[b, local_idx].item(), args.success_margin))
                                    for sv, ep in zip(_ss, (edit_probs_teacher, edit_probs_indep,
                                                            edit_probs_cnx))))

                    any_clear = False
                    for jname, sp, ep in judge_sets:
                        s = sp[b, local_idx].item()
                        e = ep[b, local_idx].item()
                        if not is_clear(s):
                            continue
                        any_clear = True
                        _succ = float(strict_success(s, e, args.success_margin))
                        metrics[f'acc_{jname}_{attr_name}'].append(_succ)
                        # Direction split: source lacks the attribute -> this
                        # edit ADDS it; source has it -> this edit REMOVES it.
                        # Aggregate accuracy can hide a large asymmetry (e.g.
                        # glasses removal easy, glasses addition hard).
                        _dir = 'add' if s < 0.5 else 'rm'
                        metrics[f'acc_{jname}_{attr_name}_{_dir}'].append(_succ)
                        if jname == 'teacher':
                            metrics[f'acc_lenient_{attr_name}'].append(
                                float(lenient_success(s, e)))
                        _delta = (e - s) if s < 0.5 else (s - e)   # signed toward target
                        metrics[f'delta_{jname}_{attr_name}'].append(_delta)
                        # How far the edit got on samples the strict test calls
                        # failures: "moved but did not cross 0.5" (judge/label
                        # strictness) vs "did not move" (model/direction).
                        if not _succ:
                            metrics[f'fail_delta_{jname}_{attr_name}_{_dir}'].append(_delta)
                        # Leakage on non-target attributes, same judge
                        for other_idx in range(len(args.attribute_index)):
                            if other_idx == local_idx:
                                continue
                            metrics[f'leak_{jname}_{attr_name}'].append(
                                abs(ep[b, other_idx].item() - sp[b, other_idx].item()))

                    if consensus_on:
                        _model_adds = bool(_add_edit[b])
                        _s2, _e2 = (src_probs_clip, edit_probs_clip) if cons_second == 'clip' \
                            else (src_probs_indep, edit_probs_indep)
                        record_consensus(
                            metrics, attr_name,
                            _s2[b, local_idx].item(), _e2[b, local_idx].item(),
                            src_probs_celeb[b, local_idx].item(), edit_probs_celeb[b, local_idx].item(),
                            _model_adds, args.success_margin,
                            id_indep=((src_id_indep[b] * edit_id_indep[b]).sum().item()
                                      if edit_id_indep is not None else None),
                            id_arc=F.cosine_similarity(src_id_arc[b:b+1], edit_id_arc[b:b+1]).item(),
                            lpips=lpips_d[b].item() if lpips_d is not None else None)

                    # ── Side effects on all 40 attributes (--leak40) ─────────
                    # What ELSE the edit changed, read by the independent
                    # classifier: signed probability change per attribute, and
                    # whether an attribute whose source score was clear crossed
                    # 0.5. Split by direction, since e.g. lipstick rises in
                    # male->female and falls in female->male and would cancel.
                    if getattr(args, 'leak40', False) and src_probs_indep_all is not None:
                        _st = src_probs_indep[b, local_idx].item()
                        if is_clear(_st):
                            # The classifier emits more than the 40 CelebA
                            # attributes (age outputs follow them); keep the 40.
                            _n40 = len(CELEBA_ALL_ATTRS)
                            _sa = src_probs_indep_all[b, :_n40].float().cpu()
                            _ea = edit_probs_indep_all[b, :_n40].float().cpu()
                            _clr = (_sa > 0.65) | (_sa < 0.35)
                            _ok = strict_success(_st, edit_probs_indep[b, local_idx].item(),
                                                 args.success_margin)
                            leak40[f'{attr_name}_{"add" if _st < 0.5 else "rm"}'].append(
                                (_ea - _sa, ((_sa > 0.5) != (_ea > 0.5)) & _clr, _clr, bool(_ok)))

                    if not any_clear:
                        continue

                    # ── Identity ──────────────────────────────────────────────
                    metrics[f'id_arc_{attr_name}'].append(
                        F.cosine_similarity(src_id_arc[b:b+1], edit_id_arc[b:b+1]).item())
                    if edit_id_indep is not None:
                        metrics[f'id_indep_{attr_name}'].append(
                            (src_id_indep[b] * edit_id_indep[b]).sum().item())

                    # ── Perceptual distance recon -> edit ─────────────────────
                    if lpips_d is not None:
                        metrics[f'lpips_{attr_name}'].append(lpips_d[b].item())
                    if bg_d is not None:
                        metrics[f'bg_mse_{attr_name}'].append(bg_d[b].item())

            sample_count += B

        # ── Print & collect ────────────────────────────────────────────────
        scale_summary = {'num_samples': sample_count}
        print(f'\n  {sample_count} samples evaluated  '
              f'(strict success = cross 0.5±{args.success_margin})')
        header = (f'  {"Attribute":<12} {"ID_arc*":>8} {"ID_ind↑":>8} '
                  f'{"AccT*":>8} {"AccCLIP↑":>9} {"AccInd↑":>8} {"AccCeleb↑":>9} '
                  f'{"LPIPS↓":>8} {"LeakCLIP↓":>10}')
        print(header)
        print(f'  {"-" * (len(header) - 2)}')

        attr_names = [ATTR_NAMES.get(i, f'attr{i}') for i in args.attribute_index]
        for attr_name in attr_names:
            row = {}
            for key, pct in [
                (f'id_arc_{attr_name}', False),
                (f'id_indep_{attr_name}', False),
                (f'acc_teacher_{attr_name}', True),
                (f'acc_lenient_{attr_name}', True),
                (f'acc_clip_{attr_name}', True),
                (f'acc_indep_{attr_name}', True),
                (f'acc_celeb_{attr_name}', True),
                (f'acc_cnx_{attr_name}', True),
                (f'delta_teacher_{attr_name}', False),
                (f'delta_clip_{attr_name}', False),
                (f'delta_indep_{attr_name}', False),
                (f'delta_celeb_{attr_name}', False),
                (f'lpips_{attr_name}', False),
                (f'leak_teacher_{attr_name}', False),
                (f'leak_clip_{attr_name}', False),
                (f'bg_mse_{attr_name}', False),
            ]:
                row[key.replace(f'_{attr_name}', '')] = _summ(metrics[key])
            scale_summary[attr_name] = row
            print(f'  {attr_name:<12} '
                  f'{_fmt(row["id_arc"])}'
                  f'{_fmt(row["id_indep"])} '
                  f'{_fmt(row["acc_teacher"], pct=True)} '
                  f'{_fmt(row["acc_clip"], pct=True)}  '
                  f'{_fmt(row["acc_indep"], pct=True)} '
                  f'{_fmt(row["acc_celeb"], pct=True)} '
                  f'{_fmt(row["lpips"])} '
                  f'{_fmt(row["leak_clip"])}')

        print(f'  (* = same model as the training loss; reference only, '
              f'inflated by construction)')
        if bg_parser is not None:
            print('  Background change (bg_mse, outside face+hair, lower = untouched): ' + '  '.join(
                f'{a} {scale_summary[a]["bg_mse"]["mean"]:.4f}' for a in attr_names
                if scale_summary[a].get('bg_mse')))

        # ── Add/remove direction breakdown (CLIP judge) ────────────────────
        # The aggregate accuracy can hide a big asymmetry between adding an
        # attribute and removing it (especially for object-like attributes
        # such as eyeglasses).
        print(f'  Direction split (AccCLIP): add = source lacks attr, rm = source has attr')
        for attr_name in attr_names:
            _a = _summ(metrics[f'acc_clip_{attr_name}_add'])
            _r = _summ(metrics[f'acc_clip_{attr_name}_rm'])
            _a_txt = f'{_a["mean"]*100:5.1f}% (n={_a["n"]})' if _a else '   --'
            _r_txt = f'{_r["mean"]*100:5.1f}% (n={_r["n"]})' if _r else '   --'
            print(f'    {attr_name:<12} add: {_a_txt}   rm: {_r_txt}')
            scale_summary[attr_name]['acc_clip_add'] = _a
            scale_summary[attr_name]['acc_clip_rm'] = _r

        for jname, label, present in (('indep', 'AccInd', indep_teacher is not None),
                                      ('celeb', 'AccCeleb', celeb_judge is not None),
                                      ('cnx', 'AccCnx', cnx_judge is not None)):
            if not present:
                continue
            print(f'  Direction split ({label}): add = source lacks attr, rm = source has attr')
            for attr_name in attr_names:
                _a = _summ(metrics[f'acc_{jname}_{attr_name}_add'])
                _r = _summ(metrics[f'acc_{jname}_{attr_name}_rm'])
                _a_txt = f'{_a["mean"]*100:5.1f}% (n={_a["n"]})' if _a else '   --'
                _r_txt = f'{_r["mean"]*100:5.1f}% (n={_r["n"]})' if _r else '   --'
                print(f'    {attr_name:<12} add: {_a_txt}   rm: {_r_txt}')
                scale_summary[attr_name][f'acc_{jname}_add'] = _a
                scale_summary[attr_name][f'acc_{jname}_rm'] = _r

        # ── Progress among failures ───────────────────────────────────────
        # Strict success needs the judge's probability to CROSS 0.5. A sample
        # that went 0.05 -> 0.45 is a failure here although the edit visibly
        # worked, so split the failures by how far they got.
        for jname, label, present in (('indep', 'AccInd', indep_teacher is not None),
                                      ('clip', 'AccCLIP', True)):
            if not present:
                continue
            print(f'  Failures by progress ({label}): "near" = moved >= {NEAR_DELTA:.2f} toward '
                  f'the target without crossing, "still" = moved < {STILL_DELTA:.2f}')
            for attr_name in attr_names:
                cells = []
                for _dir in ('add', 'rm'):
                    d = metrics[f'fail_delta_{jname}_{attr_name}_{_dir}']
                    if not d:
                        cells.append(f'{_dir}: no failures')
                        continue
                    arr = np.asarray(d)
                    prog = {'n_fail': int(arr.size), 'mean_delta': float(arr.mean()),
                            'near': float((arr >= NEAR_DELTA).mean()),
                            'still': float((arr < STILL_DELTA).mean())}
                    scale_summary[attr_name][f'fail_progress_{jname}_{_dir}'] = prog
                    cells.append(f'{_dir}: n={prog["n_fail"]:<3} dP={prog["mean_delta"]:+.2f} '
                                 f'near {prog["near"] * 100:4.0f}% still {prog["still"] * 100:4.0f}%')
                print(f'    {attr_name:<12} ' + '   '.join(cells))

        if cnx_judge is not None and indep_teacher is not None:
            print('  ConvNeXt vs r34 (teacher) vs R50 (AccInd), faces all three read as clear sources:\n'
                  '    fooled = r34 says done, R50 says not: share the ConvNeXt also calls done '
                  '(low = not fooled like r34)\n'
                  '    missed = r34 says not, R50 says done: share the ConvNeXt calls done\n'
                  '    agree = same verdict as R50 / as r34, over all such faces')
            for attr_name in attr_names:
                rows = metrics.get(f'cnx_vs_{attr_name}')
                if not rows:
                    continue
                arr = np.asarray(rows, dtype=bool)
                t, i, c = arr[:, 0], arr[:, 1], arr[:, 2]
                fooled, missed = t & ~i, ~t & i
                cv = {'n': int(len(arr)),
                      'n_fooled': int(fooled.sum()), 'cnx_done_on_fooled':
                          float(c[fooled].mean()) if fooled.any() else None,
                      'n_missed': int(missed.sum()), 'cnx_done_on_missed':
                          float(c[missed].mean()) if missed.any() else None,
                      'cnx_agree_r50': float((c == i).mean()), 'cnx_agree_r34': float((c == t).mean()),
                      'r34_agree_r50': float((t == i).mean())}
                scale_summary[attr_name]['cnx_vs'] = cv
                _p = lambda v: '   --' if v is None else f'{v * 100:4.0f}%'
                print(f'    {attr_name:<12} n={cv["n"]:<4} fooled n={cv["n_fooled"]:<3} '
                      f'cnx done {_p(cv["cnx_done_on_fooled"])}   missed n={cv["n_missed"]:<3} '
                      f'cnx done {_p(cv["cnx_done_on_missed"])}   agree R50 {_p(cv["cnx_agree_r50"])} '
                      f'r34 {_p(cv["cnx_agree_r34"])}  (r34~R50 {_p(cv["r34_agree_r50"])})')

        if consensus_on:
            _cons_attr, _cons_overall = summarize_consensus(metrics, attr_names)
            for attr_name in attr_names:
                scale_summary[attr_name]['consensus'] = _cons_attr[attr_name]
            scale_summary['consensus_overall'] = _cons_overall

        if leak40:
            top_n = int(getattr(args, 'leak40_top', 6))
            print(f'  Side effects on all 40 attributes (AccInd judge): top {top_n} by mean |dP|, '
                  f'shown as signed mean dP (flip% = clear sources that crossed 0.5)')
            for attr_name in attr_names:
                gidx = args.attribute_index[attr_names.index(attr_name)]
                for _dir in ('add', 'rm'):
                    rows = leak40.get(f'{attr_name}_{_dir}')
                    if not rows:
                        continue
                    others = [j for j in range(rows[0][0].shape[0]) if j != gidx]

                    def _stats(sel):
                        D = torch.stack([r[0] for r in sel])
                        FL = torch.stack([r[1] for r in sel]).float()
                        CL = torch.stack([r[2] for r in sel]).float()
                        return D.mean(0), D.abs().mean(0), FL.sum(0) / CL.sum(0).clamp(min=1)

                    mean_d, abs_d, flip = _stats(rows)
                    ok_rows = [r for r in rows if r[3]]
                    # Side effects of SUCCESSFUL edits only: a setting that barely
                    # edits (low success) also barely changes anything else, so
                    # comparing all-sample averages across settings with different
                    # success rates rewards doing nothing. Ranked on these when
                    # there are enough successes.
                    if len(ok_rows) >= 5:
                        s_mean, s_abs, s_flip = _stats(ok_rows)
                    else:
                        s_mean = s_abs = s_flip = None
                    rank_mean, rank_abs, rank_flip = (s_mean, s_abs, s_flip) if s_abs is not None \
                        else (mean_d, abs_d, flip)
                    order = sorted(others, key=lambda j: -rank_abs[j].item())
                    cells = ', '.join(f'{CELEBA_ALL_ATTRS[j]} {rank_mean[j]:+.2f} ({rank_flip[j] * 100:.0f}%)'
                                      for j in order[:top_n])
                    succ_txt = (f', successful n={len(ok_rows)} mean|dP| others {s_abs[others].mean():.3f}'
                                if s_abs is not None else f', successful n={len(ok_rows)} (too few)')
                    print(f'    {attr_name:<12} {_dir} (all n={len(rows)} mean|dP| others '
                          f'{abs_d[others].mean():.3f}{succ_txt}): '
                          f'{"[successful] " if s_abs is not None else "[all] "}{cells}')

                    def _per(m, a, f):
                        return {CELEBA_ALL_ATTRS[j]: {'mean': float(m[j]), 'abs': float(a[j]),
                                                      'flip': float(f[j])} for j in range(len(m))}
                    scale_summary.setdefault(attr_name, {})[f'leak40_{_dir}'] = {
                        'n': len(rows), 'n_success': len(ok_rows),
                        'mean_abs_others': float(abs_d[others].mean()),
                        'mean_abs_others_success': (float(s_abs[others].mean())
                                                    if s_abs is not None else None),
                        'per_attr': _per(mean_d, abs_d, flip),
                        'per_attr_success': _per(s_mean, s_abs, s_flip) if s_abs is not None else None,
                    }

        if adaptive or closed_loop:
            print(('  Closed-loop steps used per face (training-teacher stop rule; '
                   '"at max" = never reached the margin, kept the last step):') if closed_loop else
                  (f'  Chosen edit_scale per face ({"ConvNeXt" if stop_cnx else "training-teacher"} stop rule; '
                   '"at max" = never reached the margin, kept the largest scale):'))
            for attr_name in attr_names:
                cs = metrics.get(f'chosen_scale_{attr_name}')
                if not cs:
                    continue
                arr = np.asarray(cs)
                # chosen scales come back as float32: 0.7 / 0.85 never compare equal
                hist = '  '.join(f'{sc:g}:{np.isclose(arr, sc, atol=1e-4).mean() * 100:.0f}%'
                                 for sc in rung_vals)
                at_max = np.isclose(arr, rung_vals[-1], atol=1e-4).mean() * 100
                print(f'    {attr_name:<12} mean {arr.mean():.2f}  at max {at_max:4.1f}%   {hist}')
                scale_summary.setdefault(attr_name, {})['chosen_scale'] = _summ(cs)

        # Overall (independent judges only, so the headline number is honest)
        ovr = {}
        for prefix, label in [('id_indep_', 'id_indep'),
                              ('acc_clip_', 'acc_clip'),
                              ('acc_indep_', 'acc_indep'),
                              ('acc_celeb_', 'acc_celeb'),
                              ('acc_cnx_', 'acc_cnx'),
                              ('lpips_', 'lpips'),
                              ('id_arc_', 'id_arc'),
                              ('acc_teacher_', 'acc_teacher')]:
            # the per-attribute key only: '<prefix><attr>_add' / '_rm' hold the same
            # samples again (they used to be counted twice in 'n')
            vals = [v for a in args.attribute_index
                    for v in metrics.get(prefix + ATTR_NAMES.get(a, f'attr{a}'), [])]
            ovr[label] = _summ(vals)
        scale_summary['overall'] = ovr
        id_show = ovr['id_indep'] if ovr['id_indep'] else ovr['id_arc']
        # Headline accuracy: the independent evaluation classifier
        # (--independent_attr_weights, e.g. the ResNet-50 CelebA-HQ judge the
        # SDFlow protocol uses) when given, else the CelebA ResNet-18, else
        # CLIP, else the training teacher.
        acc_label, acc_show = next(
            ((lbl, ovr[k]) for k, lbl in (('acc_indep', 'Ind'), ('acc_celeb', 'Celeb'),
                                          ('acc_clip', 'CLIP'), ('acc_teacher', 'teacher'))
             if ovr[k]), ('--', None))
        print(f'  {"-" * 55}')
        print(f'  {"Overall":<12} ID(ind or arc): {_fmt(id_show)}  '
              f'Acc({acc_label}): {_fmt(acc_show, pct=True)}')

        if fid is not None:
            fid_val = float(fid.compute().item())
            scale_summary['fid_edit_vs_recon'] = fid_val
            print(f'  FID (edited vs source recon): {fid_val:.2f}')

        all_results[str(edit_scale)] = scale_summary

    # ── Accuracy at matched identity ──────────────────────────────────────
    # Models trained with different edit magnitudes land at different ID for
    # the same scale, so compare accuracy at the SAME ID_ind, linearly
    # interpolated between the evaluated scales (never extrapolated).
    matched = _accuracy_at_matched_id(all_results, args)
    if matched:
        all_results['acc_at_id'] = matched

    # ── Inversion-gap reference ────────────────────────────────────────────
    if inv_metrics:
        inv_summary = {k: _summ(v) for k, v in inv_metrics.items()}
        all_results['inversion_gap'] = inv_summary
        print(f'\n  Inversion gap (real image vs reconstruction, before any edit):')
        for k, s in inv_summary.items():
            if s is not None:
                print(f'    {k}: mean={s["mean"]:.4f}  p10={s["p10"]:.4f}  p90={s["p90"]:.4f}')
        print('  -> edited-image identity/LPIPS can never beat this ceiling; '
              'compare edit metrics against it, not against 1.0/0.0.')

    # ── Save JSON ──────────────────────────────────────────────────────────
    out_path = args.out_json or os.path.join(
        args.checkpoint_dir,
        f'eval_v2_step{args.step}_n{args.num_samples}'
        + (f'_off{args.sample_offset}' if args.sample_offset else '')
        + (f'_bank{args.bank_mode}' if getattr(args, 'bank_mode', 'replace') != 'replace' else '')
        + (f'_mix{args.bank_mix:g}' if getattr(args, 'bank_mix', None) is not None else '')
        + ('_cons' if getattr(args, 'consensus', False) else '')
        + (f'_rs{args.eval_resize}' if getattr(args, 'eval_resize', 'nearest') != 'nearest' else '')
        + (f'_et{args.edit_target}' if getattr(args, 'edit_target', 'mirror') != 'mirror' else '')
        + ('_learned' if getattr(args, 'scale_by_learned', False) else '')
        + ('_clamp' if getattr(args, 'clamp_edit_target', False) else '')
        + ('_cnx' if getattr(args, 'cnx_judge_weights', None) else '')
        + ('_stopcnx' if getattr(args, 'stop_judge', 'teacher') == 'cnx' else '')
        + '.json',
    )
    # The default name only encodes step and sample count, so a second eval of
    # the same checkpoint (other scales, other --edit_direction) used to
    # overwrite the first. Keep the old file instead of destroying it.
    if os.path.exists(out_path):
        stamp = time.strftime('%Y%m%d_%H%M%S', time.localtime(os.path.getmtime(out_path)))
        kept = f'{os.path.splitext(out_path)[0]}_prev{stamp}.json'
        os.replace(out_path, kept)
        print(f'(existing {os.path.basename(out_path)} kept as {os.path.basename(kept)})')
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f'\nResults saved → {out_path}')


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    """The evaluate_sdflow.py CLI, also used by scripts that load a checkpoint
    the same way (scripts/eval_multi_attr.py adds its own options on top)."""
    parser = argparse.ArgumentParser()

    # Required
    parser.add_argument('--checkpoint_dir', required=True,
                        help='e.g. ./output/SDFlow/v13_stratified_k4')
    parser.add_argument('--step', type=int, default=None,
                        help='Checkpoint step (default: auto-detect latest)')

    # Data
    parser.add_argument('--index_file',   default='./data/ffhq.txt')
    parser.add_argument('--image_root',   default='data/FFHQ')
    parser.add_argument('--latent_file',  default='./data/ffhq_e4e_latents.pth')
    parser.add_argument('--preds_file',   default='./data/ffhq_e4e_preds.pth')
    parser.add_argument('--stygan2_weights', default='./data/stylegan2-ffhq-config-f.pt')
    parser.add_argument('--attribute_weights', default='./data/r34_a40_age_256_classifier.pth')
    parser.add_argument('--direction_bank_path', default=None)
    parser.add_argument('--force_bank_directions', action='store_true',
                        help='Re-inject the direction geometry from --direction_bank_path '
                             'AFTER the checkpoint load, overriding the frozen direction_units '
                             'saved in the checkpoint. Without this, swapping --direction_bank_path '
                             'to a new/spliced bank has NO effect at eval time, because '
                             'direction_units is a registered buffer restored from the checkpoint. '
                             'Use with a bank spliced via --keep_original_norms so the trained '
                             'magnitude_net stays calibrated. Diagnostic only.')

    # Model config (must match training)
    parser.add_argument('--img_size',         type=int,   default=512)
    parser.add_argument('--attribute_index',  nargs='*',  type=int,   default=[15, 20, 39])
    parser.add_argument('--flow_modules',     default='512-512-512-512-512')
    parser.add_argument('--num_blocks',       type=int,   default=1)
    parser.add_argument('--velocity_field',   default='lag_dof')
    parser.add_argument('--id_cond_dim',      type=int,   default=32)
    parser.add_argument('--id_cond_scale',    type=float, default=0.25)
    parser.add_argument('--attr_backbone',    default='resnet50')
    parser.add_argument('--conditioner_backbone', default='resnet',
                        choices=['resnet', 'clip', 'resnet_clip'])
    parser.add_argument('--clip_model', default='ViT-B/32')
    parser.add_argument('--fused_hidden_dim', type=int, default=256)
    parser.add_argument('--lag_gate_hidden_dim', type=int,   default=64)
    parser.add_argument('--lag_gate_init_bias',  type=float, default=-0.5)
    parser.add_argument('--direction_residual_scale', type=float, default=0.05)
    parser.add_argument('--glasses_residual_scale',   type=float, default=0.05,
                        help='Residual scale for eyeglasses (must match training value).')
    parser.add_argument('--bypass_glasses_direction_bank',
                        action=argparse.BooleanOptionalAction,
                        default=False,
                        help='OLD BEHAVIOR (was default True): skip the Direction Bank for '
                             'Eyeglasses only. Off by default so every attribute goes through '
                             'the same pipeline; turning it on mixes two different systems '
                             'into one results table.')
    parser.add_argument('--direction_guided_delta_max_norm', '--guided_delta_max_norm',
                        dest='direction_guided_delta_max_norm', type=float, default=0.0,
                        help='Max norm of the direction bank\'s guided W+ delta (training\'s '
                             '--direction_guided_delta_max_norm). Restored from config.json. '
                             '<=0 = no cap.')
    parser.add_argument('--residual_max_norm', type=float, default=0.0,
                        help='Max norm of the bank\'s residual before scaling (training\'s '
                             '--residual_max_norm, 10 by default there). Restored from config.json; '
                             '<=0 = no cap (a run whose config predates the flag).')
    parser.add_argument('--final_delta_max_norm', type=float, default=0.0,
                        help='Max norm of the whole W+ edit (training\'s --final_delta_max_norm). '
                             'Restored from config.json. <=0 = no cap.')
    parser.add_argument('--no_train_caps', action='store_true',
                        help='Do not apply the three training caps above (eval before they were '
                             'restored edited without them; use this to reproduce those numbers).')
    parser.add_argument('--use_attr_lora', action='store_true',
                        help='Must match training: whether the checkpoint has a per-attribute '
                             'LoRA adapter (see train_sdflow.py --use_attr_lora). Auto-restored '
                             'from config.json if present.')
    parser.add_argument('--attr_lora_rank', type=int, default=4,
                        help='Must match training --attr_lora_rank if --use_attr_lora is set.')
    parser.add_argument('--signed_magnitude_input', action='store_true',
                        help='Must match training --signed_magnitude_input. Auto-restored from '
                             'config.json.')
    parser.add_argument('--magnitude_latent_cond', action='store_true',
                        help='Must match training --magnitude_latent_cond. Auto-restored from '
                             'config.json.')
    parser.add_argument('--edit_direction', default='cond', choices=['cond', 'clip', 'indep', 'teacher'],
                        help="Who decides add vs remove. cond (default, all previous evals): the "
                             "conditioner's reading of the source. clip: the CLIP judge's add/rm "
                             "split that AccCLIP scores the edit against. The conditioner reads "
                             "some CLIP-young faces as old (middle-aged faces, children; 8%% of men "
                             "vs 2%% of women in v34), so under cond they are edited the wrong way "
                             "or barely at all, and fail at any scale. clip measures editing "
                             "ability with the intended direction given, as a user would; report "
                             "it alongside cond, not instead of it. indep: the same, but the "
                             "direction comes from the independent classifier "
                             "(--independent_attr_weights), the judge that scores AccInd. Prefer "
                             "it to clip whenever CLIP misreads the source (scripts/judge_report.py: "
                             "CLIP TNR 60%% on Bangs, 44%% on Young), because a wrong direction "
                             "means no edit and a guaranteed failure. teacher: the training r34's "
                             "reading of the source; uses no evaluation judge.")
    parser.add_argument('--gate_uniform_attrs', nargs='+', type=int, default=None,
                        help="Force these attributes' direction-bank gate uniform at eval (average "
                             "of the slots instead of the trained gate's pick). Diagnostic on a "
                             "checkpoint trained without it; auto-restored for one trained with it.")
    parser.add_argument('--edit_target', default='mirror', choices=['mirror', 'train'],
                        help="What value an edit of strength s asks the flow for. mirror "
                             "(default, all previous evals): src*(1-s)+(1-src)*s. train: "
                             "src+s*(target-src) with training's 0.2/0.8 targets (0.1/0.9 "
                             "Eyeglasses), which stops ambiguous sources being under-edited "
                             "relative to what training taught. See edited_attr_value(). Compare "
                             "checkpoints under the SAME mode.")
    parser.add_argument('--scale_by_learned', action='store_true',
                        help='With --edit_target train: multiply every --eval_scales value by each '
                             'attribute\'s edit strength training had learned at this step '
                             '(attr_scales checkpoint), so 1.0 asks for what training asked for '
                             'and the sweep runs around it. Output name gets _learned.')
    parser.add_argument('--clamp_edit_target', action='store_true',
                        help='Keep the requested attribute value inside [0, 1] (strengths above 1 '
                             'in train mode can ask for slightly less than 0). Output name gets _clamp.')
    # Independent judges
    parser.add_argument('--clip_judge_model', default='ViT-L/14',
                        help='CLIP model for the zero-shot attribute judge. Keep it different '
                             'from --clip_prompt_model used in training (default ViT-B/32) so '
                             'the judge is not the teacher.')
    parser.add_argument('--clip_calibration', default=None,
                        help="Recalibrate the CLIP judge's raw pos/neg softmax score per "
                             "attribute so 0.5 lines up with the real visual boundary instead "
                             "of CLIP's raw tie point, analogous to --glasses_area_thresh for "
                             "the parser judge. Format: 'attr_idx:thresh:sharpness,...', e.g. "
                             "'24:0.42:0.15,33:0.60:0.20'. Fit thresh/sharpness with "
                             "scripts/calibrate_clip_thresh.py on a manually-labeled set.")
    parser.add_argument('--independent_attr_weights', default=None,
                        help='Optional second attribute-classifier checkpoint NOT used during '
                             'training. Strongest form of independent attribute judging.')
    parser.add_argument('--independent_attr_backbone', default='r34',
                        help='Backbone for --independent_attr_weights.')
    parser.add_argument('--conditioner_input', default=None, choices=['photo', 'recon'],
                        help='What the conditioner reads the source attributes off: the photo, or the e4e '
                             'reconstruction G(latent) (the face the flow edits and the judges read). '
                             'Default: what the run was trained with (config.json), photo for older runs. '
                             'Give it to override, e.g. recon on a photo-trained run as a training-free test.')
    parser.add_argument('--ode_solver', default=None,
                        help='How the flow solves its ODE at evaluation (training is unaffected): a torchdiffeq '
                             'method. Default: as trained (dopri5). Adaptive: dopri5, bosh3, adaptive_heun; '
                             'fixed-step (needs --ode_steps): rk4, midpoint, euler. scripts/run_speed_study.sh '
                             'sweeps these against quality.')
    parser.add_argument('--ode_tol', type=float, default=None,
                        help='Adaptive solvers: atol = rtol = this (default: as trained, 1e-5).')
    parser.add_argument('--ode_steps', type=int, default=None,
                        help='Fixed-step solvers: steps over each flow block\'s interval.')
    parser.add_argument('--fast_edit', action='store_true',
                        help='Integrate the latent only, not log p: an edit never uses the log-density, whose '
                             'divergence term costs a backward pass through the velocity net at every '
                             'evaluation (models/flows/odefunc.py). Same ODE for the latent, so the edit agrees '
                             'with the full solve up to the solver tolerance; off by default so the numbers '
                             'reproduce the ones reported so far.')
    parser.add_argument('--ema_weights', action='store_true',
                        help='Load the EMA shadow weights training saves under <run>/save_models_ema/ '
                             '(--ema_decay 0.999, about the last 1000 steps averaged) instead of the live '
                             'weights in save_models/. Same file names, so nothing else changes.')
    parser.add_argument('--celeba_attr_judge_weights',
                        default='./data/celeba_attr_resnet18.pth',
                        help='Path to a CelebAAttrClassifierJudge checkpoint (ResNet18, '
                             'https://github.com/Hawaii0821/FaceAttr-Analysis format). '
                             'A supervised 40-attribute classifier that generalizes to any '
                             'CelebA attribute without per-attribute CLIP prompt/threshold '
                             'tuning. Adds an "AccCeleb" column and becomes the preferred '
                             'headline accuracy number when set. Defaults to a conventional '
                             'path under ./data/ so every eval run picks it up automatically '
                             'once the checkpoint is placed there -- no flag needed on the '
                             'command line, and nothing changes if that file does not exist '
                             '(build_judges() catches the missing file and continues without '
                             'AccCeleb, same as before this default existed). Pass a different '
                             'path, or an empty string to force it off, to override.')
    parser.add_argument('--glasses_judge', default='parser', choices=['clip', 'parser'],
                        help="How to score EYEGLASSES (attr 15). 'clip' = CLIP zero-shot "
                             "(under-detects thin frames; a visual audit showed ~44%% of "
                             "glasses-add edits that visibly had glasses were scored as "
                             "failures). 'parser' = BiSeNet face-parser glasses class (label "
                             "6), a purpose-built pixel-level detector that matches the eye "
                             "far better -- REPLACES CLIP for the glasses cell only; gender/age "
                             "still use CLIP. DEFAULT as of this change: parser, with connected-"
                             "component noise filtering (see GlassesParserJudge/"
                             "--glasses_min_component_frac) so stray segmentation pixels can no "
                             "longer saturate the score. Re-run the dumper to visually confirm "
                             "calibration; pass --glasses_judge clip to restore the old default.")
    parser.add_argument('--face_parser_weights', default='./data/parsing_bisenet.pth',
                        help='BiSeNet weights for --glasses_judge parser and '
                             '--composite_face_region.')
    parser.add_argument('--composite_face_region',
                        action=argparse.BooleanOptionalAction, default=False,
                        help='Training-free post-process: composite the edited face back onto '
                             'the source-RECONSTRUCTION background/hair using the BiSeNet face '
                             'mask (composite_faces), for every '
                             'attribute. Targets the long-standing complaint that gender/age '
                             'edits move far more of the image than intended (global W+ edits '
                             'leak into background/hair) and directly helps both ID score '
                             '(background/hair no longer contaminate the crop) and perceived '
                             'ghosting/artifacts at the face boundary. Zero training risk -- pure '
                             'inference-time compositing. DEFAULT: off -- the Poisson blend leaves '
                             'a visible tonal seam at the face boundary that inflates LPIPS/depresses '
                             'ID scores relative to the raw uncomposited output (confirmed by '
                             're-evaluating the same checkpoint with and without this flag); pass '
                             '--composite_face_region to enable (falls back automatically with a '
                             'warning if --face_parser_weights is unavailable).')
    parser.add_argument('--composite_method', default='poisson', choices=['alpha', 'poisson'],
                        help="'alpha' (default) feather-blends by mask weight -- fast, but a "
                             "visible seam shows wherever the edited face's brightness/color "
                             "differs from the background at the boundary (a wider "
                             "--composite_blur_sigma only smooths the seam's SHAPE, not the "
                             "color mismatch that causes it). 'poisson' uses gradient-domain "
                             "blending (cv2.seamlessClone) instead, which matches boundary "
                             "illumination directly and removes that seam; slower (runs "
                             "per-sample on CPU) but recommended if 'alpha' shows a visible ring.")
    parser.add_argument('--composite_blur_sigma', type=float, default=15,
                        help='Feather width for --composite_method alpha. Ignored for poisson.')
    parser.add_argument('--glasses_area_thresh', type=float, default=0.0010,
                        help='Glasses-pixel area fraction at which the parser judge outputs '
                             '0.5 (present/absent boundary). Lower = more sensitive to thin '
                             'frames. Calibrate against the dumper.')
    parser.add_argument('--glasses_area_sharpness', type=float, default=0.5,
                        help='Relative width of the parser presence sigmoid; smaller = sharper '
                             '(more binary) present/absent decision.')
    parser.add_argument('--glasses_min_component_frac', type=float, default=0.00015,
                        help='Connected components of the BiSeNet glasses mask smaller than '
                             'this fraction of the 512x512 image are dropped before computing '
                             'the area fraction, so a handful of stray mislabeled pixels cannot '
                             'saturate the score on their own. Default ~39px; raise if the dumper '
                             'still shows noise-driven false positives, lower if it is dropping '
                             'real thin-frame detections.')
    parser.add_argument('--id_indep_pretrained', default='casia-webface',
                        choices=['casia-webface', 'vggface2'],
                        help='Pretrained weights for the facenet-pytorch id_indep judge. '
                             'Default casia-webface differs from the vggface2 weights that '
                             'common/id_loss.py falls back to when insightface is unavailable '
                             '(the common case in this repo), so id_indep is not a literal '
                             'duplicate of id_arc. Still the same architecture either way -- '
                             'see IndependentIDJudge docstring.')
    parser.add_argument('--ignore_run_config', action='store_true',
                        help='Do not auto-load model-structure flags from the run\'s '
                             'config.json (written by train_sdflow.py). By default the '
                             'saved config wins over CLI defaults; explicit CLI flags '
                             'always win over both.')
    parser.add_argument('--bank_mode', default='replace',
                        choices=['replace', 'anneal', 'prior', 'flow_magnitude'],
                        help='How the direction bank combines with the flow (see train_sdflow.py '
                             '--bank_mode). Restored from config.json; pass it explicitly to '
                             'evaluate the same weights under another rule -- "prior" = pure '
                             'flow_delta, i.e. what the flow does on its own.')
    parser.add_argument('--bank_mix', type=float, default=None,
                        help='anneal mode: bank weight (1=all bank, 0=all flow). Default: the '
                             'value the training schedule had at --step.')
    parser.add_argument('--bank_mix_start', type=float, default=1.0,
                        help='anneal schedule, restored from config.json.')
    parser.add_argument('--bank_mix_end', type=float, default=0.0,
                        help='anneal schedule, restored from config.json.')
    parser.add_argument('--bank_anneal_start_step', type=int, default=0,
                        help='anneal schedule, restored from config.json.')
    parser.add_argument('--bank_anneal_steps', type=int, default=20000,
                        help='anneal schedule, restored from config.json.')
    parser.add_argument('--age_fine_layer_scale', type=float, default=None,
                        help='Scale the age (attr 39) direction layers [age_fine_layer_start:18] '
                             'by this factor at eval time (e.g. 0.0 to zero them out). Default: '
                             'not applied (training never damps them; 1.0 is the same). '
                             'Diagnostic for the confirmed color-cast artifact living in the '
                             'age direction fine layers -- but a blanket cut at layer 4 also '
                             'kills real aging signal (500-sample eval: rm-direction AccCLIP '
                             '76%%->17%%), so narrow the range with --age_fine_layer_start.')
    parser.add_argument('--age_fine_layer_start', type=int, default=10,
                        help='First W+ layer index (0-17) affected by the age fine-layer '
                             'color-cast mitigation (see load_models). The reg_loss_fine '
                             'grouping used elsewhere in this codebase starts at layer 4, but '
                             'that boundary was shown to also cut into real aging signal '
                             '(rm-direction AccCLIP 76%%->17%%); default 10 targets only the '
                             'very last, most texture/color-dominated layers.')
    parser.add_argument('--report_id_at', nargs='*', type=float, default=[0.80],
                        help='After all --eval_scales, report each judge\'s accuracy at these '
                             'ID_ind values, interpolated between scales (needs >=2 scales).')
    parser.add_argument('--eval_resize', default='nearest', choices=['nearest', 'area', 'bilinear'],
                        help='How images are downsampled before the judges (1024 -> 256). nearest '
                             '(default, what every earlier eval used) keeps 1 pixel in 16, so the '
                             'judges read aliased images; area averages each block, like the real '
                             'photos\' Resize. Changes every judge number: compare runs only under '
                             'the same mode. Output name gets an _rs<mode> suffix.')
    parser.add_argument('--success_margin', type=float, default=0.0,
                        help='Strict success requires the edited score to cross 0.5 by this '
                             'margin. 0.0 = just cross the decision boundary.')
    parser.add_argument('--compute_fid', action=argparse.BooleanOptionalAction, default=True,
                        help='Compute FID (edited vs source reconstructions). On by default so '
                             'every eval run reports it without remembering the flag; pass '
                             '--no-compute_fid to skip (e.g. a quick smoke-test eval). Needs '
                             'torchmetrics + torch-fidelity -- build_fid() catches ImportError '
                             'and continues without FID, printing a WARN, so a missing '
                             'dependency does not crash the rest of eval.')

    # Eval config
    parser.add_argument('--batch',        type=int,   default=4)
    parser.add_argument('--num_samples',  type=int,   default=500)
    parser.add_argument('--sample_offset', type=int, default=0,
                        help='Skip the first N test faces. The first 500 (offset 0) are the '
                             'development set every comparison so far used; --sample_offset 500 '
                             'gives the next 500, held out for the final report only.')
    parser.add_argument('--consensus_second', default='clip', choices=['clip', 'indep'],
                        help='The judge --consensus pairs with the CelebA classifier: clip (CLIP / '
                             'glasses parser, default, all previous evals) or indep '
                             '(--independent_attr_weights, e.g. the R50). AccBoth then means CelebA '
                             'AND that judge; results keep its own key (acc_clip / acc_indep).')
    parser.add_argument('--consensus', action='store_true',
                        help='Also score every edit on the CONSENSUS subset: sources that CLIP '
                             '(the parser for Eyeglasses) and the CelebA classifier both read '
                             'clearly (outside 0.35-0.65) and the same way. Chosen without the '
                             'model, so all checkpoints are scored on the same faces. Reports '
                             'coverage, AccCLIP / AccCeleb / AccBoth (both judges agree the edit '
                             'worked), how often the model was asked to edit the consensus way, '
                             'and AccBoth split by that. Needs both judges. Saved under '
                             '"consensus" per attribute and "consensus_overall"; existing fields '
                             'are unchanged. Output name gets a _cons suffix.')
    parser.add_argument('--leak40', action='store_true',
                        help='Report what ELSE each edit changed: the independent classifier\'s '
                             'signed probability change on all 40 CelebA attributes, per edited '
                             'attribute and direction, with the rate at which clear source '
                             'attributes crossed 0.5. Needs --independent_attr_weights. Saved '
                             'as leak40_add / leak40_rm in the JSON.')
    parser.add_argument('--leak40_top', type=int, default=6,
                        help='How many of the most-changed other attributes to print per edit.')
    parser.add_argument('--out_json', default=None,
                        help='Where to write the results JSON. Default: '
                             '<checkpoint_dir>/eval_v2_step<N>_n<samples>.json; an existing file '
                             'there is renamed (..._prev<timestamp>.json), never overwritten. '
                             'Several runs of the same checkpoint can be combined with '
                             'scripts/merge_eval_scales.py.')
    parser.add_argument('--eval_scales',  nargs='*',  type=float,
                        default=[0.80, 0.85, 0.90, 0.95])
    parser.add_argument('--adaptive_ladder', nargs='*', type=float, default=None,
                        help='Per-face edit strength instead of one fixed scale: for every face '
                             'and attribute, try these edit_scales from small to large and keep '
                             'the first edit the TRAINING teacher (--attribute_weights, r34) '
                             'scores as done by --adaptive_margins; faces that never get there '
                             'keep the largest. The R50 judge, ID and LPIPS then score the kept '
                             'edit as usual. Replaces --eval_scales: the results are keyed by '
                             'margin, one accuracy-vs-identity point per margin, so keep them in '
                             'their own --out_json. Costs up to len(ladder) generations per edit '
                             '(stops early once every face in the batch is done). '
                             'e.g. 0.5 0.7 0.85 1.0 1.25 1.5')
    parser.add_argument('--cnx_judge_weights', default=None,
                        help='The ConvNeXt-B/512 40-attribute classifier, e.g. '
                             './data/convnext_base_a40_512_classifier.pth: one more judge (AccCnx, '
                             'never used in training), plus, with --independent_attr_weights, a '
                             'table of how often it calls an edit done where r34 does and the R50 '
                             'does not (r34 fooled). Output name gets a _cnx suffix.')
    parser.add_argument('--cnx_input_range', default='auto', choices=['auto', '01', 'pm1'],
                        help='Input range the ConvNeXt was trained on; auto picks the one that '
                             'agrees with r34 on the first batch\'s sources (printed).')
    parser.add_argument('--stop_judge', default='teacher', choices=['teacher', 'cnx'],
                        help='Who decides when --adaptive_ladder stops: the r34 training teacher, '
                             'or the ConvNeXt (--cnx_judge_weights). Output name gets _stopcnx.')
    parser.add_argument('--adaptive_gains', nargs='*', type=float, default=None,
                        help='With --adaptive_ladder: extra rungs after the ladder that keep its largest '
                             'scale and lengthen the edit by these factors along its own direction '
                             '(--edit_gain), e.g. 1.3 1.6. For faces still unedited at the top of the '
                             'ladder: a larger edit_scale turns the edit, a longer edit does not. '
                             'Chosen values are reported as scale x gain.')
    parser.add_argument('--edit_gain', type=float, default=None,
                        help='Every W+ edit x this after the final cap (same direction). Default 1.')
    parser.add_argument('--closed_loop_steps', type=int, default=0,
                        help='Feedback-controlled editing instead of one edit (see closed_loop_edit): up '
                             'to this many steps of --closed_loop_step each, re-reading the rendered '
                             'edit after every step (the training teacher r34 for the edited '
                             'attribute, the conditioner for the rest) and stopping a face once the '
                             'teacher crosses 0.5 by the margin. Like --adaptive_ladder the results are '
                             'keyed by --adaptive_margins (one accuracy-vs-identity point each). '
                             'Replaces --eval_scales and --adaptive_ladder. 0 = off.')
    parser.add_argument('--closed_loop_step', type=float, default=0.35,
                        help='With --closed_loop_steps: share of the remaining way to the target end '
                             'each step asks for (a_next = a_now + step * (end - a_now)).')
    parser.add_argument('--adaptive_margins', nargs='*', type=float, default=[0.0, 0.15, 0.3],
                        help='With --adaptive_ladder: stop when the teacher probability is past '
                             '0.5 by this margin in the edit direction. Larger = stronger edits, '
                             'lower ID; each margin is one point of the curve.')
    parser.add_argument('--bg_metric', action='store_true',
                        help='Also report how much each edit changes what is NOT the head: mean '
                             'squared pixel change (images in [-1, 1], 256x256) outside the BiSeNet '
                             'face+hair region (union of source reconstruction and edit, dilated '
                             '4px), per attribute, as "bg_mse". The quantity train_sdflow.py '
                             '--local_region_head penalizes; LPIPS/FID only see it mixed with the '
                             'face change. One extra BiSeNet pass per edited batch.')
    parser.add_argument('--preserve_boundaries', default=None,
                        help='A scripts/fit_attr_boundaries.py output: remove from each edit\'s W+ delta its '
                             'component along the linear boundaries of the CelebA attributes it should not '
                             'change (all 40 minus the edited ones and their PRESERVE40_ALLOW lists), after '
                             'making those normals orthogonal to the edited attributes\' own. Cuts side '
                             'effects; the delta gets smaller, so compare at matched ID. Default off.')
    parser.add_argument('--preserve_strength', type=float, default=1.0,
                        help='With --preserve_boundaries: share of the protected component removed (0-1).')
    parser.add_argument('--preserve_min_auc', type=float, default=0.8,
                        help='With --preserve_boundaries: boundaries with a lower held-out AUC are not used.')
    parser.add_argument('--id_project_gamma', type=float, default=0.0,
                        help='Identity-gradient projection (id_project): remove gamma x the component of each '
                             'W+ edit along the gradient of the TRAINING facenet identity loss, taken at the edited '
                             'point (0 = off, 1 = the whole component). Our model and, in '
                             'scripts/editing_curves.py, every latent-space baseline (not SDFlow, DeltaEdit or '
                             'image editors). Edits get shorter: compare at matched accuracy.')
    parser.add_argument('--id_project_steps', type=int, default=1,
                        help='With --id_project_gamma: projections in a row, the gradient retaken each time.')
    parser.add_argument('--id_project_chunk', type=int, default=4,
                        help='With --id_project_gamma: faces per backward pass through G at 1024 px (memory).')
    parser.add_argument('--id_project_one_sided', action=argparse.BooleanOptionalAction, default=True,
                        help='With --id_project_gamma: remove only a component that RAISES the identity loss '
                             '(default); --no-id_project_one_sided removes it whatever its sign.')
    return parser


if __name__ == '__main__':
    parser = build_parser()
    args = parser.parse_args()
    args = apply_run_config(args)

    # Auto-detect latest step if not specified
    if args.step is None:
        args.step = _latest_step(args.checkpoint_dir)
        if args.step is None:
            raise ValueError(f'No checkpoints found in {args.checkpoint_dir}/save_models/')
        print(f'Auto-detected latest step: {args.step}')

    evaluate(args)
