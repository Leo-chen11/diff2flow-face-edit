"""Editing-accuracy curves in the style of the SDFlow paper's Fig. 4.

For each edit strength, every face is edited one attribute at a time and three
numbers are recorded:

  Editing Accuracy        R50 judge: the edited attribute crossed 0.5 in the
                          requested direction (sources the judge reads clearly)
  Identity Preservation   cosine similarity between edit and source
                          reconstruction: ArcFace (IR-SE50, models/arcface.py,
                          --arcface_weights) as in the SDFlow paper, column
                          id_arc; and the independent facenet (casia-webface),
                          column id_sim_real
  Attribute Preservation  share of the OTHER attributes whose R50 label (>0.5)
                          did not change; only attributes the judge reads
                          clearly on the source count (an ambiguous 0.49 that
                          tips to 0.51 is not a side effect). --preserve_set
                          edited = the run's other edited attributes (as the
                          original SDFlow eval script), all40 = all 39 others.

Sweeping the strength traces one curve per method; "All" is the mean over the
attributes. The CSV has the schema evaluation/plot_strength_curves.py reads,
so several methods go on one figure:

    python evaluation/plot_strength_curves.py \
        --run Ours=<ckpt>/curves_model_s100000.csv \
        --run Linear=<ckpt>/curves_linear_s100000.csv \
        --attributes All --output_dir ./output/curves

Methods (--method):
  model    the checkpoint's edits (evaluate_sdflow.edit_single_attribute), with
           any evaluate_sdflow option, e.g. --edit_gain / --preserve_boundaries
  linear   w + sign * alpha * d with d the mean of the attribute's bank slots
           (the InterFaceGAN-style baseline of scripts/linear_baseline.py);
           --scales are then alphas
  sdflow   SDFlow (github.com/phil329/SDFlow, Li et al.): the released checkpoint, or one trained by
           training/train_sdflow_original.py on any attributes (--sdflow_ckpt_dir holding labeldist-<step>
           and prior-<step>, default step 10000; --sdflow_attrs the attributes it was trained on):
           its attribute estimator reads the face, the flow encodes w under that reading, the edited
           attribute is set to -scale (remove) or 1+scale (add) as in its models/editor.py, and the
           flow is run backwards. It only knows Eyeglasses, Male and Young (--sdflow_attrs), so give
           every method --only_attrs 15 20 39: "All" then averages the same attributes for all of them.
           --scales are the editor's `scale`, e.g. 0 0.25 0.5 1 1.5 2
  interfacegan InterFaceGAN as its official code (scripts/fit_interfacegan.py: linear SVM on the
           top / bottom 2% of the latents by the attribute score, unit normal n in W): every W+
           layer moves by sign * distance * n (--interfacegan_boundaries); --scales are distances,
           e.g. 0.5 1 1.5 2 2.5 3 4 5 6 (the official demo: up to 3)
  boundary an InterFaceGAN-STYLE baseline (not the official fit): w + sign * alpha * sd * n with n the attribute's unit
           normal of a linear W+ boundary (scripts/fit_attr_boundaries.py,
           --boundaries) and sd the spread of the test faces' latents along n,
           so alpha = 2 moves a face two standard deviations across the
           boundary; uses nothing of the checkpoint (but its data paths), so
           it is an external baseline; --scales are then alphas, e.g. 1 2 3 4 5 6
  lt       Latent Transformer (Yao et al., ICCV 2021) retrained on these latents
           (scripts/train_baselines.py lt): w + sign * alpha * F(w); --scales are alphas,
           its training step being alpha ~ 0.5-1, e.g. 0.25 0.5 0.75 1 1.5 2
  adatrans AdaTrans (Huang et al., ICCV 2023; models/adatrans.py): retrained on these latents by
           training/train_adatrans.py, or the official released checkpoints (--adatrans_dir); one
           model per attribute, condition +1 / -1 from the R50 direction; --scales are numbers of
           steps (trained with 10), e.g. 1 2 3 4 5 6 8 10 12 14 16
  gradctrl GradCtrl (Chen et al., ECCV 2022; models/gradctrl.py): the latent classifier retrained
           on these latents by training/train_gradctrl.py, or the official FFHQ release imported by
           it (--gradctrl_dir); the edit walks the masked classifier gradient on the attribute's
           W+ layers; --scales are numbers of steps of 4/9 (the official demo: 9), e.g.
           1 2 3 4 5 6 7 8 9 11 13 15 18
  plugen   PluGeN (Wolczyk et al., AAAI 2022; models/plugen.py) retrained on these latents by
           training/train_plugen.py (--plugen_dir): encode with its NICE flow, write the attribute
           coordinate, decode; --scales are the value written (1 = the end of the label range),
           e.g. 0.25 0.5 0.75 1 1.5 2 3
  deltaedit DeltaEdit (Lyu et al., CVPR 2023; models/deltaedit.py) with the OFFICIAL released face
           model (--deltaedit_dir with net_face.pth and fs3.npy): text-driven, a StyleSpace change
           predicted from the source's CLIP feature and a prompt direction ("face with eyeglasses"
           against "face", ...); --scales multiply that change (1 = the official edit), e.g.
           0.25 0.5 0.75 1 1.5 2 3 4
  idstyle  ID-Style (Mohammadbagheri et al., CVIU 2024; models/idstyle.py) retrained on these latents by
           training/train_idstyle.py (--idstyle_dir): one model for all its attributes, edit
           w + alpha * Delta w_m with the direction +1 / -1 from the R50 reading; --scales are alpha
           (1 = the edit it is trained to make), e.g. 0.25 0.5 0.75 1 1.25 1.5 2 2.5 3
  styleflow StyleFlow (Abdal et al., TOG 2021) retrained on these latents
           (scripts/train_baselines.py styleflow): encode under the r34 readings, move the
           attribute toward its target end by --scales (1 = reach it), decode;
           e.g. 0.25 0.5 0.75 1 1.5 2 3

Judges read G's output downsampled with --eval_resize (default here: area, as
evaluate_sdflow's runs since the resize fix). With the CelebA r18 judge
(--celeba_attr_judge_weights, loaded when the file exists) a second accuracy,
celeb_success, is written too: on faces both judges read clearly and the same
way, did the r18 reading cross 0.5. plot_strength_curves.py --x_metric
celeb_success plots it.

The absolute numbers depend on the judges (R50, facenet), so only curves made
by this script are comparable with each other; the paper's values used other
models and cannot be overlaid.

--sample_offset N (evaluate_sdflow.py's flag) skips the first N test faces: the first 500
are the development set, so the numbers that go in the paper use --sample_offset 500 for
every method. The default CSV name then ends in _off<N>.

Usage:
    python -m scripts.editing_curves \
        --checkpoint_dir ./output/SDFlow/multi_v1_cont20k_ctrl --step 100000 \
        --independent_attr_weights ./data/r50_celebahq_eval.pth \
        --independent_attr_backbone r50 --age_fine_layer_scale 1.0 \
        --method model --scales 0.2 0.4 0.6 0.8 1.0 1.25 1.5 --num_samples 300
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils import data
from tqdm import tqdm

import evaluation.evaluate_sdflow as E
from common.attr_tables import bank_num_k
from evaluation.evaluate_sdflow import (
    ATTR_NAMES, _latest_step, apply_ode_args, apply_run_config, build_optional_judges,
    build_parser, consistent_source, edit_single_attribute, id_project, load_models, resize_for_judge,
)
from models.arcface import ArcFaceJudge
from models.dataset import SDFlowDataset

CLEAR_LO, CLEAR_HI = 0.35, 0.65

# --region_metric "region_preserve": where each attribute is ALLOWED to change (BiSeNet classes:
# 1 skin, 2/3 brows, 4/5 eyes, 6 glasses, 10 nose, 11 mouth, 12/13 lips, 17 hair; the union
# of the source's and the edit's region, dilated by the given pixels at 256 px). Everything
# else -- the rest of the face, hair, ears, neck, background, clothes -- must stay as it was.
# Male and Young change the whole head, so for them only the background/clothes count.
_HEAD = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17]
EDIT_REGIONS = {
    15: ([2, 3, 4, 5, 6, 10], 8),      # Eyeglasses: eyes, brows, glasses, nose bridge
    5:  ([17, 2, 3], 8),               # Bangs: hair and brows (the fringe covers the forehead,
                                       # which the edit's own hair mask then includes)
    31: ([11, 12, 13], 12),            # Smiling: mouth and lips
    20: (_HEAD, 4),                    # Male: the head
    39: (_HEAD, 4),                    # Young: the head
}


def parse_seg(parser, x256):
    """BiSeNet label map (B, 256, 256) of [-1, 1] images, one network pass."""
    import torch.nn.functional as F
    inp = F.interpolate(x256, 512, mode='bilinear', align_corners=False)
    inp = (inp * 0.5 + 0.5 - parser.mean) / parser.std
    seg = parser.net(inp).argmax(dim=1, keepdim=True).float()
    return F.interpolate(seg, (x256.shape[-2], x256.shape[-1]), mode='nearest')


def class_mask(seg, classes):
    return torch.isin(seg, torch.tensor(classes, device=seg.device, dtype=seg.dtype)).float()


def load_photo(ds, index, device):
    """The original photo of test face `index` (the dataset's own file, full resolution) as (1, 3, H, W) in
    [-1, 1]: the reference of --id_reference photo and the input of --images_source photo."""
    path = os.path.join(ds.image_root, ds.image_list[index])
    return (T.functional.to_tensor(Image.open(path).convert('RGB')) * 2 - 1)[None].to(device)


def name(g):
    return ATTR_NAMES.get(g, f'attr{g}')


def linear_directions(bank_path, attribute_index):
    """{attr: (18, 512)} mean of the attribute's bank slots, scaled by the
    observed layer norms (scripts/linear_baseline.py, variant 'single')."""
    from scripts.linear_baseline import build_direction_tables
    bank = torch.load(bank_path, map_location='cpu')
    du, ln = bank['direction_units'].float(), bank['layer_norms'].float()
    if du.ndim == 3:
        du, ln = du.unsqueeze(1), ln.unsqueeze(1)
    K = bank_num_k(bank, default=du.shape[1])
    bank_attrs = [int(a) for a in bank['attribute_index']]
    missing = [a for a in attribute_index if a not in bank_attrs]
    if missing:
        raise SystemExit(f'attributes {missing} are not in the bank {bank_path}')
    raw = (ln.unsqueeze(-1) * du)[[bank_attrs.index(a) for a in attribute_index]]
    tables = build_direction_tables(raw, {}, list(attribute_index), K)
    return {a: tables[a]['single'][0] for a in attribute_index}


def boundary_directions(path, attribute_index, ds, max_faces=2000):
    """{attr: (18, 512)} unit boundary normal times the std of the dataset's
    latents projected on it (scripts/fit_attr_boundaries.py output)."""
    d = torch.load(path, map_location='cpu')
    normals = d['normals'].float().reshape(40, -1)
    files = list(ds.image_list)[:max_faces]
    X = torch.stack([torch.as_tensor(ds._lookup_precomputed(ds.latents, f)).float().reshape(-1)
                     for f in files])
    out = {}
    for a in attribute_index:
        n = normals[a] / normals[a].norm().clamp(min=1e-12)
        sd = float((X @ n).std())
        print(f'[boundary] {name(a)}: AUC {float(d["auc"][a]):.3f}, latent spread along the normal {sd:.3f}')
        out[a] = (n * sd).view(18, 512)
    return out


def interfacegan_directions(path, attrs):
    """{attr: (18, 512)} the official-style InterFaceGAN unit normal (scripts/fit_interfacegan.py) on every
    W+ layer, so that sign * distance * it is the official W+ edit."""
    if not os.path.exists(path):
        raise SystemExit(f'no {path}: run python -m scripts.fit_interfacegan --out {path}')
    d = torch.load(path, map_location='cpu')
    bad = [a for a in attrs if a not in d['attrs']]
    if bad:
        raise SystemExit(f'{path} has boundaries for {d["attrs"]}, not {bad}')
    out = {}
    for a in attrs:
        n = d['normals'][d['attrs'].index(a)].float()
        st = d.get('stats', {}).get(a, {})
        print(f'[InterFaceGAN] {name(a)}: held-out accuracy {st.get("val_acc", float("nan")) * 100:.1f}%, '
              f'latent std along the normal {st.get("spread", float("nan")):.3f}')
        out[a] = n.view(1, 512).expand(18, 512).clone()
    return out


def infer_estimator_backbone(state):
    """The AttributeEstimator backbone a labeldist state dict was built with: the width of its
    final layer (2048: resnet50, 512: resnet18 / resnet34) and, for the 512 ones, whether
    layer3 has the 6 blocks of resnet34. The released SDFlow checkpoint is resnet34; the
    released training script (and training/train_sdflow_original.py) builds resnet50."""
    in_dim = state['backbone.fc.weight'].shape[1]
    if in_dim == 2048:
        return 'resnet50'
    if in_dim == 512:
        return 'resnet34' if 'backbone.layer3.5.conv1.weight' in state else 'resnet18'
    raise SystemExit(f'cannot tell the labeldist backbone from a final layer of width {in_dim}')


def load_adatrans(adatrans_dir, attrs, device='cuda'):
    """{attr: AdaTrans} from <dir>/<attr>/model.pth (training/train_adatrans.py) or the official
    release layout <dir>/<attr>/save_models/model-latest; strict loads."""
    from models.adatrans import AdaTrans
    nets = {}
    for a in attrs:
        cands = [os.path.join(adatrans_dir, str(a), 'model.pth'),
                 os.path.join(adatrans_dir, str(a), 'save_models', 'model-latest')]
        path = next((c for c in cands if os.path.exists(c)), None)
        if path is None:
            raise SystemExit(f'no AdaTrans checkpoint for attribute {a}: looked for {cands} '
                             f'(train it: python training/train_adatrans.py edit --attr {a} --out {adatrans_dir})')
        net = AdaTrans(c_dim=1, max_steps=10, n_layers=10, hid_dim=512, n_styles=18, style_dim=512)
        state = torch.load(path, map_location='cpu')
        net.load_state_dict({k.replace('module.', ''): v for k, v in state.items()}, strict=True)
        nets[a] = net.to(device).eval()
        print(f'[AdaTrans] attribute {a}: {path}')
    return nets


def load_plugen(plugen_dir, attrs, device='cuda'):
    """(flow, its attribute list) from <dir>/model.pth + config.json (training/train_plugen.py)."""
    from models.plugen import PluGeNFlow
    cfg_path = os.path.join(plugen_dir, 'config.json')
    if not os.path.exists(cfg_path):
        raise SystemExit(f'no {cfg_path}: run python training/train_plugen.py --out {plugen_dir}')
    with open(cfg_path) as f:
        cfg = json.load(f)
    pattrs = [int(a) for a in cfg['attrs']]
    bad = [a for a in attrs if a not in pattrs]
    if bad:
        raise SystemExit(f'the PluGeN flow in {plugen_dir} was trained on {pattrs}, not {bad}')
    model = PluGeNFlow(512, cfg.get('n_layers', 4), cfg.get('n_couplings', 4), cfg.get('hidden', 512))
    model.load_state_dict(torch.load(os.path.join(plugen_dir, 'model.pth'), map_location='cpu'), strict=True)
    print(f'[PluGeN] {plugen_dir}: attributes {pattrs}, {cfg.get("epochs_done", "?")} epochs')
    return model.to(device).eval(), pattrs


def load_gradctrl(gradctrl_dir, attrs, device='cuda'):
    """{attr: edit settings} for GradCtrl from <dir>/model.pth + config.json (training/train_gradctrl.py);
    each value is a dict of the gradctrl_edit keyword arguments with the shared classifier."""
    from models.gradctrl import MultiLabelClassifier, edit_settings
    cfg_path = os.path.join(gradctrl_dir, 'config.json')
    if not os.path.exists(cfg_path):
        raise SystemExit(f'no {cfg_path}: run python training/train_gradctrl.py train --out {gradctrl_dir}')
    with open(cfg_path) as f:
        cfg = json.load(f)
    cattrs = [int(a) for a in cfg['attrs']]
    bad = [a for a in attrs if a not in cattrs]
    if bad:
        raise SystemExit(f'the GradCtrl classifier in {gradctrl_dir} covers {[a for a in cattrs if a >= 0]}, '
                         f'not {bad}: pass --only_attrs with its attributes')
    model = MultiLabelClassifier(len(cattrs), n_shared_layers=cfg.get('n_shared_layers', 0),
                                 hidden_size=cfg.get('hidden_size', 16))
    model.load_state_dict(torch.load(os.path.join(gradctrl_dir, 'model.pth'), map_location='cpu'), strict=True)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    out = {}
    for a in attrs:
        st = cfg.get('settings', {}).get(str(a))
        over = {a: (st['keep'], st['top_channels'], tuple(st['layers']))} if st else None
        exclude, top, layers = edit_settings(a, cattrs, over)
        out[a] = dict(model=model, branch=cattrs.index(a), exclude=exclude, top=top, layers=layers,
                      step_size=cfg.get('step_size', 4.0 / 9.0), sign=float(cfg.get('signs', {}).get(str(a), 1.0)))
        print(f'[GradCtrl] attribute {a}: branch {out[a]["branch"]}, keeps {[cattrs[i] for i in exclude]} '
              f'(top {top}), layers {layers}, sign {out[a]["sign"]:+.0f}')
    return out


class OfficialSDFlow:
    """models/editor.py of the released SDFlow, with the edit direction given. Its flow has the
    same parameter names and shapes as this repo's cnf(512, '512-512-512-512-512', n_attrs, 1),
    so its checkpoint loads strictly; the condition is the attribute estimator's reading only
    (no identity vector).

    img_size: the resolution its attribute estimator reads the face at. The released code
    trains and edits at 256 (train_sdflow.py --img_size default 256; its notebook passes
    F.interpolate(face, (256, 256)) to the editor), while this repo's loader gives the run's
    --img_size (512): fed as it is, the estimator read every face at twice the scale it was
    trained on, and that reading is the condition the flow encodes the source under. 0 / None
    feeds the loader's image unchanged (how the baseline was run before)."""

    def __init__(self, ckpt_dir, step, attrs, device='cuda', img_size=256, backbone='auto'):
        from models.attribute_estimator import AttributeEstimator
        from models.flows.flow import cnf
        self.attrs = list(attrs)
        self.img_size = int(img_size or 0)
        paths = {stem: os.path.join(ckpt_dir, f'{stem}-{step:07d}') for stem in ('labeldist', 'prior')}
        for path in paths.values():
            if not os.path.exists(path):
                raise SystemExit(f'no {path}; the files in {ckpt_dir}: {sorted(os.listdir(ckpt_dir)) if os.path.isdir(ckpt_dir) else "(missing directory)"}'
                                 f' -- pass the right --sdflow_ckpt_dir / --sdflow_step')
        states = {stem: torch.load(path, map_location='cpu') for stem, path in paths.items()}
        if backbone == 'auto':
            backbone = infer_estimator_backbone(states['labeldist'])
        self.labeldist = AttributeEstimator(backbone=backbone, attribute_dim=len(self.attrs)).to(device)
        self.flow = cnf(512, '512-512-512-512-512', len(self.attrs), 1).to(device)
        for module, stem in ((self.labeldist, 'labeldist'), (self.flow, 'prior')):
            module.load_state_dict(states[stem], strict=True)
            module.eval()
        print(f'[SDFlow] checkpoint {ckpt_dir} step {step}, attributes {self.attrs}, estimator {backbone}, '
              f'estimator input ' + (f'{self.img_size} px' if self.img_size else 'as loaded (no resize)'))

    @torch.no_grad()
    def edit(self, G, img, latent, g, direction, scale, margin=None):
        """margin: the direction-consistent reading rule (--consistent_reading) on this method's OWN
        attribute estimator: a reading on the wrong side of 0.5 for the requested direction is moved to
        0.5 -/+ margin before the flow encodes under it."""
        if self.img_size and img.shape[-1] != self.img_size:
            # bilinear, as the released loader's T.Resize; at exactly half size it is a 2x2 average
            img = torch.nn.functional.interpolate(img, (self.img_size, self.img_size), mode='bilinear',
                                                  align_corners=False)
        reading = self.labeldist(img, latent)
        if margin is not None:
            reading = consistent_source(reading, self.attrs.index(g), direction, margin)
        z = self.flow(latent, reading, torch.zeros(latent.size(0), latent.size(1), 1).to(latent))[0]
        new = reading.clone()
        new[:, self.attrs.index(g)] = torch.where(direction > 0, 1.0 + scale, -scale)
        w = self.flow(z, new, reverse=True)
        return G([w], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)


def main():
    p = build_parser()
    p.add_argument('--method', default='model',
                   choices=['model', 'linear', 'boundary', 'interfacegan', 'sdflow', 'lt', 'styleflow', 'adatrans', 'gradctrl', 'plugen', 'deltaedit',
                            'idstyle', 'images'])
    p.add_argument('--images_dir', default='./output/hedit',
                   help='--method images: an image-space editor run outside this script (h-Edit, scripts/hedit_run.py). '
                        'With --images_export: write <dir>/sources/<face>.png (the e4e reconstruction G(latent), '
                        'area-resized to 512) and <dir>/manifest.json (each scored face x attribute and its requested '
                        'direction, chosen by exactly the rule every other method is scored with), and stop. Without it: '
                        'score <dir>/edits/<attribute>/s<strength>/<face>.png, --scales being the strengths the editor '
                        'ran (its own units). A missing file stops the script (no face is silently dropped).')
    p.add_argument('--images_export', action='store_true', help='--method images: export the sources (see --images_dir)')
    p.add_argument('--images_size', type=int, default=512, choices=[512, 1024],
                   help='--images_export: the sources\' size. 512 (default, every image editor so far); 1024 for an '
                        'editor run at 1024 (FlowEdit on SD3, scripts/kflowedit_run.py): G\'s own 1024 output, not an '
                        'upsampled 512. Scoring reads any size (area-resized to 512, then to the judges\' 256)')
    p.add_argument('--images_source', default='recon', choices=['recon', 'photo'],
                   help='--images_export: what the image-space editor gets -- the e4e reconstruction every other '
                        'method edits (recon, the main protocol), or the original photo (photo, the end-to-end '
                        'check: score it with --id_reference photo). The faces and the requested directions are the '
                        'same either way (both chosen from the reconstruction).')
    p.add_argument('--id_reference', default='recon', choices=['recon', 'photo'],
                   help='what the edit is compared with: the e4e reconstruction (recon, default: editing alone) or '
                        'the original photo (photo: end to end, inversion included) -- for ArcFace / facenet, '
                        'attribute preservation, region preservation and background PSNR. The faces and the requested '
                        'directions stay those read from the reconstruction. With photo the CSV also has '
                        'id_arc_ceiling: ArcFace of the e4e reconstruction itself to the photo, the most a method '
                        'editing the e4e latent can reach.')
    p.add_argument('--max_faces_per_attr', type=int, default=None,
                   help='score only the first N faces of each attribute that pass the face-set rule (test order). The '
                        'same N gives every method the same faces: run the other methods with it too to compare '
                        'with a slow editor scored on a subset (e.g. h-Edit, --max_faces_per_attr 100).')
    p.add_argument('--interfacegan_boundaries', default='./data/interfacegan_boundaries.pth',
                   help='--method interfacegan: scripts/fit_interfacegan.py output. --scales are distances.')
    p.add_argument('--deltaedit_dir', default='./data/deltaedit',
                   help='--method deltaedit: folder with the official net_face.pth and fs3.npy. --scales multiply '
                        'the predicted StyleSpace change, e.g. 0.25 0.5 0.75 1 1.5 2 3 4.')
    p.add_argument('--deltaedit_threshold', type=float, default=0.03,
                   help='--method deltaedit: relevance threshold of the channels edited (the official 0.03).')
    p.add_argument('--deltaedit_prompt', action='append', default=None, metavar='ATTR=ADD[|REMOVE]',
                   help='--method deltaedit: replace an attribute\'s prompts, e.g. "39=young face|elderly face" '
                        '(no REMOVE: the negated add direction); repeat for several attributes.')
    p.add_argument('--deltaedit_removal', default='auto', choices=['auto', 'negate'],
                   help='--method deltaedit: a removal uses the opposite prompt where models/deltaedit.py PROMPTS '
                        'has one (Male, Young) and the negated add direction otherwise (auto), or always the '
                        'negated add direction (negate).')
    p.add_argument('--plugen_dir', default='./output/baselines/plugen',
                   help='--method plugen: <dir>/model.pth + config.json (training/train_plugen.py). '
                        '--scales are the value written to the attribute coordinate, e.g. 0.25 0.5 0.75 1 1.5 2 3.')
    p.add_argument('--plugen_others', default='labels', choices=['labels', 'encoded'],
                   help='--method plugen: the other attribute coordinates are written with the r34 readings of '
                        'the source (labels, the official evaluation) or left as the flow encoded them (encoded).')
    p.add_argument('--plugen_mode', default='set', choices=['set', 'interp'],
                   help='--method plugen: set = the attribute coordinate is set to direction*strength (official; '
                        'strength 0 moves every face to the decision boundary, it is not "no edit"); interp = it '
                        'moves from the source value towards direction: z + strength*(direction - z) (strength 0 = '
                        'the source; a check that the matched-accuracy numbers do not depend on how strength is '
                        'counted).')
    p.add_argument('--gradctrl_dir', default='./output/baselines/gradctrl',
                   help='--method gradctrl: <dir>/model.pth + config.json (training/train_gradctrl.py). '
                        '--scales are numbers of steps of 4/9, e.g. 1 2 3 4 5 6 7 8 9 11 13 15 18.')
    p.add_argument('--adatrans_dir', default='./output/baselines/adatrans',
                   help='--method adatrans: <dir>/<attr>/model.pth (training/train_adatrans.py) or the official '
                        'release layout <dir>/<attr>/save_models/model-latest. --scales are numbers of steps '
                        '(trained with 10), e.g. 1 2 3 4 5 6 8 10 12 14 16.')
    p.add_argument('--idstyle_dir', default='./output/baselines/idstyle',
                   help='--method idstyle: <dir>/model.pth + config.json (training/train_idstyle.py). '
                        '--scales multiply its Delta w (1 = its trained edit), e.g. 0.25 0.5 0.75 1 1.25 1.5 2 2.5 3.')
    p.add_argument('--lt_dir', default='./output/baselines/lt',
                   help='--method lt: folder with tnet_<attr>.pth (scripts/train_baselines.py lt), or the official '
                        'release\'s tnet_<attr>.pth.tar (same parameter names).')
    p.add_argument('--styleflow_ckpt', default='./output/baselines/styleflow/styleflow.pth',
                   help='--method styleflow: scripts/train_baselines.py styleflow output.')
    p.add_argument('--sdflow_ckpt_dir', default='./data/ckpt',
                   help='--method sdflow: folder with labeldist-<step> and prior-<step>.')
    p.add_argument('--sdflow_step', type=int, default=10000)
    p.add_argument('--sdflow_attrs', nargs='+', type=int, default=[15, 20, 39],
                   help='CelebA ids the released SDFlow checkpoint was trained on.')
    p.add_argument('--sdflow_backbone', default='auto',
                   choices=['auto', 'resnet18', 'resnet34', 'resnet50', 'resnet101'],
                   help='--method sdflow: the labeldist backbone; auto reads it off the checkpoint (the '
                        'released one is resnet34, training/train_sdflow_original.py builds resnet50).')
    p.add_argument('--sdflow_img_size', type=int, default=256,
                   help='--method sdflow: resolution the released attribute estimator reads the face '
                        'at. 256 is what the released SDFlow trains and edits at; 0 feeds the '
                        'loader\'s --img_size image unchanged (512 here, how this baseline was run '
                        'before -- its curves from then are not comparable with the 256 ones).')
    p.add_argument('--only_attrs', nargs='+', type=int, default=None,
                   help='Evaluate only these CelebA ids (the run\'s own order), so every method\'s "All" '
                        'averages the same attributes; --method sdflow defaults to --sdflow_attrs.')
    p.add_argument('--arcface_weights', default='./data/model_ir_se50.pth',
                   help='ArcFace IR-SE50 weights (model_ir_se50.pth, the pSp / e4e ID-loss model) '
                        'for the paper\'s identity metric; without the file only facenet is measured.')
    p.add_argument('--boundaries', default='./data/attr_boundaries_wplus.pth',
                   help='--method boundary: scripts/fit_attr_boundaries.py output.')
    p.add_argument('--scales', nargs='+', type=float, default=[0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5],
                   help='Edit strengths (alphas for --method linear).')
    p.add_argument('--preserve_set', default='edited', choices=['edited', 'all40'])
    p.add_argument('--face_set', default='direction', choices=['direction', 'consensus'],
                   help='Which faces are scored. direction (default, every curve so far): those the direction '
                        'judge reads clearly. consensus: those BOTH judges (R50 and the CelebA r18) read clearly '
                        'and the same way -- the request is then the same whichever judge stands in for the '
                        'user and never rests on one judge\'s misreading; every metric (both accuracies, '
                        'ArcFace, preservation) is on these faces. Same faces for every method: they depend on '
                        'the source and the two judges only.')
    p.add_argument('--direction_judge', default='r50', choices=['r50', 'r18'],
                   help='Whose reading of the source stands in for the user\'s request: the edit direction '
                        'and which faces are clear enough to score (default r50, every curve so far). r18 '
                        '(the CelebA judge, needs its weights) is the swap test of --consistent_reading, '
                        'which follows the request: R50 is then the judge that did not choose it. Either '
                        'way the CSV also has R50 accuracy on the consensus faces (cons_r50_success: both '
                        'judges read the source clearly and the same way, so the request is the same '
                        'whichever judge makes it) and on the rest (dis_r50_success, n_disagree).')
    p.add_argument('--consistent_reading', type=float, default=None, metavar='MARGIN',
                   help='--method model, sdflow, styleflow (the three methods that edit FROM a reading of '
                        'the source; the others move along the request unconditionally and ignore it). '
                        'Direction-consistent source reading: when the '
                        'method\'s own attribute reading (ours: the conditioner; SDFlow: its label '
                        'estimator; StyleFlow: the r34 labels it is conditioned on) puts the source on the '
                        'wrong side of 0.5 for the requested '
                        'direction (asked to add an attribute it already reads as present, or the '
                        'reverse), the flow encodes and targets with that reading moved to '
                        '0.5 - MARGIN (add) / 0.5 + MARGIN (remove); sources read on the right side '
                        'are edited exactly as before. Uses only the requested direction, no judge '
                        'reading. scripts/edit_direction_audit.py protocol dc: at MARGIN 0.1 it '
                        'lifted the misread Young sources from 35%% to 93%% R50 success, Male from '
                        '50%% to 100%%. Off by default.')
    p.add_argument('--region_metric', action=argparse.BooleanOptionalAction, default=True,
                   help='Region preservation (column region_preserve, plot with plot_strength_curves.py '
                        '--right_panel region): the share of pixels OUTSIDE the region the edited '
                        'attribute may change (EDIT_REGIONS: eyes/glasses for Eyeglasses, hair for Bangs, '
                        'mouth for Smiling, the whole head for Male/Young; BiSeNet parser, '
                        '--face_parser_weights) that stay within --region_tol of the source '
                        'reconstruction. Also bg_psnr / bg_mse outside the whole head.')
    p.add_argument('--region_tol', type=float, default=10.0,
                   help='A pixel counts as unchanged when no channel moved more than this many '
                        '0-255 levels.')
    p.add_argument('--out_csv', default=None,
                   help='Default <checkpoint_dir>/curves_<method>_s<step>.csv (a .json beside it).')
    from common.dof_diagnostics import PROBES, install_probe, probe_identity
    p.add_argument('--dof_probe', choices=PROBES, help='Flow-only intervention, bypasses the bank.')
    p.set_defaults(eval_resize='area')
    args = p.parse_args()
    args = apply_run_config(args)
    if args.dof_probe:
        if args.method != 'model' or args.velocity_field != 'dof' or not args.out_csv:
            p.error('--dof_probe requires --method model, a dof checkpoint and a separate --out_csv')
        args.fast_edit = True
        args.direction_bank_path = None  # keep the same flow-only path for all probes
    E._RESIZE_MODE = args.eval_resize
    if args.step is None:
        args.step = _latest_step(args.checkpoint_dir)
    if not args.independent_attr_weights:
        raise SystemExit('--independent_attr_weights is required (R50 judge).')

    prior, conditioner, G, id_criterion, _, _, direction_bank = load_models(args)
    if args.dof_probe:
        install_probe(prior.eval(), args.dof_probe)
    _, indep_id, _, indep_teacher, _, celeb_judge = build_optional_judges(args, args.attribute_index, id_criterion)
    if args.face_set == 'consensus' and celeb_judge is None:
        raise SystemExit('--face_set consensus needs the CelebA r18 judge (--celeba_attr_judge_weights)')
    if args.direction_judge == 'r18' and celeb_judge is None:
        raise SystemExit('--direction_judge r18 needs the CelebA r18 judge (--celeba_attr_judge_weights, '
                         'default ./data/celeba_attr_resnet18.pth)')
    if indep_id is None:
        raise SystemExit('the independent face-ID model (facenet-pytorch) is required')
    arc = None
    if os.path.exists(args.arcface_weights):
        arc = ArcFaceJudge(args.arcface_weights)
        print(f'[Judge] ArcFace IR-SE50: {args.arcface_weights}')
    else:
        print(f'[WARN] no ArcFace weights at {args.arcface_weights}: id_arc is left empty and '
              f'plot_strength_curves.py needs --id_metric indep. Get model_ir_se50.pth from the '
              f'pSp / e4e README (the IR-SE50 of TreB1eN/InsightFace_Pytorch).')
    attrs = list(args.only_attrs or (args.sdflow_attrs if args.method == 'sdflow' else args.attribute_index))
    missing = [a for a in attrs if a not in args.attribute_index]
    if missing:
        raise SystemExit(f'--only_attrs {missing} are not edited attributes of {args.checkpoint_dir} '
                         f'({args.attribute_index})')
    sdf = None
    if args.method == 'sdflow':
        bad = [a for a in attrs if a not in args.sdflow_attrs]
        if bad:
            raise SystemExit(f'the released SDFlow checkpoint only covers {args.sdflow_attrs}, not {bad}: '
                             f'pass --only_attrs {" ".join(map(str, args.sdflow_attrs))}')
        sdf = OfficialSDFlow(args.sdflow_ckpt_dir, args.sdflow_step, args.sdflow_attrs,
                             img_size=args.sdflow_img_size, backbone=args.sdflow_backbone)
        apply_ode_args(sdf.flow, args, 'SDFlow')         # the same solver settings as our flow gets
    lt_nets, sflow, ada = {}, None, None
    if args.method == 'adatrans':
        ada = load_adatrans(args.adatrans_dir, attrs)
    gc = load_gradctrl(args.gradctrl_dir, attrs) if args.method == 'gradctrl' else None
    pg, pg_attrs = load_plugen(args.plugen_dir, attrs) if args.method == 'plugen' else (None, [])
    ids, ids_attrs = (None, [])
    if args.method == 'idstyle':
        from models.idstyle import load_idstyle
        ids, ids_attrs = load_idstyle(args.idstyle_dir, attrs)
    de = None
    if args.method == 'deltaedit':
        from models.deltaedit import DeltaEdit, parse_prompt_overrides
        de = DeltaEdit(args.deltaedit_dir, attrs, threshold=args.deltaedit_threshold, removal=args.deltaedit_removal,
                       prompts=parse_prompt_overrides(args.deltaedit_prompt))
    if args.method == 'lt':
        from models.baselines import LatentTransformer
        for a in attrs:
            path = os.path.join(args.lt_dir, f'tnet_{a}.pth')
            if not os.path.exists(path) and os.path.exists(path + '.tar'):
                path += '.tar'          # the official release's name (same parameter names)
            if not os.path.exists(path):
                raise SystemExit(f'no {path}: run python -m scripts.train_baselines lt --out {args.lt_dir}')
            lt_nets[a] = LatentTransformer().cuda().eval()
            lt_nets[a].load_state_dict(torch.load(path, map_location='cpu'))
    elif args.method == 'styleflow':
        from models.baselines import styleflow_cnf, styleflow_edit
        ck = torch.load(args.styleflow_ckpt, map_location='cpu')
        bad = [a for a in attrs if a not in ck['attrs']]
        if bad:
            raise SystemExit(f'{args.styleflow_ckpt} was trained on {ck["attrs"]}, not {bad}')
        sflow = styleflow_cnf(len(ck['attrs'])).cuda().eval()
        sflow.load_state_dict(ck['state_dict'])
        apply_ode_args(sflow, args, 'StyleFlow')
        sflow_attrs = list(ck['attrs'])
        print(f'[StyleFlow] {args.styleflow_ckpt} step {ck["step"]}, attributes {sflow_attrs}')
    tf = T.Compose([T.ToTensor(), T.Resize((args.img_size, args.img_size)), T.Normalize(mean=0.5, std=0.5)])
    ds = SDFlowDataset(index_file=args.index_file, image_root=args.image_root,
                       latents_file=args.latent_file, preds_file=args.preds_file,
                       train=False, transform=tf)
    lin = linear_directions(args.direction_bank_path, attrs) if args.method == 'linear' \
        else boundary_directions(args.boundaries, attrs, ds) if args.method == 'boundary' \
        else interfacegan_directions(args.interfacegan_boundaries, attrs) if args.method == 'interfacegan' else None
    # --sample_offset (evaluate_sdflow.py's flag, same test order): skip the development faces.
    # boundary_directions above reads ds itself, so only the loader is offset.
    eval_ds = data.Subset(ds, range(args.sample_offset, len(ds))) if args.sample_offset else ds
    if args.dof_probe:
        eval_ds = data.Subset(eval_ds, range(min(len(eval_ds), args.num_samples)))
        if args.dof_probe == 'shuffle_id' and (args.batch < 2 or len(eval_ds) % args.batch == 1):
            p.error('shuffle_id requires batches of at least two faces, including the final batch')
    print(f'Test set: {len(eval_ds)} faces (offset {args.sample_offset})')
    loader = data.DataLoader(eval_ds, shuffle=False, batch_size=args.batch, num_workers=4)

    bg_parser = None
    if args.region_metric:
        if os.path.exists(args.face_parser_weights):
            from common.face_parser import FaceParser
            from common.region_stat_loss import dilate_mask
            bg_parser = FaceParser(weights_path=args.face_parser_weights).cuda().eval()
            print(f'[Metric] background preservation outside face+hair ({args.face_parser_weights})')
        else:
            print(f'[WARN] no face parser at {args.face_parser_weights}: bg_psnr / bg_mse left empty')

    rec = defaultdict(lambda: defaultdict(list))      # rec[(attr, scale)][metric] -> per-sample values
    seen = 0
    taken = defaultdict(int)                          # --max_faces_per_attr: faces kept so far per attribute
    img_export = args.method == 'images' and args.images_export
    img_entries, img_missing = [], []
    if args.method == 'images':
        os.makedirs(os.path.join(args.images_dir, 'sources'), exist_ok=True)
    with torch.no_grad():
        for img, latent, pred in tqdm(loader, desc=f'curves ({args.method})'):
            if seen >= args.num_samples:
                break
            img, latent = img.cuda(), latent.cuda()
            if sflow is not None or pg is not None:   # the r34 readings these baselines were trained on
                pred = pred.float().reshape(pred.size(0), -1)[:, :40].cuda()
                if pred.min() < 0 or pred.max() > 1:
                    pred = torch.sigmoid(pred)
                sf_cond = pred[:, sflow_attrs] if sflow is not None else None
                pg_labels = 2.0 * pred[:, pg_attrs] - 1.0 if args.plugen_others == 'labels' else None
            de_feat = de.image_feature(img) if de is not None else None
            _, id_cond, attr_cond = conditioner.make_condition(img, latent, id_criterion)
            if args.dof_probe:
                id_cond = probe_identity(id_cond, args.dof_probe)
            src = G([latent], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
            src_256 = resize_for_judge(src, (256, 256))
            sp = torch.sigmoid(indep_teacher(src_256)[0])[:, :40]
            sc_src = celeb_judge.scores(src_256)[:, :40] if celeb_judge is not None else None
            batch_ids = [args.sample_offset + seen + b for b in range(img.size(0))]
            # --id_reference: what every edit is compared with (the faces and directions stay the recon's)
            ref_256, sp_ref, ceil_arc = src_256, sp, None
            if args.id_reference == 'photo' or (img_export and args.images_source == 'photo'):
                photos = torch.cat([load_photo(ds, i, src.device) for i in batch_ids])
            if args.id_reference == 'photo':
                ref_256 = resize_for_judge(photos, (256, 256))
                sp_ref = torch.sigmoid(indep_teacher(ref_256)[0])[:, :40]
            src_id = indep_id.extract(ref_256)
            src_arc = arc.extract(ref_256) if arc is not None else None
            if args.id_reference == 'photo' and arc is not None:
                ceil_arc = (arc.extract(src_256) * src_arc).sum(1)
            seg_src = parse_seg(bg_parser, ref_256) if bg_parser is not None else None
            # --direction_judge: whose reading of the source stands in for the user's request (the
            # direction, and which faces are clear enough to score). R50 by default; r18 for the swap
            # test of an inference rule that follows the request (--consistent_reading).
            dsrc = sc_src if args.direction_judge == 'r18' else sp
            for g in attrs:
                li = args.attribute_index.index(g)
                d = torch.where(dsrc[:, g] > 0.5, -1.0, 1.0)
                keep = (dsrc[:, g] > CLEAR_HI) | (dsrc[:, g] < CLEAR_LO)
                if args.face_set == 'consensus':
                    # both judges read the source clearly and the same way: the request does not depend
                    # on which judge stands in for the user, and no judge's misreading defines it
                    _cs = sc_src[:, g]
                    keep = (keep & ((sp[:, g] > CLEAR_HI) | (sp[:, g] < CLEAR_LO))
                            & ((_cs > CLEAR_HI) | (_cs < CLEAR_LO)) & ((_cs > 0.5) == (sp[:, g] > 0.5)))
                if args.max_faces_per_attr is not None:
                    for b in range(keep.numel()):
                        if keep[b]:
                            if taken[g] < args.max_faces_per_attr:
                                taken[g] += 1
                            else:
                                keep[b] = False
                if not keep.any():
                    continue
                if args.method == 'images':
                    face_ids = batch_ids
                if img_export:
                    _sz = (args.images_size, args.images_size)
                    _x = photos if args.images_source == 'photo' else src
                    src_exp = _x if tuple(_x.shape[-2:]) == _sz else resize_for_judge(_x, _sz)
                    for b in torch.nonzero(keep).flatten().tolist():
                        fp = os.path.join(args.images_dir, 'sources', f'{face_ids[b]}.png')
                        if not os.path.exists(fp):
                            T.functional.to_pil_image(((src_exp[b].float().cpu() + 1) / 2).clamp(0, 1)).save(fp)
                        # subject: the source caption's noun for a text-guided editor (its source prompt
                        # describes the source image), from the same R50 reading that sets the request
                        img_entries.append({'face': face_ids[b], 'attribute': name(g), 'attr_index': g,
                                            'direction': 'add' if float(d[b]) > 0 else 'remove',
                                            'male_r50': round(float(sp[b, 20]), 3),
                                            'subject': 'man' if float(sp[b, 20]) > 0.5 else 'woman'})
                    continue
                others = [j for j in (attrs if args.preserve_set == 'edited' else range(40)) if j != g]
                for sc in args.scales:
                    if args.method == 'images':
                        # the editor's output where the face is scored; elsewhere the source (masked out below)
                        face = resize_for_judge(src, (512, 512)).clone()
                        for b in torch.nonzero(keep).flatten().tolist():
                            fp = os.path.join(args.images_dir, 'edits', name(g), f's{sc:g}', f'{face_ids[b]}.png')
                            if not os.path.exists(fp):
                                img_missing.append(fp)
                                continue
                            im = T.functional.to_tensor(Image.open(fp).convert('RGB')).to(face) * 2 - 1
                            if im.shape[-1] != face.shape[-1] or im.shape[-2] != face.shape[-2]:
                                im = resize_for_judge(im[None], tuple(face.shape[-2:]))[0]
                            face[b] = im
                    elif sdf is not None:
                        face = sdf.edit(G, img, latent, g, d, sc, margin=args.consistent_reading)
                    elif ada is not None:
                        from models.adatrans import adatrans_edit
                        new_lat = adatrans_edit(ada[g], latent, d, sc)
                        face = G([id_project(G, id_criterion, latent, new_lat)], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
                    elif de is not None:
                        face = de.edit(G, latent, de_feat, g, d, sc)
                    elif ids is not None:
                        from models.idstyle import idstyle_edit
                        new_lat = idstyle_edit(ids, latent, ids_attrs.index(g), d, sc)
                        face = G([id_project(G, id_criterion, latent, new_lat)], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
                    elif pg is not None:
                        from models.plugen import plugen_edit
                        new_lat = plugen_edit(pg, latent, pg_attrs.index(g), d, sc, pg_labels, args.plugen_mode)
                        face = G([id_project(G, id_criterion, latent, new_lat)], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
                    elif gc is not None:
                        from models.gradctrl import gradctrl_edit
                        new_lat = gradctrl_edit(latent=latent, direction=d, steps=sc, **gc[g])
                        face = G([id_project(G, id_criterion, latent, new_lat)], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
                    elif lt_nets:
                        new_lat = lt_nets[g].edit(latent, d * sc)
                        face = G([id_project(G, id_criterion, latent, new_lat)], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
                    elif sflow is not None:
                        _sfc = sf_cond if args.consistent_reading is None else consistent_source(
                            sf_cond, sflow_attrs.index(g), d, args.consistent_reading)
                        new_lat = styleflow_edit(sflow, latent, _sfc, sflow_attrs.index(g), d, sc, attr=g)
                        face = G([id_project(G, id_criterion, latent, new_lat)], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
                    elif lin is not None:
                        new_lat = latent + (d * sc).view(-1, 1, 1) * lin[g].to(latent)
                        face = G([id_project(G, id_criterion, latent, new_lat)], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
                    else:
                        face = edit_single_attribute(
                            prior, conditioner, G, id_criterion, img, latent, attr_cond, id_cond,
                            li, sc, direction_bank, attr_global_idx=g,
                            bypass_glasses_direction_bank=args.bypass_glasses_direction_bank,
                            composite=False, direction=d,
                            src_value=(None if args.consistent_reading is None else torch.where(
                                d > 0, attr_cond[:, li].clamp(max=0.5 - args.consistent_reading),
                                attr_cond[:, li].clamp(min=0.5 + args.consistent_reading))),
                            src_value_in_encoding=args.consistent_reading is not None)
                    f256 = resize_for_judge(face, (256, 256))
                    ep = torch.sigmoid(indep_teacher(f256)[0])[:, :40]
                    # success = the R50 reading of the edit crossed 0.5 the REQUESTED way (with the
                    # default --direction_judge r50 this is exactly the old rule)
                    ok = torch.where(d < 0, ep[:, g] < 0.5 - args.success_margin,
                                     ep[:, g] > 0.5 + args.success_margin)
                    if sc_src is not None:
                        ce = celeb_judge.scores(f256)[:, g]
                        cs = sc_src[:, g]
                        # consensus faces: both judges read the source clearly and the same way, so the
                        # requested direction is the same whichever judge stands in for the user
                        both = (((cs > CLEAR_HI) | (cs < CLEAR_LO)) & ((sp[:, g] > CLEAR_HI) | (sp[:, g] < CLEAR_LO))
                                & ((cs > 0.5) == (sp[:, g] > 0.5))) & keep
                        c_ok = torch.where(cs > 0.5, ce < 0.5 - args.success_margin,
                                           ce > 0.5 + args.success_margin)
                        # faces scored for R50 accuracy where the two judges read the source differently
                        # (one unclear or the other side): there the direction is the direction judge's call
                        disagree = keep & ~both
                    idv = (src_id * indep_id.extract(f256)).sum(1)
                    so, eo = sp_ref[:, others], ep[:, others]
                    clear_o = (so > CLEAR_HI) | (so < CLEAR_LO)
                    same = ((so > 0.5) == (eo > 0.5)) & clear_o
                    pres = same.float().sum(1) / clear_o.float().sum(1).clamp(min=1)
                    r = rec[(g, sc)]
                    if bg_parser is not None:
                        seg_e = parse_seg(bg_parser, f256)
                        _cls, _dil = EDIT_REGIONS.get(g, (_HEAD, 4))
                        _allowed = dilate_mask(torch.maximum(class_mask(seg_src, _cls),
                                                             class_mask(seg_e, _cls)), _dil)
                        _keep_px = 1.0 - _allowed
                        _same = ((f256 - ref_256).abs().amax(1, keepdim=True)
                                 <= args.region_tol / 127.5).float()
                        _npx = _keep_px.sum((1, 2, 3))
                        _rp = (_same * _keep_px).sum((1, 2, 3)) / _npx.clamp(min=1)
                        r['region'] += _rp[keep & (_npx > 100)].tolist()
                        _head = dilate_mask(torch.maximum(class_mask(seg_src, _HEAD),
                                                          class_mask(seg_e, _HEAD)), 4)
                        _out = 1.0 - _head
                        _mse = (((f256 - ref_256).pow(2) * _out).sum((1, 2, 3))
                                / (_out.sum((1, 2, 3)) * 3).clamp(min=1e-6))
                        _ok_bg = keep & (_out.sum((1, 2, 3)) > 100)     # some background visible
                        r['bg_mse'] += _mse[_ok_bg].tolist()
                        r['bg_psnr'] += (10 * torch.log10(4.0 / _mse.clamp(min=1e-10)))[_ok_bg].tolist()
                    r['acc'] += ok[keep].float().tolist()
                    r['id'] += idv[keep].tolist()
                    r['pres'] += pres[keep].tolist()
                    if arc is not None:
                        r['id_arc'] += (src_arc * arc.extract(f256)).sum(1)[keep].tolist()
                    if ceil_arc is not None:
                        r['ceil'] += ceil_arc[keep].tolist()
                    if sc_src is not None:
                        r['celeb'] += c_ok[both].float().tolist()
                        r['cons_r50'] += ok[both].float().tolist()
                        r['dis_r50'] += ok[disagree].float().tolist()
            seen += img.size(0)

    if img_export:
        man = os.path.join(args.images_dir, 'manifest.json')
        json.dump({'face_set': args.face_set, 'sample_offset': args.sample_offset, 'num_samples': seen,
                   'source': args.images_source,
                   'max_faces_per_attr': args.max_faces_per_attr, 'direction_judge': args.direction_judge,
                   'source_size': args.images_size, 'entries': img_entries}, open(man, 'w'), indent=1)
        per = defaultdict(int)
        for e in img_entries:
            per[(e['attribute'], e['direction'])] += 1
        print(f'exported {len(img_entries)} face x attribute edits ({len(set(e["face"] for e in img_entries))} '
              f'faces) to {args.images_dir}: ' + ', '.join(f'{a} {dr} {n}' for (a, dr), n in sorted(per.items())))
        print(f'manifest: {man}')
        return
    if img_missing:
        raise SystemExit(f'{len(img_missing)} edited images are missing, e.g. {img_missing[:3]}: the editor has not '
                         f'finished these strengths (scripts/hedit_run.py resumes), or --scales / '
                         f'--max_faces_per_attr differ from what it ran')

    rows = []
    for g in attrs:
        for sc in args.scales:
            r = rec.get((g, sc))
            if not r or not r['acc']:
                continue
            rows.append({'attribute': name(g), 'strength': sc, 'target_success': float(np.mean(r['acc'])),
                         'effective_success': float(np.mean(r['acc'])), 'id_sim_real': float(np.mean(r['id'])),
                         'preserve_acc': float(np.mean(r['pres'])), 'n': len(r['acc']),
                         'id_arc': float(np.mean(r['id_arc'])) if r['id_arc'] else float('nan'),
                         'celeb_success': float(np.mean(r['celeb'])) if r['celeb'] else float('nan'),
                         'cons_r50_success': float(np.mean(r['cons_r50'])) if r['cons_r50'] else float('nan'),
                         'n_disagree': len(r['dis_r50']),
                         'dis_r50_success': float(np.mean(r['dis_r50'])) if r['dis_r50'] else float('nan'),
                         'n_celeb': len(r['celeb']),
                         'region_preserve': float(np.mean(r['region'])) if r['region'] else float('nan'),
                         'bg_psnr': float(np.mean(r['bg_psnr'])) if r['bg_psnr'] else float('nan'),
                         'bg_mse': float(np.mean(r['bg_mse'])) if r['bg_mse'] else float('nan'),
                         **({'id_arc_ceiling': float(np.mean(r['ceil']))} if r['ceil'] else {})})
    for sc in args.scales:
        per = [x for x in rows if x['strength'] == sc]
        if len(per) == len(attrs):
            rows.append({'attribute': 'All', 'strength': sc,
                         **{k: float(np.mean([x[k] for x in per]))
                            for k in ('target_success', 'effective_success', 'id_sim_real', 'preserve_acc',
                                      'celeb_success', 'id_arc', 'region_preserve', 'bg_psnr', 'bg_mse')
                            + (('id_arc_ceiling',) if 'id_arc_ceiling' in per[0] else ())},
                         **{k: float(np.nanmean([x[k] for x in per])) if not all(np.isnan(x[k]) for x in per)
                            else float('nan') for k in ('cons_r50_success', 'dis_r50_success')},
                         'n_disagree': sum(x['n_disagree'] for x in per),
                         'n': sum(x['n'] for x in per), 'n_celeb': sum(x['n_celeb'] for x in per)})

    label = f'{args.method}'
    print(f'\n{label}, {seen} faces, preserve_set={args.preserve_set}')
    print(f'  {"attribute":<11} {"scale":>6} {"EditAcc":>8} {"r18Acc":>7} {"ArcFace":>8} {"facenet":>8} '
          f'{"AttrPres":>9} {"Region":>7} {"n":>5}   {"R50cons":>7} {"R50dis":>7} {"n_dis":>5}')
    for x in rows:
        print(f'  {x["attribute"]:<11} {x["strength"]:6.2f} {x["target_success"] * 100:7.1f}% '
              f'{x["celeb_success"] * 100:6.1f}% {x["id_arc"]:8.3f} {x["id_sim_real"]:8.3f} '
              f'{x["preserve_acc"] * 100:8.1f}% {x["region_preserve"] * 100:6.1f}% {x["n"]:5d}   '
              f'{x.get("cons_r50_success", float("nan")) * 100:6.1f}% {x.get("dis_r50_success", float("nan")) * 100:6.1f}% '
              f'{x.get("n_disagree", 0):5d}')

    path = args.out_csv or os.path.join(
        args.checkpoint_dir,
        f'curves_{args.method}_s{args.step}' + (f'_off{args.sample_offset}' if args.sample_offset else '') + '.csv')
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.splitext(path)[0] + '.json', 'w') as f:
        json.dump({'config': {'checkpoint_dir': args.checkpoint_dir, 'step': args.step, 'method': args.method,
                              'dof_probe': args.dof_probe, 'batch': args.batch,
                              'ema_weights': bool(getattr(args, 'ema_weights', False)),
                              'scales': args.scales, 'num_samples': seen, 'sample_offset': args.sample_offset,
                              'preserve_set': args.preserve_set,
                              'consistent_reading': args.consistent_reading,
                              'direction_judge': args.direction_judge,
                              'face_set': args.face_set,
                              'conditioner_input': args.conditioner_input or 'photo',
                              'ode': {'solver': args.ode_solver, 'tol': args.ode_tol, 'steps': args.ode_steps,
                                      'fast_edit': bool(args.fast_edit)},
                              'eval_resize': args.eval_resize,
                              'arcface_weights': args.arcface_weights if arc is not None else None,
                              'boundaries': args.boundaries if args.method == 'boundary' else None,
                              'interfacegan_boundaries': (args.interfacegan_boundaries
                                                          if args.method == 'interfacegan' else None),
                              'sdflow_img_size': args.sdflow_img_size if args.method == 'sdflow' else None,
                              'adatrans_dir': args.adatrans_dir if args.method == 'adatrans' else None,
                              'gradctrl_dir': args.gradctrl_dir if args.method == 'gradctrl' else None,
                              'idstyle_dir': args.idstyle_dir if args.method == 'idstyle' else None,
                              'deltaedit': ({'dir': args.deltaedit_dir, 'threshold': args.deltaedit_threshold,
                                             'removal': args.deltaedit_removal,
                                             'prompts': de.prompts if de is not None else None}
                                            if args.method == 'deltaedit' else None),
                              'plugen_dir': args.plugen_dir if args.method == 'plugen' else None,
                              'plugen_others': args.plugen_others if args.method == 'plugen' else None,
                              'plugen_mode': args.plugen_mode if args.method == 'plugen' else None,
                              'images_dir': args.images_dir if args.method == 'images' else None,
                              'id_reference': args.id_reference,
                              'max_faces_per_attr': args.max_faces_per_attr,
                              'id_project': ({'gamma': args.id_project_gamma, 'steps': args.id_project_steps,
                                              'one_sided': args.id_project_one_sided}
                                             if args.id_project_gamma > 0 else None)},
                   'rows': rows}, f, indent=2)
    print(f'saved {path}\nplot: python evaluation/plot_strength_curves.py --run NAME={path} '
          f'[--run OTHER=...] --attributes All --output_dir ./output/curves')


if __name__ == '__main__':
    main()
