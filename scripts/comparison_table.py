"""Paper-style comparison table (editing accuracy, ID, SSIM, LPIPS, FID, CLIP ...)
with every method read at the SAME editing accuracy.

SSIM, LPIPS, FID and ID all reward editing less (an unedited face scores SSIM 1,
LPIPS 0, FID 0, ID 1), so a table of them is only meaningful once the methods
have edited equally much. Each method is therefore run at the strength where its
own curve (scripts/editing_curves.py CSV) reaches --target_acc editing accuracy,
per attribute, and everything else is measured there on the same faces:

  Acc      R50 judge: the edited attribute crossed 0.5 in the requested direction
           (r18: the CelebA ResNet-18, on faces both judges read clearly the same way)
  ID       cosine similarity, ArcFace IR-SE50 (facenet when --arcface_weights is missing)
  SSIM     Gaussian-window SSIM (11x11, sigma 1.5) on the 256 px RGB faces in [0, 1]
  LPIPS    AlexNet LPIPS on the 256 px faces
  Pres     share of the OTHER attributes whose R50 label did not change
  CLIP     cosine similarity between the edit and the prompt of the target state
           (evaluate_sdflow.CLIPAttributeJudge prompts); dCLIP = minus the same for the
           unedited face, the number to read since the raw value is narrow
  FID/KID  Inception features (torchmetrics' FID network) of the edited faces against the
           unedited reconstructions of the same faces, per attribute; KID is the polynomial-
           kernel MMD^2 (x1000) with the biased (V-statistic) estimator, which is 0 for two
           identical sets -- the unbiased one goes negative for paired, nearly identical sets.
           Both are biased upward for small --num_samples, the same way for every method:
           compare them, do not quote them as absolute.

Every number is measured against the unedited reconstruction G(e4e latent), not the real
photo, so the inversion error does not enter. Faces are the ones the R50 judge reads
clearly on the source (the same for all methods); --face_set consensus: only those R50 and the
CelebA r18 both read clearly and the same way (docs/cr_two_judge_protocol.md). KIND+cr (model,
sdflow, styleflow) runs a method with the direction-consistent reading rule. Marks: bold = best (or tied with the best:
paired difference within 1.96 standard errors), underline = best of the rest; Acc is the
matched quantity and is not ranked. A "No-edit" row (kind noedit) shows what the
fidelity metrics give for doing nothing.

    python -m scripts.comparison_table --checkpoint_dir output/SDFlow/<run> --step 100000 \\
        --independent_attr_weights ./data/r50_celebahq_eval.pth --independent_attr_backbone r50 \\
        --only_attrs 15 20 39 --target_acc 60 80 --num_samples 1000 \\
        --method_spec "No-edit:noedit" \\
        --method_spec "InterFaceGAN:boundary:output/curves/interfacegan.csv" \\
        --method_spec "SDFlow:sdflow:output/curves/sdflow.csv" \\
        --method_spec "Ours:model:output/curves/ours.csv"

Kinds: model (the checkpoint), boundary (InterFaceGAN), linear (the bank's mean direction),
sdflow (the released checkpoint), lt and styleflow (the baselines retrained by
scripts/train_baselines.py; --lt_dir / --styleflow_ckpt), adatrans (training/train_adatrans.py or
the official release; --adatrans_dir), gradctrl (training/train_gradctrl.py; --gradctrl_dir), plugen (training/train_plugen.py; --plugen_dir), deltaedit (the official released model; --deltaedit_dir), idstyle (training/train_idstyle.py; --idstyle_dir), images (an image-space editor's saved edits,
NAME:images:CURVES.csv:IMAGES_DIR, e.g. h-Edit / FlowEdit with --max_faces_per_attr 100), noedit.

--sample_offset N skips the first N test faces (the first 500 are the development set); give
the same value to scripts/editing_curves.py so the strengths are picked on the same faces.

A method whose curve does not reach the target for an attribute gets "--" there.
"""
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils import data
from PIL import Image
from tqdm import tqdm

import evaluation.evaluate_sdflow as E
from evaluation.evaluate_sdflow import (
    ATTR_NAMES, _latest_step, apply_ode_args, apply_run_config, build_optional_judges, build_parser,
    edit_single_attribute, load_models, resize_for_judge,
)
from models.arcface import ArcFaceJudge
from models.dataset import SDFlowDataset
from scripts.editing_curves import (
    CLEAR_HI, CLEAR_LO, OfficialSDFlow, boundary_directions, linear_directions,
)

# key, header, better (+1 higher, -1 lower, 0 = matched quantity, not ranked), scale, decimals
METRICS = [
    ('acc', 'Acc R50 %', 0, 100, 1),
    ('acc_celeb', 'Acc r18 %', 0, 100, 1),
    ('id', 'ID', +1, 1, 3),
    ('ssim', 'SSIM', +1, 1, 3),
    ('lpips', 'LPIPS', -1, 1, 3),
    ('fid', 'FID', -1, 1, 1),
    ('kid', 'KID x1e3', -1, 1000, 2),
    ('pres', 'Pres %', +1, 100, 1),
    ('clip', 'CLIP', +1, 1, 3),
    ('clip_d', 'dCLIP', +1, 1, 3),
]
PAPER_COLUMNS = ['acc', 'id', 'ssim', 'lpips', 'fid', 'clip_d']
PER_FACE = ('acc', 'acc_celeb', 'id', 'ssim', 'lpips', 'pres', 'clip', 'clip_d')
KINDS = ('model', 'boundary', 'interfacegan', 'linear', 'sdflow', 'lt', 'styleflow', 'adatrans', 'gradctrl', 'plugen', 'deltaedit', 'idstyle', 'images', 'noedit')
# the methods that edit FROM a reading of the source (ours: the conditioner, SDFlow: its label estimator,
# StyleFlow: the r34 labels it is conditioned on) take the reading rule as KIND+cr; the others move along
# the request whatever the source looks like, so the rule has nothing to act on
CR_KINDS = ('model', 'sdflow', 'styleflow')


def name(g):
    return ATTR_NAMES.get(g, f'attr{g}')


# ── metrics ────────────────────────────────────────────────────────────────

def gaussian_ssim(x, y, win=11, sigma=1.5, data_range=1.0):
    """Per-image SSIM of (B, 3, H, W) tensors in [0, data_range]: Gaussian window,
    population covariance, 'valid' borders, mean over channels and pixels (the
    skimage settings gaussian_weights=True, sigma=1.5, use_sample_covariance=False)."""
    c = x.size(1)
    g = torch.exp(-(torch.arange(win, dtype=x.dtype, device=x.device) - win // 2) ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    k = (g[:, None] * g[None, :]).expand(c, 1, win, win).contiguous()

    def blur(t):
        return F.conv2d(t, k, groups=c)

    mx, my = blur(x), blur(y)
    vx, vy, cxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return s.flatten(1).mean(1)


def fid_from_features(f1, f2):
    """Frechet distance of two (n, d) feature sets (float64 numpy)."""
    f1, f2 = np.asarray(f1, dtype=np.float64), np.asarray(f2, dtype=np.float64)
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    eig = np.linalg.eigvals(s1 @ s2)
    tr_covmean = np.sqrt(eig.astype(complex)).real.sum()
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * tr_covmean)


def kid_from_features(f1, f2):
    """Biased (V-statistic) MMD^2 with the polynomial kernel (x.y / d + 1)^3 of KID
    (Binkowski et al.). Unlike the unbiased estimator it is >= 0 and exactly 0 for
    identical sets, which suits an edit set paired with its own unedited faces."""
    f1, f2 = np.asarray(f1, dtype=np.float64), np.asarray(f2, dtype=np.float64)
    d = f1.shape[1]

    def k(a, b):
        return (a @ b.T / d + 1.0) ** 3

    return float(k(f1, f1).mean() + k(f2, f2).mean() - 2.0 * k(f1, f2).mean())


def build_inception(use):
    """features(x in [-1, 1], (B, 3, H, W)) -> (B, 2048) numpy, with torchmetrics' FID network
    (the one evaluate_sdflow's FID uses), or None."""
    if not use:
        return None
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        net = FrechetInceptionDistance(feature=2048, normalize=True).cuda().inception
    except Exception as exc:        # missing package or weights that cannot be fetched
        print(f'[WARN] FID / KID unavailable ({type(exc).__name__}: {exc})')
        return None

    @torch.no_grad()
    def features(x):
        return net(((x + 1.0) * 0.5).clamp(0, 1).mul(255).byte()).double().cpu().numpy()
    return features


# ── operating point ────────────────────────────────────────────────────────

def strength_at(csv_path, attr_name, target_pct, metric='target_success'):
    """The WEAKEST strength at which the method's measured curve reaches `target_pct`
    editing accuracy: the first crossing going up in strength, linearly interpolated
    between the two measured strengths around it, no extrapolation. None when the curve
    does not reach it, or is already above it at its weakest strength (measure smaller
    strengths then).

    The points used to be sorted by ACCURACY and interpolated in that order. That is the
    same number on a curve that only rises, but past its peak a too-strong edit breaks
    the face and the accuracy falls again (InterFaceGAN at large alphas, StyleFlow past
    its target): sorting interleaved those falling points with the rising ones, so the
    operating point could land between a weak and a much stronger edit, or on the
    falling branch itself -- charging the method the identity of an edit stronger than
    the one that reaches the target. evaluation/plot_strength_curves.py already reads
    its curves on the rising part only (rising_part)."""
    pts = []
    with open(csv_path, newline='') as f:
        for r in csv.DictReader(f):
            if r['attribute'] == attr_name and r.get(metric) not in (None, '', 'nan'):
                pts.append((float(r['strength']), float(r[metric]) * 100.0))
    return first_crossing(pts, target_pct)


def first_crossing(pts, target):
    """pts: [(strength, accuracy)]. The smallest strength whose interpolated accuracy
    equals `target` on a segment where the accuracy does not fall; None if there is none."""
    pts = sorted(pts)
    if not pts:
        return None
    eps = 1e-9
    if pts[0][1] > target + eps:          # already past the target at the weakest strength
        return None
    if abs(pts[0][1] - target) <= eps:
        return float(pts[0][0])
    for (s0, a0), (s1, a1) in zip(pts, pts[1:]):
        if a0 - eps <= target <= a1 + eps and a1 > a0 - eps:
            if a1 - a0 <= eps:
                return float(s0)
            return float(s0 + (min(max(target, a0), a1) - a0) / (a1 - a0) * (s1 - s0))
    return None


def measured_bracket(csv_path, attr_name, sc):
    """kind images: an image-space editor exists only at the strengths it ran (its images'
    s<strength> folders = its curve's rows). [(strength, weight)] with the measured strength(s)
    around the interpolated operating point `sc`: one with weight 1 when sc is measured, else the
    two neighbours weighted linearly (the metrics are blended the same way the accuracy curve
    was interpolated to find sc)."""
    with open(csv_path, newline='') as f:
        ss = sorted({float(r['strength']) for r in csv.DictReader(f) if r['attribute'] == attr_name})
    for s in ss:
        if abs(s - sc) <= 1e-6:
            return [(s, 1.0)]
    for s0, s1 in zip(ss, ss[1:]):
        if s0 < sc < s1:
            w = (sc - s0) / (s1 - s0)
            return [(s0, 1.0 - w), (s1, w)]
    return []


def load_edit_images(images_dir, attr_name, strength, face_ids, keep, base):
    """The editor's PNGs for the kept faces at one measured strength, in `base` (the source at
    512 px, so faces not kept are unchanged); (faces, found mask)."""
    face = base.clone()
    found = torch.zeros(len(face_ids), dtype=torch.bool)
    for b in torch.nonzero(keep).flatten().tolist():
        fp = os.path.join(images_dir, 'edits', attr_name, f's{strength:g}', f'{face_ids[b]}.png')
        if not os.path.exists(fp):
            continue
        im = T.functional.to_tensor(Image.open(fp).convert('RGB')).to(face) * 2 - 1
        if im.shape[-2:] != face.shape[-2:]:
            im = resize_for_judge(im[None], tuple(face.shape[-2:]))[0]
        face[b] = im
        found[b] = True
    return face, found


# ── table ──────────────────────────────────────────────────────────────────

def rank_marks(values, better, diff_se=None):
    """{method: 'best' | 'second' | ''} for {method: value or None}. A method tied with
    the best (|difference| <= 1.96 * diff_se(best, method)) is 'best' too."""
    have = {m: v for m, v in values.items() if v is not None and v == v}
    marks = {m: '' for m in values}
    if better == 0 or len(have) < 2:
        return marks
    order = sorted(have, key=lambda m: -better * have[m])
    best = order[0]
    marks[best] = 'best'
    rest = []
    for m in order[1:]:
        se = diff_se(best, m) if diff_se else None
        if se is not None and abs(have[m] - have[best]) <= 1.96 * se:
            marks[m] = 'best'
        else:
            rest.append(m)
    if rest:
        marks[rest[0]] = 'second'
    return marks


def cell(value, scale, dec, mark, style):
    if value is None or value != value:
        return '--'
    t = f'{value * scale:.{dec}f}'
    if float(t) == 0:
        t = t.lstrip('-')           # no '-0.0'
    if style == 'md':
        return {'best': f'**{t}**', 'second': f'<u>{t}</u>'}.get(mark, t)
    if style == 'tex':
        return {'best': f'\\textbf{{{t}}}', 'second': f'\\underline{{{t}}}'}.get(mark, t)
    return {'best': f'{t}*', 'second': f'{t}_'}.get(mark, t)


def render(rows, columns, marks, style):
    """rows: [(method, {metric: value})]; marks[metric][method]."""
    heads = {k: h for k, h, *_ in METRICS}
    spec = {k: (s, d) for k, _, b, s, d in METRICS}
    body = [[m] + [cell(v.get(c), *spec[c], marks[c].get(m, ''), style) for c in columns] for m, v in rows]
    head = ['Method'] + [heads[c].replace('%', '\\%') if style == 'tex' else heads[c] for c in columns]
    if style == 'md':
        out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
        out += ['| ' + ' | '.join(r) + ' |' for r in body]
    elif style == 'tex':
        out = ['\\begin{tabular}{l' + 'c' * len(columns) + '}', '\\hline',
               ' & '.join(head) + ' \\\\', '\\hline']
        out += [' & '.join(r) + ' \\\\' for r in body] + ['\\hline', '\\end{tabular}']
    else:
        w = [max(len(r[i]) for r in [head] + body) for i in range(len(head))]
        out = ['  '.join(x.ljust(w[i]) for i, x in enumerate(head))]
        out += ['  '.join(x.ljust(w[i]) for i, x in enumerate(r)) for r in body]
    return '\n'.join(out)


def summarize(rec, fid_kid, specs, attrs, target):
    """res[method][attr] = {metric: mean}; se_diff(a, b, attr, metric) = paired SE."""
    res = {s['name']: {} for s in specs}
    for s in specs:
        for g in attrs:
            r = rec.get((target, s['name'], g))
            if r is None:
                continue
            out = {k: float(np.nanmean(r[k])) for k in PER_FACE if np.isfinite(r[k]).any()}
            out['n'] = int(np.isfinite(r['acc']).sum())
            out.update(fid_kid.get((target, s['name'], g), {}))
            res[s['name']][g] = out

    def se_diff(a, b, g, metric):
        ra, rb = rec.get((target, a, g)), rec.get((target, b, g))
        if ra is None or rb is None or metric not in PER_FACE:
            return None
        d = ra[metric] - rb[metric]
        d = d[np.isfinite(d)]
        return float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 2 else None
    return res, se_diff


def tables(res, se_diff, specs, attrs, target, style):
    """(per-attribute tables {attr: text}, mean table text, mean rows)."""
    names = [s['name'] for s in specs]
    ranked = [m for m in names if not any(s['name'] == m and s['kind'] == 'noedit' for s in specs)]
    cols = [k for k, *_ in METRICS]
    out = {}
    for g in attrs + ['Mean']:
        rows, marks = [], {c: {} for c in cols}
        for m in names:
            if g == 'Mean':
                per = [res[m].get(a) for a in attrs]
                v = {c: (float(np.mean([p[c] for p in per])) if all(p is not None and c in p for p in per) else None)
                     for c in cols} if all(p is not None for p in per) else {}
            else:
                v = res[m].get(g, {})
            rows.append((m, v))
        for c in cols:
            better = next(b for k, _, b, *_ in METRICS if k == c)
            vals = {m: dict(rows)[m].get(c) for m in ranked}

            def dse(a, b, _c=c, _g=g):
                if _g == 'Mean':
                    ses = [se_diff(a, b, x, _c) for x in attrs]
                    return None if any(s is None for s in ses) else float(np.sqrt(sum(s * s for s in ses)) / len(attrs))
                return se_diff(a, b, _g, _c)
            marks[c] = rank_marks(vals, better, dse)
        out[g] = (rows, marks)
    texts = {g: render(r, cols, mk, style) for g, (r, mk) in out.items()}
    paper = {g: render(r, PAPER_COLUMNS, mk, style) for g, (r, mk) in out.items()}
    return texts, paper, out


# ── main ───────────────────────────────────────────────────────────────────

def parse_specs(raw):
    specs = []
    for item in raw:
        parts = item.split(':', 2)
        cr = len(parts) >= 2 and parts[1].endswith('+cr')
        if cr:
            parts[1] = parts[1][:-3]
            if parts[1] not in CR_KINDS:
                raise SystemExit(f'--method_spec {item!r}: +cr only for {CR_KINDS}')
        if len(parts) < 2 or parts[1] not in KINDS:
            raise SystemExit(f'--method_spec {item!r}: expected NAME:KIND[+cr][:curves.csv] with KIND in {KINDS}')
        images_dir = None
        if parts[1] == 'images':
            if len(parts) < 3 or ':' not in parts[2]:
                raise SystemExit(f'--method_spec {item!r}: kind images is NAME:images:CURVES.csv:IMAGES_DIR')
            parts[2], images_dir = parts[2].rsplit(':', 1)
            if not os.path.isdir(os.path.join(images_dir, 'edits')):
                raise SystemExit(f'--method_spec {item!r}: no {images_dir}/edits (the editor\'s images)')
        if parts[1] != 'noedit' and (len(parts) < 3 or not os.path.exists(parts[2])):
            raise SystemExit(f'--method_spec {item!r}: needs the existing curves CSV of scripts/editing_curves.py')
        specs.append({'name': parts[0], 'kind': parts[1], 'cr': cr, 'csv': parts[2] if len(parts) > 2 else None,
                      'images_dir': images_dir})
    return specs


def main(argv=None):
    p = build_parser()
    p.add_argument('--method_spec', action='append', required=True, metavar='NAME:KIND[:CSV]',
                   help='A method: its name in the table, its kind (model, boundary, interfacegan, linear, sdflow, lt, styleflow, adatrans, gradctrl, plugen, deltaedit, idstyle, images, noedit) '
                        'and the curves CSV from scripts/editing_curves.py whose accuracy-vs-strength '
                        'curve picks its strength. Repeatable; order = row order. An image-space editor '
                        '(h-Edit, FlowEdit: scripts/hedit_run.py / flowedit_run.py) is NAME:images:CURVES.csv:IMAGES_DIR, '
                        'read from IMAGES_DIR/edits/<attribute>/s<strength>/<face>.png; between two measured strengths '
                        'its metrics are blended linearly (FID/KID approximately). Use with --max_faces_per_attr.')
    p.add_argument('--target_acc', nargs='+', type=float, default=[80.0],
                   help='Editing accuracy (%%) every method is read at; one table per value.')
    p.add_argument('--match_metric', default='target_success', choices=['target_success', 'celeb_success'],
                   help='Which curve column the target accuracy refers to (R50 or CelebA r18).')
    p.add_argument('--only_attrs', nargs='+', type=int, default=None)
    p.add_argument('--max_faces_per_attr', type=int, default=None,
                   help='Only the first N kept faces of each attribute, as scripts/editing_curves.py '
                        '--max_faces_per_attr: the subset an image-space editor (kind images: h-Edit, FlowEdit) '
                        'was run on. Every method is then scored on those faces; pick the strengths from '
                        'curves made with the same cap (output/curves_consensus_cap100).')
    p.add_argument('--arcface_weights', default='./data/model_ir_se50.pth')
    p.add_argument('--boundaries', default='./data/attr_boundaries_wplus.pth')
    p.add_argument('--sdflow_ckpt_dir', default='./data/ckpt')
    p.add_argument('--sdflow_step', type=int, default=10000)
    p.add_argument('--sdflow_attrs', nargs='+', type=int, default=[15, 20, 39])
    p.add_argument('--sdflow_backbone', default='auto',
                   choices=['auto', 'resnet18', 'resnet34', 'resnet50', 'resnet101'],
                   help='The SDFlow labeldist backbone; auto reads it off the checkpoint.')
    p.add_argument('--sdflow_img_size', type=int, default=256,
                   help='Resolution the released SDFlow estimator reads the face at (256, as its own '
                        'code; 0 = the loader image unchanged). Use the value its curves CSV was made with.')
    p.add_argument('--lt_dir', default='./output/baselines/lt',
                   help='kind lt: folder with tnet_<attr>.pth (scripts/train_baselines.py lt), or the official '
                        'release\'s tnet_<attr>.pth.tar (same parameter names).')
    p.add_argument('--adatrans_dir', default='./output/baselines/adatrans',
                   help='kind adatrans: <dir>/<attr>/model.pth or <dir>/<attr>/save_models/model-latest.')
    p.add_argument('--idstyle_dir', default='./output/baselines/idstyle',
                   help='kind idstyle: <dir>/model.pth + config.json (training/train_idstyle.py).')
    p.add_argument('--interfacegan_boundaries', default='./data/interfacegan_boundaries.pth',
                   help='kind interfacegan: scripts/fit_interfacegan.py output.')
    p.add_argument('--deltaedit_dir', default='./data/deltaedit',
                   help='kind deltaedit: folder with the official net_face.pth and fs3.npy.')
    p.add_argument('--deltaedit_threshold', type=float, default=0.03)
    p.add_argument('--deltaedit_prompt', action='append', default=None, metavar='ATTR=ADD[|REMOVE]',
                   help='--method deltaedit: replace an attribute\'s prompts, e.g. "39=young face|elderly face" '
                        '(no REMOVE: the negated add direction); repeat for several attributes.')
    p.add_argument('--deltaedit_removal', default='auto', choices=['auto', 'negate'],
                   help='kind deltaedit: as scripts/editing_curves.py (use what its curve was made with).')
    p.add_argument('--plugen_dir', default='./output/baselines/plugen',
                   help='kind plugen: <dir>/model.pth + config.json (training/train_plugen.py).')
    p.add_argument('--plugen_others', default='labels', choices=['labels', 'encoded'],
                   help='kind plugen: as scripts/editing_curves.py (use what its curve was made with).')
    p.add_argument('--plugen_mode', default='set', choices=['set', 'interp'],
                   help='kind plugen: as scripts/editing_curves.py (use what its curve was made with).')
    p.add_argument('--gradctrl_dir', default='./output/baselines/gradctrl',
                   help='kind gradctrl: <dir>/model.pth + config.json (training/train_gradctrl.py).')
    p.add_argument('--styleflow_ckpt', default='./output/baselines/styleflow/styleflow.pth',
                   help='kind styleflow: scripts/train_baselines.py styleflow output.')
    p.add_argument('--consistent_reading', type=float, default=None, metavar='MARGIN',
                   help='The direction-consistent source reading of scripts/editing_curves.py '
                        '--consistent_reading (a method\'s own reading on the wrong side of 0.5 for the '
                        'requested direction is moved to 0.5 -/+ MARGIN, in the encoding and the target). '
                        'Applies to every KIND+cr spec (model+cr, sdflow+cr, styleflow+cr; margin 0.1 when '
                        'this is not given), and to a plain kind model only when no spec says +cr (then '
                        'model+cr and model are the with / without columns). Give the value each curves CSV '
                        'was made with.')
    p.add_argument('--face_set', default='direction', choices=['direction', 'consensus'],
                   help='As scripts/editing_curves.py --face_set: direction (default) = the faces R50 reads '
                        'clearly; consensus = those both R50 and the CelebA r18 read clearly and the same '
                        'way (needs the r18 weights). Use the one the curves CSVs were made with.')
    p.add_argument('--no_fid', action='store_true', help='Skip FID / KID (needs torchmetrics + torch-fidelity).')
    p.add_argument('--out_dir', default='./output/comparison')
    p.set_defaults(eval_resize='area', num_samples=1000)
    args = p.parse_args(argv)
    args = apply_run_config(args)
    E._RESIZE_MODE = args.eval_resize
    if args.step is None:
        args.step = _latest_step(args.checkpoint_dir)
    if not args.independent_attr_weights:
        raise SystemExit('--independent_attr_weights is required (R50 judge).')
    specs = parse_specs(args.method_spec)
    os.makedirs(args.out_dir, exist_ok=True)

    prior, conditioner, G, id_criterion, _, _, direction_bank = load_models(args)
    clip_judge, indep_id, lpips_fn, indep_teacher, _, celeb_judge = build_optional_judges(
        args, args.attribute_index, id_criterion)
    if indep_id is None or lpips_fn is None:
        raise SystemExit('facenet-pytorch and lpips are required')
    if args.face_set == 'consensus' and celeb_judge is None:
        raise SystemExit('--face_set consensus needs the CelebA r18 judge (--celeba_attr_judge_weights)')
    arc = ArcFaceJudge(args.arcface_weights) if os.path.exists(args.arcface_weights) else None
    if arc is None:
        print(f'[WARN] no ArcFace weights at {args.arcface_weights}: the ID column is facenet instead')
    inception = build_inception(not args.no_fid)

    kinds = {s['kind'] for s in specs}
    attrs = list(args.only_attrs or (args.sdflow_attrs if 'sdflow' in kinds else args.attribute_index))
    missing = [a for a in attrs if a not in args.attribute_index]
    if missing:
        raise SystemExit(f'--only_attrs {missing} are not edited attributes of {args.checkpoint_dir}')
    sdf = OfficialSDFlow(args.sdflow_ckpt_dir, args.sdflow_step, args.sdflow_attrs,
                         img_size=args.sdflow_img_size, backbone=args.sdflow_backbone) if 'sdflow' in kinds else None
    if sdf is not None:
        apply_ode_args(sdf.flow, args, 'SDFlow')
    # the retrained baselines, loaded as scripts/editing_curves.py does
    lt_nets, sflow, sflow_attrs = {}, None, []
    ada = None
    if 'adatrans' in kinds:
        from scripts.editing_curves import load_adatrans
        ada = load_adatrans(args.adatrans_dir, attrs)
    ids, ids_attrs = None, []
    if 'idstyle' in kinds:
        from models.idstyle import load_idstyle
        ids, ids_attrs = load_idstyle(args.idstyle_dir, attrs)
    de = None
    if 'deltaedit' in kinds:
        from models.deltaedit import DeltaEdit, parse_prompt_overrides
        de = DeltaEdit(args.deltaedit_dir, attrs, threshold=args.deltaedit_threshold, removal=args.deltaedit_removal,
                       prompts=parse_prompt_overrides(args.deltaedit_prompt))
    pg, pg_attrs = None, []
    if 'plugen' in kinds:
        from scripts.editing_curves import load_plugen
        pg, pg_attrs = load_plugen(args.plugen_dir, attrs)
    gc = None
    if 'gradctrl' in kinds:
        from scripts.editing_curves import load_gradctrl
        gc = load_gradctrl(args.gradctrl_dir, attrs)
    if 'lt' in kinds:
        from models.baselines import LatentTransformer
        for a in attrs:
            path = os.path.join(args.lt_dir, f'tnet_{a}.pth')
            if not os.path.exists(path) and os.path.exists(path + '.tar'):
                path += '.tar'          # the official release's name (same parameter names)
            if not os.path.exists(path):
                raise SystemExit(f'no {path}: run python -m scripts.train_baselines lt --out {args.lt_dir}')
            lt_nets[a] = LatentTransformer().cuda().eval()
            lt_nets[a].load_state_dict(torch.load(path, map_location='cpu'))
    if 'styleflow' in kinds:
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
    ds = SDFlowDataset(index_file=args.index_file, image_root=args.image_root, latents_file=args.latent_file,
                       preds_file=args.preds_file, train=False, transform=tf)
    lin = linear_directions(args.direction_bank_path, attrs) if 'linear' in kinds else None
    bnd = boundary_directions(args.boundaries, attrs, ds) if 'boundary' in kinds else None
    if 'interfacegan' in kinds:
        from scripts.editing_curves import interfacegan_directions
        ifg = interfacegan_directions(args.interfacegan_boundaries, attrs)
    else:
        ifg = None
    # --sample_offset (evaluate_sdflow.py's flag): skip the development faces. The curves CSVs
    # that pick the strengths should come from the same faces (editing_curves.py --sample_offset).
    eval_ds = data.Subset(ds, range(args.sample_offset, len(ds))) if args.sample_offset else ds
    print(f'Test set: {len(eval_ds)} faces (offset {args.sample_offset})')
    loader = data.DataLoader(eval_ds, shuffle=False, batch_size=args.batch, num_workers=4)
    N = min(args.num_samples, len(eval_ds))

    # the operating point of every (target, method, attribute)
    strength = {}
    for t in args.target_acc:
        for s in specs:
            for g in attrs:
                strength[(t, s['name'], g)] = 0.0 if s['kind'] == 'noedit' else \
                    strength_at(s['csv'], name(g), t, args.match_metric)
    for t in args.target_acc:
        print(f'\nstrengths at {t:g}% editing accuracy ({args.match_metric}):')
        for s in specs:
            print(f'  {s["name"]:<16} ' + '  '.join(
                f'{name(g)} ' + ('--' if strength[(t, s["name"], g)] is None else f'{strength[(t, s["name"], g)]:.3f}')
                for g in attrs))

    # once any spec says +cr, the rule is per spec: a plain `model` then runs WITHOUT it (so
    # "Ours:model+cr" and "Ours (no CR):model" can share one table); otherwise a plain `model` takes
    # --consistent_reading, as before
    _explicit_cr = any(s['cr'] for s in specs)

    def cr_margin(spec):
        if spec['cr']:
            return args.consistent_reading if args.consistent_reading is not None else 0.1
        if spec['kind'] == 'model' and not _explicit_cr:
            return args.consistent_reading
        return None

    def edit(kind, img, latent, src, attr_cond, id_cond, g, li, d, sc, sf_cond=None, pg_labels=None, de_feat=None,
             cr=None):
        if kind == 'noedit':
            return src
        if kind == 'sdflow':
            return sdf.edit(G, img, latent, g, d, sc, margin=cr)
        if kind == 'adatrans':
            from models.adatrans import adatrans_edit
            new_lat = adatrans_edit(ada[g], latent, d, sc)       # fractional steps: a partial last step
            return G([new_lat], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        if kind == 'idstyle':
            from models.idstyle import idstyle_edit
            new_lat = idstyle_edit(ids, latent, ids_attrs.index(g), d, sc)
            return G([new_lat], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        if kind == 'deltaedit':
            return de.edit(G, latent, de_feat, g, d, sc)
        if kind == 'plugen':
            from models.plugen import plugen_edit
            new_lat = plugen_edit(pg, latent, pg_attrs.index(g), d, sc, pg_labels, args.plugen_mode)
            return G([new_lat], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        if kind == 'gradctrl':
            from models.gradctrl import gradctrl_edit
            new_lat = gradctrl_edit(latent=latent, direction=d, steps=sc, **gc[g])
            return G([new_lat], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        if kind == 'lt':
            new_lat = lt_nets[g].edit(latent, d * sc)
            return G([new_lat], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        if kind == 'styleflow':
            if cr is not None:
                from evaluation.evaluate_sdflow import consistent_source
                sf_cond = consistent_source(sf_cond, sflow_attrs.index(g), d, cr)
            new_lat = styleflow_edit(sflow, latent, sf_cond, sflow_attrs.index(g), d, sc, attr=g)
            return G([new_lat], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        if kind in ('linear', 'boundary', 'interfacegan'):
            dirs = {'linear': lin, 'boundary': bnd, 'interfacegan': ifg}[kind]
            new_lat = latent + (d * sc).view(-1, 1, 1) * dirs[g].to(latent)
            return G([new_lat], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        # --consistent_reading: as scripts/editing_curves.py (the curves CSV that picked `sc`
        # must have been made with the same value)
        sv = None
        if cr is not None:
            sv = torch.where(d > 0, attr_cond[:, li].clamp(max=0.5 - cr), attr_cond[:, li].clamp(min=0.5 + cr))
        return edit_single_attribute(
            prior, conditioner, G, id_criterion, img, latent, attr_cond, id_cond, li, sc, direction_bank,
            attr_global_idx=g, bypass_glasses_direction_bank=args.bypass_glasses_direction_bank,
            composite=False, direction=d, src_value=sv, src_value_in_encoding=sv is not None)

    rec = {}                                    # (t, method, g) -> {metric: (N,) array, NaN where not measured}
    feats = defaultdict(list)                   # (t, method, g[, measured strength]) -> [(k, 2048)] edited features
    src_feats = defaultdict(list)               # g -> unedited features of the kept faces
    img_w = {}                                  # kind images: (t, method, g) -> {measured strength: weight}
    has_images = any(s['kind'] == 'images' for s in specs)
    taken = defaultdict(int)                    # --max_faces_per_attr: faces kept so far per attribute
    seen = 0
    with torch.no_grad():
        for img, latent, pred in tqdm(loader, desc='comparison'):
            if seen >= N:
                break
            take = min(img.size(0), N - seen)
            img, latent = img[:take].cuda(), latent[:take].cuda()
            sf_cond, pg_labels = None, None
            if sflow is not None or pg is not None:   # the r34 readings these baselines were trained on
                pred = pred[:take].float().reshape(take, -1)[:, :40].cuda()
                if pred.min() < 0 or pred.max() > 1:
                    pred = torch.sigmoid(pred)
                sf_cond = pred[:, sflow_attrs] if sflow is not None else None
                pg_labels = 2.0 * pred[:, pg_attrs] - 1.0 if pg is not None and args.plugen_others == 'labels' else None
            de_feat = de.image_feature(img) if de is not None else None
            _, id_cond, attr_cond = conditioner.make_condition(img, latent, id_criterion)
            src = G([latent], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
            src_256 = resize_for_judge(src, (256, 256))
            sp = torch.sigmoid(indep_teacher(src_256)[0])[:, :40]
            sc_src = celeb_judge.scores(src_256)[:, :40] if celeb_judge is not None else None
            src_id_fn = indep_id.extract(src_256)
            src_id_arc = arc.extract(src_256) if arc is not None else None
            src_f = inception(src_256) if inception is not None else None
            batch_ids = [args.sample_offset + seen + b for b in range(take)]
            base512 = resize_for_judge(src, (512, 512)) if has_images else None
            for g in attrs:
                li = args.attribute_index.index(g)
                d = torch.where(sp[:, g] > 0.5, -1.0, 1.0)
                keep = (sp[:, g] > CLEAR_HI) | (sp[:, g] < CLEAR_LO)
                if args.face_set == 'consensus':       # as scripts/editing_curves.py --face_set consensus
                    _cs = sc_src[:, g]
                    keep = keep & ((_cs > CLEAR_HI) | (_cs < CLEAR_LO)) & ((_cs > 0.5) == (sp[:, g] > 0.5))
                if args.max_faces_per_attr is not None:  # as scripts/editing_curves.py: the first N per attribute
                    for b in range(keep.numel()):
                        if keep[b]:
                            if taken[g] < args.max_faces_per_attr:
                                taken[g] += 1
                            else:
                                keep[b] = False
                if not keep.any():
                    continue
                kidx = keep.nonzero().view(-1).cpu().numpy()
                src_clip = clip_judge.target_similarity(src_256, li, d > 0) if clip_judge is not None else None
                if src_f is not None:
                    src_feats[g].append(src_f[kidx])
                others = [j for j in attrs if j != g]
                so = sp[:, others]
                clear_o = (so > CLEAR_HI) | (so < CLEAR_LO)
                def measure(face):
                    """Every per-face metric of one batch of edited faces (and their Inception
                    features of the kept faces, None without FID)."""
                    f256 = resize_for_judge(face, (256, 256))
                    ep = torch.sigmoid(indep_teacher(f256)[0])[:, :40]
                    vals = {
                        'acc': torch.where(sp[:, g] > 0.5, ep[:, g] < 0.5 - args.success_margin,
                                           ep[:, g] > 0.5 + args.success_margin).float(),
                        'ssim': gaussian_ssim((src_256 + 1) * 0.5, (f256 + 1) * 0.5),
                        'lpips': lpips_fn(src_256, f256).flatten(),
                        'pres': (((so > 0.5) == (ep[:, others] > 0.5)) & clear_o).float().sum(1)
                        / clear_o.float().sum(1).clamp(min=1),
                    }
                    idf = (src_id_fn * indep_id.extract(f256)).sum(1)
                    vals['id'] = (src_id_arc * arc.extract(f256)).sum(1) if arc is not None else idf
                    if sc_src is not None:
                        ce, cs = celeb_judge.scores(f256)[:, g], sc_src[:, g]
                        both = (cs > CLEAR_HI) | (cs < CLEAR_LO)
                        both = both & ((cs > 0.5) == (sp[:, g] > 0.5))
                        ok = torch.where(cs > 0.5, ce < 0.5 - args.success_margin,
                                         ce > 0.5 + args.success_margin).float()
                        vals['acc_celeb'] = torch.where(both, ok, torch.full_like(ok, float('nan')))
                    if clip_judge is not None:
                        vals['clip'] = clip_judge.target_similarity(f256, li, d > 0)
                        vals['clip_d'] = vals['clip'] - src_clip
                    return vals, (inception(f256)[kidx] if inception is not None else None)

                for t in args.target_acc:
                    for s in specs:
                        sc = strength[(t, s['name'], g)]
                        if sc is None:
                            continue
                        key = (t, s['name'], g)
                        if s['kind'] == 'images':
                            # only the measured strengths exist as images: the metrics of the one or two
                            # around sc, blended with the weights that interpolated the accuracy curve
                            bracket = measured_bracket(s['csv'], name(g), sc)
                            if not bracket:
                                continue
                            img_w[key] = dict(bracket)
                            vals, ok_all = None, keep.clone().cpu()
                            for ms, w in bracket:
                                face, found = load_edit_images(s['images_dir'], name(g), ms, batch_ids, keep, base512)
                                v, fi = measure(face)
                                ok_all &= found
                                vals = {k: w * x for k, x in v.items()} if vals is None else \
                                    {k: vals[k] + w * v[k] for k in vals}
                                if fi is not None:
                                    fk = found[torch.as_tensor(kidx)].numpy()
                                    if fk.any():
                                        feats[key + (ms,)].append(fi[fk])
                            okd = ok_all.to(vals['acc'].device)
                            vals = {k: torch.where(okd, x, torch.full_like(x, float('nan'))) for k, x in vals.items()}
                        else:
                            vals, fi = measure(edit(s['kind'], img, latent, src, attr_cond, id_cond, g, li, d, sc,
                                                    sf_cond, pg_labels, de_feat, cr=cr_margin(s)))
                            if fi is not None:
                                feats[key].append(fi)
                        r = rec.setdefault(key, {k: np.full(N, np.nan) for k in PER_FACE})
                        for k, v in vals.items():
                            r[k][seen + kidx] = v.double().cpu().numpy()[kidx]
            seen += take

    fid_kid = {}
    if inception is not None:
        parts = defaultdict(list)       # (t, m, g) -> [(weight, fid, kid)]; kind images: one per measured strength
        for key, fl in feats.items():
            t, m, g = key[:3]
            fe, fs = np.concatenate(fl), np.concatenate(src_feats[g])
            if len(fe) > 2:
                w = 1.0 if len(key) == 3 else img_w[(t, m, g)].get(key[3], 0.0)
                parts[(t, m, g)].append((w, fid_from_features(fe, fs), kid_from_features(fe, fs)))
        for k, lst in parts.items():
            W = sum(w for w, _, _ in lst)
            if W > 0:                   # kind images between two strengths: FID / KID blended linearly (approximate)
                fid_kid[k] = {'fid': sum(w * f for w, f, _ in lst) / W, 'kid': sum(w * q for w, _, q in lst) / W}

    all_out = {}
    for t in args.target_acc:
        res, se_diff = summarize(rec, fid_kid, specs, attrs, t)
        texts, paper, parts = tables(res, se_diff, specs, attrs, t, 'txt')
        print(f'\n{"=" * 78}\nAll methods read at {t:g}% editing accuracy ({args.match_metric}); {seen} faces; '
              f'* best (or tied), _ best of the rest; Acc is matched, not ranked')
        for g in attrs + ['Mean']:
            print(f'\n[{name(g) if g != "Mean" else "Mean over " + ", ".join(name(a) for a in attrs)}]')
            print(texts[g])
        print(f'\nPaper-style (mean over attributes):\n{paper["Mean"]}')
        tag = f'{t:g}'
        for style, ext in (('md', 'md'), ('tex', 'tex')):
            tx, pp, _ = tables(res, se_diff, specs, attrs, t, style)
            with open(os.path.join(args.out_dir, f'table_acc{tag}.{ext}'), 'w') as f:
                f.write(f'% paper-style, mean over attributes\n{pp["Mean"]}\n\n% full\n' if ext == 'tex'
                        else f'Paper-style, mean over attributes:\n\n{pp["Mean"]}\n\nFull:\n\n')
                for g in attrs + ['Mean']:
                    f.write(('\n% ' if ext == 'tex' else '\n**') + (name(g) if g != 'Mean' else 'Mean')
                            + ('\n' if ext == 'tex' else '**\n\n') + tx[g] + '\n')
        with open(os.path.join(args.out_dir, f'comparison_acc{tag}.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['target_acc', 'method', 'attribute', 'strength', 'n'] + [k for k, *_ in METRICS])
            for m in res:
                for g, v in res[m].items():
                    w.writerow([t, m, name(g), strength[(t, m, g)], v['n']] + [v.get(k, '') for k, *_ in METRICS])
        all_out[tag] = {m: {name(g): v for g, v in d.items()} for m, d in res.items()}
    with open(os.path.join(args.out_dir, 'comparison.json'), 'w') as f:
        json.dump({'config': {'checkpoint_dir': args.checkpoint_dir, 'step': args.step, 'num_faces': seen,
                              'sample_offset': args.sample_offset,
                              'consistent_reading': args.consistent_reading,
                              'reading_rule': {s['name']: cr_margin(s) for s in specs},
                              'face_set': args.face_set,
                              'max_faces_per_attr': args.max_faces_per_attr,
                              'target_acc': args.target_acc, 'match_metric': args.match_metric,
                              'attributes': [name(a) for a in attrs], 'eval_resize': args.eval_resize,
                              'id_model': 'ArcFace IR-SE50' if arc is not None else 'facenet casia-webface',
                              'methods': args.method_spec},
                   'results': all_out}, f, indent=2)
    print(f'\nsaved tables and CSV in {args.out_dir}')


if __name__ == '__main__':
    main()
