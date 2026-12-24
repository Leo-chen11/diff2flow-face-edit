"""40-attribute semantic drift of the inversion and of the edits, before training any ISDC loss.

    python -u -m scripts.isdc_diagnosis --checkpoint_dir <run> [--step 100000]
    python -m scripts.isdc_diagnosis --from_readings <out>/readings.pt        # tables again, no GPU

Inference only, on the development faces (test rows 0-499). Runs with a direction bank, without one (B0)
and with the G1 layer gate all go through evaluation.evaluate_sdflow.edit_single_attribute.

A(x), A(x^), A(y) = 40 CelebA probabilities of the photo, its e4e reconstruction and the edit, read by
  r34        the training teacher: what an ISDC loss would see
  R50, r18   the evaluation judges ("judges" = their mean): is that drift real? Never use them to train.

  d_inv = A(x^) - A(x),  d_edit = A(y) - A(x^)
  D     = max(0, |d_inv + d_edit| - |d_inv|)          the proposed drift: free while |A(y) - A(x)| does not grow
  D_seg = distance of A(y) from the interval between A(x^) and A(x)
D lets an edit that repairs the inversion run past the photo by as much again (up to 2 |d_inv|); D_seg stops
at the photo. Away from the photo both equal |d_edit|.

What report.md answers (consensus faces, each edit direction at its own matched R50 accuracy):
  1  does the inversion change attributes, and do the judges see the same change as r34?
  2  which of the other 39 attributes does each edit move, and by how much more than the attributes go
     together in the training split (dependency.csv: 5 x 40 conditional slopes; a correlation, not a permission)?
  3  is "inversion-aware" worth anything: how much drift does it forgive, against the same with d_inv taken
     from other faces with a similar A(x^)? r34's own reading error of x^ enters d_inv and d_edit with opposite signs and looks
     like repair, so read the row where d_edit comes from the judges.
  4  given A(x^), does d_inv still predict the strength a face needs, or the identity it loses?
  5  can a classifier score see the colours: lipstick score against measured lip redness.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from common.attr_tables import CELEBA_ALL_ATTRS as NAMES

READERS = ('r34', 'r50', 'r18')
EDITS = {15: 'Eyeglasses', 20: 'Male', 39: 'Young', 31: 'Smiling', 5: 'Bangs'}
SCALES = (.2, .4, .6, .8, 1., 1.25, 1.5)
LIPSTICK, PALE = NAMES.index('Wearing_Lipstick'), NAMES.index('Pale_Skin')
DIRECTIONS = ((1, 'add'), (-1, 'remove'))
LO, HI = .35, .65
MIN_FACES = 30


# ---- statistics -------------------------------------------------------------------------------------------

def logit(p, eps=1e-4):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def drift(d_inv, d_edit):
    """The proposed D."""
    return np.maximum(0, np.abs(d_inv + d_edit) - np.abs(d_inv))


def segment_drift(d_inv, d_edit):
    """D_seg. Relative to A(x^) the photo sits at -d_inv."""
    return np.maximum(0, np.maximum(d_edit - np.maximum(0, -d_inv), np.minimum(0, -d_inv) - d_edit))


def matched_shuffle(d_inv, level, rng, block=10):
    """Each attribute's d_inv (n, m) exchanged between faces with a similar reading `level` of the
    reconstruction. A high reading has more room to fall and more often came from an inversion that raised it,
    which looks like repair without knowing anything about the photo; this keeps that and removes the rest."""
    n, out = len(level), np.empty_like(d_inv)
    for j in range(level.shape[1]):
        order = np.argsort(level[:, j], kind='stable')
        out[order, j] = d_inv[order[np.lexsort((rng.random(n), np.arange(n) // block))], j]
    return out


def ranks(x):
    _, where, count = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(count) - (count - 1) / 2)[where]


def spearman(x, y):
    if len(x) < 5:
        return np.nan
    a, b = ranks(x) - (len(x) + 1) / 2, ranks(y) - (len(x) + 1) / 2
    size = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / size) if size > 0 else np.nan


def beyond_recon(photo, y, recon, recon2):
    """Correlation of y with what the inversion did to the reading (reconstruction - photo), beyond what the
    reconstruction itself says. All on ranks.

    Regressing y on a noisy reading of the reconstruction leaves part of the real attribute behind, and the
    photo's reading picks it up: on simulated faces without any effect that called 8-45% of the cells
    significant at 99%. Here recon (r34) and recon2 (the judges) are two readings with separate errors, so
    cov(y, recon) cov(photo, recon2) / cov(recon, recon2) is the covariance of y and photo that goes through
    the reconstruction, free of reading error (about 1% false alarms in the same simulation)."""
    C = np.cov([ranks(v) for v in (y, photo, recon, recon2)])
    if min(np.diag(C)) <= 0 or C[2, 3] < .2 * np.sqrt(C[2, 2] * C[3, 3]):
        return np.nan
    return float(-(C[0, 1] - C[0, 2] * C[1, 3] / C[2, 3]) / np.sqrt(C[0, 0] * C[1, 1]))


def interval(data, n_boot, rng, level=99):
    """Bootstrap interval of beyond_recon over faces."""
    out = np.array([beyond_recon(*(v[i] for v in data)) for i in (rng.integers(len(data[0]), size=len(data[0]))
                                                                 for _ in range(n_boot))])
    out = out[np.isfinite(out)]
    if len(out) < .9 * n_boot:
        return np.nan, np.nan
    return tuple(np.percentile(out, [(100 - level) / 2, (100 + level) / 2]))


def match(accuracy, target):
    """(i, j, w): the target lies between strengths i and j, weight w on j. None if it is not covered."""
    hit = np.flatnonzero(accuracy >= target)
    if not len(hit) or (hit[0] == 0 and accuracy[0] > target):
        return None
    j = int(hit[0])
    if accuracy[j] == target:
        return j, j, 0.
    return j - 1, j, float((target - accuracy[j - 1]) / (accuracy[j] - accuracy[j - 1]))


def needed_strength(p0, p, d, arc, scales):
    """First strength at which one face's reading crosses 0.5 (interpolated on the logit) and the ArcFace
    there. Never: (inf, nan)."""
    s = np.concatenate(([0.], scales))
    margin = d * logit(np.concatenate(([p0], p)))
    identity = np.concatenate(([1.], arc))
    for i in range(1, len(s)):
        if margin[i] > 0:
            w = -margin[i - 1] / (margin[i] - margin[i - 1])
            return s[i - 1] + w * (s[i] - s[i - 1]), identity[i - 1] + w * (identity[i] - identity[i - 1])
    return np.inf, np.nan


def dependency(train, attrs):
    """(len(attrs), 40): change of each attribute's score per unit of an edited one, the other edited
    attributes held fixed (least squares on the training split)."""
    X = np.column_stack([train[:, attrs], np.ones(len(train))])
    return np.linalg.lstsq(X, train, rcond=None)[0][:len(attrs)]


# ---- tables -----------------------------------------------------------------------------------------------

def write(path, rows):
    if rows:
        with open(path, 'w', newline='', encoding='utf8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows({k: '' if isinstance(v, float) and not np.isfinite(v) else
                         round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def analyse(r, target=.9, n_boot=1000, n_shuffle=200, seed=1):
    """All tables of the report from the saved readings."""
    rng = np.random.default_rng(seed)
    attrs, scales = list(r['attrs']), np.asarray(r['scales'], float)
    photo, recon, edit = (np.asarray(r[k], float) for k in ('photo', 'recon', 'edit'))
    arc, direction, consensus = np.asarray(r['arc'], float), np.asarray(r['direction']), np.asarray(r['consensus'])
    colour0, colour = np.asarray(r['colour_recon'], float), np.asarray(r['colour_edit'], float)
    d_inv = recon - photo                                                    # (3, N, 40)
    judges = lambda x: (x[1] + x[2]) / 2
    slope = dependency(np.asarray(r['train'], float), attrs) if r.get('train') is not None else None

    inversion = []
    for j, name in enumerate(NAMES):
        inversion.append(dict(attribute=name, mean_change=float(d_inv[0, :, j].mean()),
                              mean_abs=float(np.abs(d_inv[0, :, j]).mean()),
                              r34_flipped=float(((photo[0, :, j] > .5) != (recon[0, :, j] > .5)).mean()),
                              judges_flipped=float((((photo[1:, :, j] > .5) != (recon[1:, :, j] > .5)).all(0)).mean()),
                              judges_mean_change=float(judges(d_inv)[:, j].mean()),
                              r34_vs_judges=spearman(d_inv[0, :, j], judges(d_inv)[:, j])))

    points, drifts, forgiven, needed = [], [], [], []
    colours = {}
    for a, g in enumerate(attrs):
        others = [j for j in range(40) if j != g]
        for d, label in DIRECTIONS:
            here = direction[a] == d
            face = here & consensus[a]
            n = int(face.sum())
            cell = dict(edit=EDITS.get(g, NAMES[g]), direction=label, n=n)
            m = None
            if n >= MIN_FACES:
                success = d * (edit[a, :, :, :, g] - .5) > 0                 # (S, 3, N)
                acc = success[:, :, face].mean(2)                            # (S, 3)
                m = match(acc[:, 1], target)
            if m is None:
                points.append(dict(cell, strength=np.nan, r18=np.nan, arcface=np.nan))
            else:
                i, j_, w = m
                at = lambda x: (1 - w) * x[i] + w * x[j_]
                points.append(dict(cell, strength=float(at(scales)), r18=float(at(acc[:, 2])),
                                   arcface=float(at(arc[a][:, face].mean(1)))))
                de = edit[a][:, :, face] - recon[None][:, :, face]           # (S, 3, n, 40)
                di = d_inv[:, face]
                dj = (de[:, 1] + de[:, 2]) / 2
                near = j_ if w >= .5 else i                                  # one measured strength, for per-face statistics
                moved = at(dj.mean(1))
                target_change = moved[g]
                for j in others:
                    expected = float(slope[a, j] * target_change) if slope is not None else np.nan
                    drifts.append(dict(cell, monitored=NAMES[j], judges=float(moved[j]), r34=float(at(de[:, 0].mean(1))[j]),
                                       expected_from_data=expected, beyond_expected=float(moved[j]) - expected,
                                       D=float(at(drift(di[0], de[:, 0]).mean(1))[j]),
                                       D_seg=float(at(segment_drift(di[0], de[:, 0]).mean(1))[j]),
                                       r34_sees_it=spearman(de[near, 0, :, j], dj[near, :, j])))
                for source, e in (('judges', dj[near][:, others]), ('r34', de[near, 0][:, others])):
                    total, own = np.abs(e).sum(), di[0][:, others]
                    share = lambda f, x: float(1 - f(x, e).sum() / total)
                    fake = [share(segment_drift, matched_shuffle(own, recon[0][face][:, others], rng)) for _ in range(n_shuffle)]
                    forgiven.append(dict(cell, d_edit_from=source, forgiven_D=share(drift, own),
                                         forgiven_D_seg=share(segment_drift, own), shuffled=float(np.mean(fake)),
                                         shuffled_high=float(np.percentile(fake, 97.5))))
                if g == 20:
                    colours[label] = dict(lip=colour[a, near][face, 0], lipstick=edit[a, near, 0][face][:, LIPSTICK],
                                          lipstick_judges=judges(edit[a, near])[face][:, LIPSTICK],
                                          skin=(colour[a, near] - colour0)[face, 1],
                                          pale=(edit[a, near, 0] - recon[0])[face][:, PALE])
            for faces, mask in (('all', here), ('consensus', face)):
                idx = np.flatnonzero(mask)
                row = dict(cell, faces=faces, n=len(idx))
                if len(idx) < MIN_FACES:
                    continue
                got = np.array([needed_strength(recon[1, f, g], edit[a, :, 1, f, g], d, arc[a, :, f], scales) for f in idx])
                before, after = d * logit(photo[0, idx, g]), d * logit(recon[0, idx, g])
                after2 = d * (logit(recon[1, idx, g]) + logit(recon[2, idx, g]))
                for outcome, y in (('needed strength', got[:, 0]), ('ArcFace at that strength', got[:, 1])):
                    ok = ~np.isnan(y)
                    if ok.sum() < MIN_FACES:
                        continue
                    data = [v[ok] for v in (before, y, after, after2)]
                    lo, hi = interval(data, n_boot, rng)
                    needed.append(dict(row, outcome=outcome, used=int(ok.sum()), never_reached=int(np.isinf(got[:, 0]).sum()),
                                       plain=spearman((after - before)[ok], y[ok]), beyond_recon=beyond_recon(*data),
                                       low=float(lo), high=float(hi)))

    seen = []
    male = attrs.index(20) if 20 in attrs else None
    if male is not None:
        women = consensus[male] & (direction[male] == 1)
        lips0 = colour0[women, 0]
        q = float(np.nanpercentile(lips0, 95)) if np.isfinite(lips0).sum() >= MIN_FACES else np.nan
        groups = [('real women (reconstruction)', lips0, recon[0][women][:, LIPSTICK], judges(recon)[women][:, LIPSTICK])]
        groups += [(f'Male {k}', v['lip'], v['lipstick'], v['lipstick_judges']) for k, v in colours.items()]
        for name, lip, score, both in groups:
            ok = np.isfinite(lip)
            if ok.sum() >= MIN_FACES:
                seen.append(dict(faces=name, n=int(ok.sum()), lip_a=float(lip[ok].mean()), vivid=float((lip[ok] > q).mean()),
                                 r34_lipstick=float(score[ok].mean()), judges_lipstick=float(both[ok].mean()),
                                 r34_vs_redness=spearman(lip[ok], score[ok])))
        for k, v in colours.items():
            ok = np.isfinite(v['skin'])
            if ok.sum() >= MIN_FACES:
                seen.append(dict(faces=f'Male {k}: skin lightness / Pale_Skin', n=int(ok.sum()), lip_a=np.nan, vivid=np.nan,
                                 r34_lipstick=np.nan, judges_lipstick=np.nan, r34_vs_redness=spearman(v['skin'][ok], v['pale'][ok])))
    return dict(inversion=inversion, points=points, drift=drifts, forgiven=forgiven, needed=needed, colour=seen,
                dependency=None if slope is None else [dict(edited=EDITS.get(g, NAMES[g]), **{NAMES[j]: float(slope[a, j])
                                                       for j in range(40)}) for a, g in enumerate(attrs)])


def table(head, rows):
    return ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(x) + ' |' for x in rows] + ['']


def report(t, r, target, top=8):
    num = lambda v, f='+.1f', k=100: 'NA' if v is None or not np.isfinite(v) else format(v * k, f)
    both = lambda x: f"{x['edit']} {x['direction']}"
    text = ['# ISDC 40 維語意漂移診斷', '',
            f"模型：`{r['meta'].get('checkpoint_dir')}` 第 {r['meta'].get('step')} 步，開發集 {np.asarray(r['recon']).shape[1]} 張。",
            f'機率變化以百分點表示。各方向分別對齊 R50 {target:.0%}。judges = R50 與 r18 的平均。NA = 對不到或人數不足 {MIN_FACES}。', '',
            '## 摘要', '']
    a = [x for x in t['needed'] if x['faces'] == 'all']
    hit = [x for x in a if np.isfinite(x['low']) and x['low'] * x['high'] > 0]
    f = [x for x in t['forgiven'] if x['d_edit_from'] == 'judges']
    beat = [x for x in f if x['forgiven_D_seg'] > max(x['shuffled_high'], x['shuffled'] + .02)]
    big = [x for x in t['drift'] if abs(x['judges']) >= .1 and np.isfinite(x['r34_sees_it'])]
    text += table(['問題', '結果', '怎麼判讀'], [
        ['扣掉重建圖讀值後，反演偏差還能預測編輯難度嗎', f'{len(hit)} / {len(a)} 組的 99% 區間不含 0（{", ".join(both(x) + " " + x["outcome"] for x in hit) or "無"}）',
         f'純屬巧合時期望值約 {len(a) * .01:.1f} 組'],
        ['知道反演偏差，比拿別人的偏差更能區分修復嗎', f'{len(beat)} / {len(f)} 組高於打亂的 97.5% 分位且至少多 2 點', '多數組都高於打亂，「反演感知」才有依據'],
        ['r34 看得到評審看到的漂移嗎', f'漂移 10 點以上的 {len(big)} 項，相關中位數 {num(float(np.median([x["r34_sees_it"] for x in big])) if big else np.nan, ".2f", 1)}',
         '越接近 1，用 r34 監督越可能真的減少漂移'],
        ['口紅分數看得到唇色變紅嗎', '；'.join(f'{x["faces"]} {num(x["r34_vs_redness"], ".2f", 1)}' for x in t['colour'] if np.isfinite(x['lip_a'])) or 'NA',
         '相關低，表示 40 維分數管不到過紅，需要影像顏色指標']])
    text += ['## 對齊點', ''] + table(['編輯', 'n', '強度', 'r18 %', 'ArcFace'], [
        [both(x), str(x['n']), num(x['strength'], '.2f', 1), num(x['r18'], '.1f'), num(x['arcface'], '.3f', 1)] for x in t['points']])
    text += ['## 1. 反演造成的變化（平均絕對值最大的 12 項與五個編輯屬性）', '']
    order = sorted(t['inversion'], key=lambda x: -x['mean_abs'])
    chosen = [x for i, x in enumerate(order) if i < 12 or NAMES.index(x['attribute']) in EDITS]
    text += table(['屬性', 'r34 平均變化', 'r34 平均絕對值', 'r34 判斷相反 %', '兩評審都判斷相反 %', 'r34 與評審相關'], [
        [x['attribute'], num(x['mean_change']), num(x['mean_abs'], '.1f'), num(x['r34_flipped'], '.1f'), num(x['judges_flipped'], '.1f'),
         num(x['r34_vs_judges'], '.2f', 1)] for x in chosen])
    text += [f'## 2. 編輯造成的漂移（每種編輯依評審取前 {top} 項，完整 39 項見 drift.csv）', '',
             '「資料預期」= 訓練集中目標屬性改變同樣幅度時，該屬性平均的差異（固定其他四個編輯屬性）。它是相關性，不代表允許改變。', '']
    for p in t['points']:
        rows = sorted((x for x in t['drift'] if both(x) == both(p)), key=lambda x: -abs(x['judges']))[:top]
        if rows:
            text += [f'### {both(p)}（{p["n"]} 張）', ''] + table(['屬性', '評審', 'r34', '資料預期', '超出預期', 'D', 'D_seg', 'r34 與評審相關'], [
                [x['monitored'], num(x['judges']), num(x['r34']), num(x['expected_from_data']), num(x['beyond_expected']),
                 num(x['D'], '.1f'), num(x['D_seg'], '.1f'), num(x['r34_sees_it'], '.2f', 1)] for x in rows])
    text += ['## 3. 「反演感知」放過了多少漂移', '',
             '不罰的比例 = 1 − ΣD / Σ|d_edit|（39 項、不加權）。先看 d_edit 來自評審的列：r34 對重建圖的讀值誤差會同時進入兩個差，造成假的修復（完全沒有修復的模擬資料，r34 列也會比打亂高約 12 點）。',
             '「打亂」= 換成重建圖讀值相近的別張臉的反演偏差（D_seg）。D 比 D_seg 多放過的部分，是修過頭、越過原圖的變化。', '']
    text += table(['編輯', 'd_edit 來源', 'D 不罰 %', 'D_seg 不罰 %', '打亂 %', '打亂 97.5% 分位'], [
        [both(x), x['d_edit_from'], num(x['forgiven_D'], '.1f'), num(x['forgiven_D_seg'], '.1f'), num(x['shuffled'], '.1f'),
         num(x['shuffled_high'], '.1f')] for x in t['forgiven']])
    text += ['## 4. 反演偏差能不能預測每張臉的編輯難度', '',
             'x = 反演把目標屬性往編輯方向推了多少（r34 logit）。「扣除後」= 扣掉重建圖讀值本身能解釋的部分，並用評審的第二次讀值抵消讀值誤差。* = 99% 區間不含 0。',
             '所需強度：負值 = 反演已經往編輯方向推的臉，需要的強度較小。「原始相關」混有重建圖讀值的影響，不能單獨引用。', '']
    text += table(['編輯', '臉', '對象', 'n', '到不了', '原始相關', '扣除後', '99% 區間'], [
        [both(x), x['faces'], x['outcome'], str(x['used']), str(x['never_reached']), num(x['plain'], '+.2f', 1), num(x['beyond_recon'], '+.2f', 1),
         f"[{num(x['low'], '+.2f', 1)}, {num(x['high'], '+.2f', 1)}]" + ('*' if x['low'] * x['high'] > 0 else '')] for x in t['needed']])
    text += ['## 5. 分類器分數看不看得到顏色', '', 'vivid = 唇色 a* 高於真實女性重建圖第 95 百分位的比例。最後一欄 = r34 分數與實測顏色的 Spearman。', '']
    text += table(['臉', 'n', '唇色 a*', 'vivid %', 'r34 口紅 %', '評審口紅 %', '分數與顏色相關'], [
        [x['faces'], str(x['n']), num(x['lip_a'], '.1f', 1), num(x['vivid'], '.0f'), num(x['r34_lipstick'], '.0f'), num(x['judges_lipstick'], '.0f'),
         num(x['r34_vs_redness'], '.2f', 1)] for x in t['colour']])
    return '\n'.join(text)


def save_tables(out, r, target, n_boot):
    t = analyse(r, target, n_boot)
    for name in ('inversion', 'points', 'drift', 'forgiven', 'needed', 'colour', 'dependency'):
        write(out / f'{name}.csv', t[name])
    text = report(t, r, target)
    (out / 'report.md').write_text(text, encoding='utf8')
    print(text)


# ---- reading the faces ------------------------------------------------------------------------------------

def training_scores(path, index_file, limit=20000):
    """r34's 40 scores of training photos (split 0). None without a 40-attribute file."""
    import pandas as pd
    if not os.path.exists(path):
        print(f'[WARN] no {path}: the expected-from-data columns stay empty')
        return None
    store = torch.load(path, map_location='cpu')
    if not (isinstance(store, dict) and 'paths' in store and 'values' in store):
        print(f'[WARN] {path} has no paths / values: the expected-from-data columns stay empty')
        return None
    df = pd.read_csv(index_file, index_col=None)
    keep = set(df[~df['split'].values.astype(bool)]['path'].values)
    rows = [i for i, p in enumerate(store['paths']) if p in keep][:limit]
    values = torch.as_tensor(store['values'])[rows].float()
    if values.ndim != 2 or values.shape[1] < 40 or len(values) < 1000:
        print(f'[WARN] {path}: unexpected shape {tuple(values.shape)}, the expected-from-data columns stay empty')
        return None
    if ((values[:, :40] == 0) | (values[:, :40] == 1)).all():
        print(f'[NOTE] {path} holds 0/1 labels, not probabilities')
    return values[:, :40].numpy()


def collect(args, out):
    import torchvision.transforms as T
    from torch.utils.data import DataLoader, Subset

    import evaluation.evaluate_sdflow as E
    from common.face_parser import FaceParser
    from models.arcface import ArcFaceJudge
    from models.dataset import SDFlowDataset
    from scripts.editing_curves import load_photo, parse_seg
    from scripts.shortcut_budget_audit import above_nose_tip, region
    from scripts.shortcut_guard import lab

    E._RESIZE_MODE = args.eval_resize
    prior, conditioner, G, id_net, teacher, _, bank = E.load_models(args)
    _, _, _, r50, _, r18 = E.build_optional_judges(args, args.attribute_index, id_net)
    if r50 is None or r18 is None:
        raise SystemExit('Needs both judges: --independent_attr_weights (R50) and --celeba_attr_judge_weights (r18)')
    arcface = ArcFaceJudge(args.arcface_weights)
    parser = FaceParser(weights_path=args.face_parser_weights).cuda().eval()
    attrs = [int(g) for g in args.attribute_index]
    tf = T.Compose([T.ToTensor(), T.Resize((args.img_size, args.img_size)), T.Normalize(mean=.5, std=.5)])
    ds = SDFlowDataset(index_file=args.index_file, image_root=args.image_root, latents_file=args.latent_file,
                       preds_file=args.preds_file, train=False, transform=tf)
    n = min(args.num_samples, len(ds))
    loader = DataLoader(Subset(ds, range(n)), batch_size=args.batch, num_workers=args.workers, shuffle=False)
    small = lambda x: E.resize_for_judge(x, (256, 256))              # photo, reconstruction and edits alike

    def read(x):
        return torch.stack([torch.sigmoid(teacher(x)[0])[:, :40], torch.sigmoid(r50(x)[0])[:, :40], r18.scores(x)[:, :40]])

    def colours(x, upper=None):
        """lip a*, then L*, a*, b* of the skin above the source's nose tip."""
        seg, c = parse_seg(parser, x)[:, 0], lab(x)
        upper = above_nose_tip(seg) if upper is None else upper
        return torch.cat((region(c, (seg == 12) | (seg == 13))[0][:, 1:2], region(c, (seg == 1) & upper)[0]), 1), upper

    parts = {k: [] for k in ('photo', 'recon', 'edit', 'arc', 'direction', 'consensus', 'colour_recon', 'colour_edit', 'arc_recon')}
    axis = dict(photo=1, recon=1, edit=3, arc=2, direction=1, consensus=1, colour_recon=0, colour_edit=2, arc_recon=0)
    fixed = dict(attrs=attrs, scales=list(args.scales), train=training_scores(args.train_scores, args.index_file),
                 meta=dict(checkpoint_dir=str(args.checkpoint_dir), step=args.step, bank=bank is not None,
                           bank_mode=getattr(bank, 'bank_mode', None), bank_mix=getattr(bank, 'bank_mix', None),
                           layer_gate=getattr(prior, 'layer_gate', None) is not None, eval_resize=args.eval_resize,
                           files=[str(x) for x in ds.image_list[:n]]))

    def save():
        r = dict(fixed, **{k: torch.cat(v, axis[k]).numpy() for k, v in parts.items()})
        torch.save(r, out / 'readings.tmp')
        os.replace(out / 'readings.tmp', out / 'readings.pt')
        return r

    done = 0
    with torch.no_grad():
        for img, w, _ in loader:
            img, w = img.cuda(), w.cuda()
            _, h, a = conditioner.make_condition(img, w, id_net)
            photo = small(torch.cat([load_photo(ds, i, w.device) for i in range(done, done + len(w))]))
            src = small(G([w], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1))
            p, s, id0 = read(photo), read(src), arcface.extract(src)
            c0, upper = colours(src)
            d = (1 - 2 * (s[1][:, attrs] > .5).float()).T                                     # (A, B), by R50
            both = s[1:][:, :, attrs]
            clear = (((both > HI).all(0)) | ((both < LO).all(0))).T
            edits, ids, cols = [], [], []
            for li, g in enumerate(attrs):
                for sc in args.scales:
                    torch.manual_seed(1)       # the ODE solver's random probe: the same edit every time
                    face = small(E.edit_single_attribute(prior, conditioner, G, id_net, img, w, a, h, li, sc, direction_bank=bank,
                                                         attr_global_idx=g, direction=d[li]))
                    edits.append(read(face).cpu())
                    ids.append((id0 * arcface.extract(face)).sum(1).cpu())
                    cols.append(colours(face, upper)[0].cpu())
            grid = lambda v: torch.stack(v).reshape(len(attrs), len(args.scales), *v[0].shape)
            for k, v in dict(photo=p, recon=s, direction=d.long(), consensus=clear, colour_recon=c0,
                             arc_recon=(arcface.extract(photo) * id0).sum(1)).items():
                parts[k].append(v.cpu())
            parts['edit'].append(grid(edits))
            parts['arc'].append(grid(ids))
            parts['colour_edit'].append(grid(cols))
            if done == 0 and not all(torch.isfinite(x[-1]).all() for x in (parts['photo'], parts['recon'], parts['edit'], parts['arc'])):
                raise SystemExit('Non-finite readings on the first batch')
            before, done = done, done + len(w)
            print(done, '/', n, flush=True)
            if before // 100 != done // 100:
                save()
    return save()


def main():
    if any(x.startswith('--from_readings') for x in sys.argv):
        p = argparse.ArgumentParser()
        p.add_argument('--from_readings', type=Path, required=True)
        p.add_argument('--target', type=float, default=.9)
        p.add_argument('--boot', type=int, default=1000)
        a = p.parse_args()
        # own file of this script (numpy arrays inside); torch >= 2.6 needs the flag, 1.11 does not know it
        try:
            r = torch.load(a.from_readings, map_location='cpu', weights_only=False)
        except TypeError:
            r = torch.load(a.from_readings, map_location='cpu')
        return save_tables(a.from_readings.parent, r, a.target, a.boot)

    import evaluation.evaluate_sdflow as E
    from scripts.phase1_5 import reserve_output
    p = E.build_parser()
    if '--arcface_weights' not in p._option_string_actions:
        p.add_argument('--arcface_weights', default='./data/model_ir_se50.pth')
    p.add_argument('--scales', nargs='+', type=float, default=list(SCALES))
    p.add_argument('--train_scores', default='./data/ffhq_e4e_preds_continuous.pth', help='r34 40-attribute scores of the photos')
    p.add_argument('--target', type=float, default=.9, help='R50 accuracy at which the edits are compared')
    p.add_argument('--boot', type=int, default=1000)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--out_dir', type=Path)
    p.set_defaults(independent_attr_weights='./data/r50_celebahq_eval.pth', independent_attr_backbone='r50')
    args = E.apply_run_config(p.parse_args())
    if args.sample_offset != 0 or args.num_samples > 500:
        p.error('Development faces only: --sample_offset 0, --num_samples up to 500')
    if args.scales != sorted(set(args.scales)) or min(args.scales) <= 0:
        p.error('--scales must be positive and increasing')
    if args.preserve_boundaries or args.id_project_gamma > 0:
        p.error('Run without --preserve_boundaries / --id_project_gamma')
    if args.step is None:
        args.step = E._latest_step(args.checkpoint_dir)
    # Before any folder is made: scripts.train_g1 refuses to train into a run folder that already exists.
    if args.step is None or not os.path.exists(E._ckpt_path(args.checkpoint_dir, 'prior', args.step)):
        p.error(f'No prior checkpoint (step {args.step}) in {args.checkpoint_dir}: is the training finished?')
    out = reserve_output(args.out_dir or Path(args.checkpoint_dir) / 'isdc_diagnosis')
    print('Output:', out, flush=True)
    r = collect(args, out)
    (out / 'run.json').write_text(json.dumps(dict(r['meta'], scales=r['scales'], target=args.target, torch=str(torch.__version__)),
                                             indent=2, default=str), encoding='utf8')
    save_tables(out, r, args.target, args.boot)
    print('Finished:', out)


if __name__ == '__main__':
    main()
