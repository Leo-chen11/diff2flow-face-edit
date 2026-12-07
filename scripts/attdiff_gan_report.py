"""The fixed rules of the AttDiff-GAN reproduction (scripts/run_attdiff_all.sh) and its final report.

Every decision the automatic run takes is made here, by rules written before any result exists:
  init_criteria   writes <root>/criteria.json once (never overwritten): the reproduction criteria, timestamped
  judge_gate      the ResNet-18 judge must read real test images well (mean of the 3 attributes)
  extend_scales   DiffAE calibration: the scales to add when the paper's accuracy is outside our scale range
  choose_ref      the FID reference set, chosen ONLY from the DiffAE calibration (before AttDiff-GAN is scored):
                  the one whose FID at the paper's accuracy is closer to the paper's DiffAE row
  smoke_gate      after training, 16 edits per task must reach the target attribute at least half the time;
                  otherwise the 15-hour edit is not started (training failed; nothing is tuned automatically)
  report          <root>/REPORT.md: the checks, the calibration, Tables II / III vs the paper, the verdict on each
                  criterion, the sensitivity runs
Nothing here changes an AttDiff-GAN setting in response to its own results.
"""
import argparse
import datetime
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.attdiff_gan_eval import ORDER, PAPER, PAPER_DIFFAE
from scripts.attdiff_gan_edit import TASK_NAME

TASKS = [TASK_NAME[o] for o in ORDER]
DEFAULT_CRITERIA = {
    'avg_fid_tol': 3.0,          # |our average FID - paper's| <= this
    'avg_acc_tol': 2.0,          # |our average Acc - paper's| <= this (percentage points)
    'patterns': [                # the per-task pattern of the paper's Tables II and III
        ['lowest_acc', '-Young'], ['lowest_fid', '+Smile'], ['highest_fid', '+Young'], ['min_acc', '+Male', 98.0]],
    'calib_mean_abs_tol': 5.0,   # DiffAE calibration: mean |FID difference| at the paper's accuracy <= this
    'judge_min_mean_acc': 0.90,  # the judge on real test images (paper: 95.0%)
    'smoke_min_acc': 50.0,       # smoke edits: average Acc (latent) >= this, else stop
}


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def init_criteria(root):
    p = os.path.join(root, 'criteria.json')
    if os.path.exists(p):
        print(f'{p} exists (kept: criteria are fixed before the results)')
        return
    os.makedirs(root, exist_ok=True)
    json.dump({**DEFAULT_CRITERIA, 'created': datetime.datetime.now().isoformat(timespec='seconds')},
              open(p, 'w'), indent=1)
    print(f'wrote {p}')


def judge_gate(scores, crit):
    acc = load(scores)['settings']['judge_real_acc']
    m = sum(acc) / len(acc)
    print(f'judge on real test images: {", ".join(f"{a:.1%}" for a in acc)} (mean {m:.1%}, required {crit["judge_min_mean_acc"]:.0%})')
    return m >= crit['judge_min_mean_acc']


def extend_scales(bout, scales):
    c = load(os.path.join(bout, 'calibration_target_test.json'))
    new = list(scales)
    if c and c['need_smaller']:
        lo = min(scales); new += [round(lo * 0.5, 3), round(lo * 0.75, 3)]
    if c and c['need_larger']:
        hi = max(scales); new += [round(hi + 0.2, 3), round(hi + 0.5, 3)]
    new = sorted(set(new))
    if new != sorted(set(scales)):
        print(' '.join(f'{s:g}' for s in new))


def choose_ref(root, bout, crit):
    cands = {r: load(os.path.join(bout, f'calibration_{r}.json'))
             for r in ('target_test', 'all_test', 'target_train', 'all_train')}
    cands = {r: c for r, c in cands.items() if c and c['mean_abs_diff'] is not None}
    if not cands:
        ref, why = 'target_test', 'no calibration could be read: the default'
    else:
        ref = min(cands, key=lambda r: (cands[r]['mean_abs_diff'], r != 'target_test'))
        why = 'smaller mean |FID difference| to the paper\'s DiffAE row at the paper\'s accuracy: ' + ', '.join(
            f'{r} {c["mean_abs_diff"]:.2f} ({c["n_read"]} tasks)' for r, c in cands.items())
    matched = bool(cands) and cands[ref]['mean_abs_diff'] <= crit['calib_mean_abs_tol']
    out = {'fid_ref': ref, 'why': why, 'calibration_matched': matched,
           'decided': datetime.datetime.now().isoformat(timespec='seconds'),
           'candidates': {r: {k: c[k] for k in ('mean_diff', 'mean_abs_diff', 'n_read')} for r, c in cands.items()}}
    json.dump(out, open(os.path.join(root, 'protocol.json'), 'w'), indent=1)
    print(ref)


def smoke_gate(scores, crit):
    s = load(scores)
    avg = s['latent']['Average']['acc'] if s and s.get('latent', {}).get('Average') else 0.0
    print(f'smoke latent average Acc {avg:.1f} (required {crit["smoke_min_acc"]:.0f})')
    return avg >= crit['smoke_min_acc']


def main_edits(run):
    """the main edit folder: EMA weights, alpha 0.9, mask on, the latest step"""
    c = [d for d in glob.glob(os.path.join(run, 'edits_s*_ema_a0.9')) if os.path.isdir(d)]
    return sorted(c)[-1] if c else None


def verdict(row, paper, crit):
    """row: our scores for one table; paper: list of (fid, acc) in ORDER + average"""
    out = []
    if not row or not row.get('Average') or not row['Average'].get('complete', True):
        return [('complete table', False, 'not all six tasks were scored')]
    pf, pa = paper[-1]
    of, oa = row['Average']['fid'], row['Average']['acc']
    out.append((f'average FID within ±{crit["avg_fid_tol"]:g} of {pf}', abs(of - pf) <= crit['avg_fid_tol'], f'{of:.2f}'))
    out.append((f'average Acc within ±{crit["avg_acc_tol"]:g} of {pa}', abs(oa - pa) <= crit['avg_acc_tol'], f'{oa:.2f}'))
    acc = {t: row[t]['acc'] for t in TASKS}; fid = {t: row[t]['fid'] for t in TASKS}
    for p in crit['patterns']:
        if p[0] == 'lowest_acc':
            got = min(acc, key=acc.get); out.append((f'lowest Acc is {p[1]}', got == p[1], got))
        elif p[0] == 'lowest_fid':
            got = min(fid, key=fid.get); out.append((f'lowest FID is {p[1]}', got == p[1], got))
        elif p[0] == 'highest_fid':
            got = max(fid, key=fid.get); out.append((f'highest FID is {p[1]}', got == p[1], got))
        elif p[0] == 'min_acc':
            out.append((f'{p[1]} Acc >= {p[2]:g}', acc[p[1]] >= p[2], f'{acc[p[1]]:.2f}'))
    return out


def table(row, paper, label):
    head = TASKS + ['Average']
    l = ['| | ' + ' | '.join(head) + ' |', '|---|' + '---|' * len(head),
         f'| {label} (paper) | ' + ' | '.join(f'{a:.2f} / {b:.2f}' for a, b in paper) + ' |',
         '| ours | ' + ' | '.join(f'{row[h]["fid"]:.2f} / {row[h]["acc"]:.2f}' if row and row.get(h) else '--'
                                  for h in head) + ' |']
    return l


def report(root):
    crit = load(os.path.join(root, 'criteria.json')) or DEFAULT_CRITERIA
    proto = load(os.path.join(root, 'protocol.json')) or {'fid_ref': 'target_test'}
    ref = proto['fid_ref']
    L = ['# AttDiff-GAN 重現報告', '', f'產生時間 {datetime.datetime.now().isoformat(timespec="seconds")}；'
         f'判準建立於 {crit.get("created", "?")}（在任何結果之前），FID 參考集 `{ref}`。每格是 FID / Acc。', '']

    L += ['## 1. 量尺檢查（DiffAE 基線）', '']
    bout = os.path.join(root, 'diffae_baseline')
    cal = load(os.path.join(bout, f'calibration_{ref}.json'))
    if cal:
        L += [f'在論文的 Acc 讀我們的 FID（{cal["n_read"]} 個任務讀得到）：平均差 {cal["mean_diff"]:+.2f}，'
              f'平均絕對差 {cal["mean_abs_diff"]:.2f}（門檻 {crit["calib_mean_abs_tol"]:g}）→ '
              + ('**量尺一致**' if proto.get('calibration_matched') else '**量尺未對齊**：下面 AttDiff-GAN 跟論文的差距可能部分來自評估方式'), '',
              '| 任務 | 論文 Acc | 論文 FID | 我們在該 Acc 的 FID | 狀態 |', '|---|---|---|---|---|']
        for t, v in cal['tasks'].items():
            ours = '--' if v['our_fid'] is None else f'{v["our_fid"]:.2f}'
            L.append(f'| {t} | {v["paper_acc"]:.2f} | {v["paper_fid"]:.2f} | {ours} | {v["status"]} |')
        L += ['', f'FID 參考集的決定：{proto.get("why", "預設")}', '']
    else:
        L += ['（DiffAE 基線還沒有結果）', '']

    L += ['## 2. AttDiff-GAN 主結果', '']
    run = os.path.join(root, 'paper')
    me = main_edits(run)
    s = load(os.path.join(me, f'scores_{ref}.json')) if me else None
    if s:
        L += [f'權重 `{me}`；判定器在真實測試圖：' + ', '.join(f'{a:.1%}' for a in s['settings']['judge_real_acc'])
              + '（論文 95.0%）', '']
        n_pass = n_all = 0
        for mode, paper, name in (('latent', PAPER['latent'], 'Table II（latent-guided）'),
                                  ('reference', PAPER['reference'], 'Table III（reference-guided）')):
            row = s.get(mode)
            L += [f'### {name}', ''] + table(row, paper, 'AttDiff-GAN') + ['', '| 判準 | 結果 | 我們的值 |', '|---|---|---|']
            for what, ok, val in verdict(row, paper, crit):
                L.append(f'| {what} | {"通過" if ok else "未通過"} | {val} |'); n_pass += ok; n_all += 1
            L.append('')
        concl = '重現成立' if n_pass == n_all else ('部分重現' if n_pass >= n_all / 2 else '未能重現')
        L += [f'**判定：{concl}**（{n_pass}/{n_all} 項判準通過）'
              + ('' if proto.get('calibration_matched', True) else '；量尺未對齊，結論要保守'), '']
    else:
        L += ['（主實驗還沒有結果）', '']

    L += ['## 3. 假設敏感度（latent-guided，只改推論）', '',
          '| 設定 | 平均 FID | 平均 Acc | 跟主結果差（FID / Acc） |', '|---|---|---|---|']
    base = s['latent']['Average'] if s and s.get('latent', {}).get('Average') else None
    variants = [('主結果（EMA、α 0.9、遮罩）', me)]
    if me:
        stem = os.path.basename(me).replace('_ema_a0.9', '')
        variants += [('α 1.0（論文寫法）', os.path.join(run, f'{stem}_ema_a1')),
                     ('不加遮罩', os.path.join(run, f'{stem}_ema_a0.9_nomask')),
                     ('原始權重（不用 EMA）', os.path.join(run, f'{stem}_raw_a0.9'))]
    for name, d in variants:
        v = load(os.path.join(d, f'scores_{ref}.json')) if d else None
        a = v['latent']['Average'] if v and v.get('latent', {}).get('Average') else None
        if a is None:
            L.append(f'| {name} | -- | -- | 還沒跑 |'); continue
        dd = f'{a["fid"] - base["fid"]:+.2f} / {a["acc"] - base["acc"]:+.2f}' if base else '--'
        L.append(f'| {name} | {a["fid"]:.2f} | {a["acc"]:.2f} | {dd} |')
    L += ['', '差距小：我們的假設不影響結論。差距大：報告要寫出範圍，不挑最好的那個。', '']

    extra = [(n, os.path.join(root, n)) for n in ('flip', 'seed1') if os.path.isdir(os.path.join(root, n))]
    if extra:
        L += ['## 4. 額外訓練', '', '| 訓練 | Table II 平均 | Table III 平均 |', '|---|---|---|']
        for n, r in extra:
            e = main_edits(r); v = load(os.path.join(e, f'scores_{ref}.json')) if e else None
            cell = lambda m: (f'{v[m]["Average"]["fid"]:.2f} / {v[m]["Average"]["acc"]:.2f}'
                              if v and v.get(m, {}).get('Average') else '--')
            L.append(f'| {n} | {cell("latent")} | {cell("reference")} |')
        L.append('')
    text = '\n'.join(L) + '\n'
    open(os.path.join(root, 'REPORT.md'), 'w').write(text)
    print(text)
    print(f'saved {os.path.join(root, "REPORT.md")}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['init_criteria', 'judge_gate', 'extend_scales', 'choose_ref', 'smoke_gate', 'report'])
    ap.add_argument('--root', default='./output/attdiff_gan')
    ap.add_argument('--scores', default=None)
    ap.add_argument('--scales', type=float, nargs='*', default=None)
    args = ap.parse_args()
    crit = load(os.path.join(args.root, 'criteria.json')) or DEFAULT_CRITERIA
    bout = os.path.join(args.root, 'diffae_baseline')
    if args.cmd == 'init_criteria':
        init_criteria(args.root)
    elif args.cmd == 'judge_gate':
        sys.exit(0 if judge_gate(args.scores, crit) else 3)
    elif args.cmd == 'extend_scales':
        extend_scales(bout, args.scales)
    elif args.cmd == 'choose_ref':
        choose_ref(args.root, bout, crit)
    elif args.cmd == 'smoke_gate':
        sys.exit(0 if smoke_gate(args.scores, crit) else 3)
    else:
        report(args.root)


if __name__ == '__main__':
    main()
