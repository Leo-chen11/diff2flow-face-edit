"""Score AttDiff-GAN edits as the paper's Tables II (latent-guided) and III (reference-guided) do: per task FID
(edited images vs real test images that have the target attribute) and Acc (share of edited images that a
ResNet-18 CelebA-HQ attribute classifier reads as having the target attribute), then the average.
The paper's own numbers are printed beside ours.

The judge: a ResNet-18 trained on this train split (paper: 95.0% on the test set), e.g.
    python -m scripts.train_attr_classifier --backbone r18 --train_dir data/attdiff_celebahq/train \
        --val_dir data/attdiff_celebahq/test --out data/attdiff_r18_judge.pth
FID: torchmetrics' FrechetInceptionDistance (2048-d Inception pool features) on 256 x 256 images.

    python -m scripts.attdiff_gan_eval --edits output/attdiff_gan/paper/edits_s0101940_ema_a0.9
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torchvision.transforms.functional as TF
from PIL import Image

from models.attdiff_gan import TAGS, TAG_TO_CELEBA
from scripts.attdiff_gan_edit import TASK_NAME, task_dir
from training.train_attdiff_gan import FaceDataset, read_split

ORDER = [('Smiling', 1), ('Smiling', 0), ('Young', 1), ('Young', 0), ('Male', 1), ('Male', 0)]
PAPER = {   # AttDiff-GAN rows of Tables II and III: (FID, Acc) per task in ORDER, then the average
    'latent': [(17.61, 99.48), (25.48, 97.38), (37.12, 96.40), (26.15, 86.58), (28.50, 100.0), (32.93, 99.54),
               (27.96, 96.56)],
    'reference': [(17.76, 99.16), (25.56, 97.95), (36.17, 94.96), (26.22, 87.18), (28.19, 99.87), (33.29, 99.09),
                  (28.03, 96.36)],
}


PAPER_DIFFAE = {   # DiffAE row of Table II (the semantic-direction baseline; latent table only)
    'latent': [(20.42, 94.21), (25.50, 90.86), (47.43, 78.59), (26.27, 92.22), (42.98, 96.76), (41.77, 97.01),
               (34.06, 91.60)],
}


def load_judge(path, backbone, device):
    from models.attribute_estimator import AttributeClassifier
    m = AttributeClassifier(backbone=backbone)
    sd = torch.load(path, map_location='cpu', weights_only=False)
    m.load_state_dict(sd.get('state_dict', sd) if isinstance(sd, dict) and 'state_dict' in sd else sd)
    return m.to(device).eval()


def batches(items, n):
    for k in range(0, len(items), n):
        yield items[k:k + n]


@torch.no_grad()
def judge_probs(judge, imgs_m11, cidx):
    logits, _ = judge.forward_attr(imgs_m11)
    return torch.sigmoid(logits[:, cidx].float())


def load_png(p):
    return TF.to_tensor(Image.open(p).convert('RGB'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--edits', required=True, help='attdiff_gan_edit.py output folder')
    ap.add_argument('--data_root', default='./data/attdiff_celebahq')
    ap.add_argument('--judge', default='./data/attdiff_r18_judge.pth')
    ap.add_argument('--judge_backbone', default='r18', choices=['r18', 'r34', 'r50'])
    ap.add_argument('--fid_ref', default='target_test', choices=['target_test', 'all_test', 'target_train', 'all_train'],
                    help='real images of the FID: test (default) or train images, with the target attribute or all of '
                         'them. The train sets are about 10x larger, so the real side adds far less small-sample bias '
                         '(their Inception features are cached in <data_root>/inception_train.pt)')
    ap.add_argument('--batch', type=int, default=50)
    ap.add_argument('--suffix', default='', help='appended to the scores_<fid_ref> file names')
    ap.add_argument('--method', default='attdiff', choices=['attdiff', 'diffae'],
                    help='which paper row to print beside ours (diffae: scripts/diffae_baseline_edit.py output)')
    args = ap.parse_args()
    paper, pname = (PAPER, 'AttDiff-GAN') if args.method == 'attdiff' else (PAPER_DIFFAE, 'DiffAE')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
    except ImportError:
        raise SystemExit('pip install torchmetrics torch-fidelity')

    paths, labels = read_split(args.data_root, 'test')
    hq = [int(os.path.splitext(os.path.basename(p))[0]) for p in paths]
    ds = FaceDataset(paths, labels, flip=False)
    judge = load_judge(args.judge, args.judge_backbone, device)

    # real test images, once: judge accuracy (sanity vs the paper's 95.0%) and Inception features per FID set
    real_sets = {}
    for tg in TAGS:
        i = TAGS.index(tg)
        for jt in (0, 1):
            real_sets[(tg, jt)] = list(range(len(paths))) if args.fid_ref == 'all_test' \
                else (labels[:, i] == jt).nonzero().flatten().tolist()
    correct = torch.zeros(len(TAGS))
    cidx = [TAG_TO_CELEBA[t] for t in TAGS]
    fid_all = FrechetInceptionDistance(feature=2048, normalize=True).to(device)   # only its Inception network is used
    per_img_feat = {}
    print(f'real test images: {len(paths)}', flush=True)
    for ids in batches(list(range(len(paths))), args.batch):
        x = torch.stack([ds[(k, 0, 0, 0)][0] for k in ids]).to(device)          # [-1, 1], 256
        p = judge_probs(judge, x, cidx).cpu()
        correct += ((p > 0.5).float() == labels[ids]).float().sum(0)
        feats = fid_all.inception(((x + 1) / 2 * 255).byte())      # as torchmetrics' update(normalize=True)
        for k, f in zip(ids, feats.double().cpu()):
            per_img_feat[k] = f
    acc_real = correct / len(paths)
    real_feat = per_img_feat                     # index -> feature of the real set the FID uses
    if args.fid_ref in ('target_train', 'all_train'):
        tr_paths, tr_labels = read_split(args.data_root, 'train')
        cache = os.path.join(args.data_root, 'inception_train.pt')
        feats = torch.load(cache) if os.path.exists(cache) else None
        if feats is None or feats.shape[0] != len(tr_paths):
            print(f'Inception features of {len(tr_paths)} train images (once; cached in {cache})', flush=True)
            tr_ds = FaceDataset(tr_paths, tr_labels, flip=False)
            out = []
            for ids in batches(list(range(len(tr_paths))), args.batch):
                x = torch.stack([tr_ds[(k, 0, 0, 0)][0] for k in ids]).to(device)
                out.append(fid_all.inception(((x + 1) / 2 * 255).byte()).half().cpu())
            feats = torch.cat(out)
            torch.save(feats, cache)
        real_feat = {k: f.double() for k, f in enumerate(feats)}
        for tg in TAGS:
            i = TAGS.index(tg)
            for jt in (0, 1):
                real_sets[(tg, jt)] = list(range(len(tr_paths))) if args.fid_ref == 'all_train' \
                    else (tr_labels[:, i] == jt).nonzero().flatten().tolist()
    print('judge on real test images: ' + ', '.join(f'{t} {a:.1%}' for t, a in zip(TAGS, acc_real))
          + f' (mean {acc_real.mean():.1%}; the paper\'s ResNet-18: 95.0%)', flush=True)

    def fid_from(real_feats, fake_feats):
        """the standard Frechet distance (pytorch-fid's formula) on the two Inception feature sets"""
        import numpy as np
        from scipy import linalg
        r, f = torch.stack(real_feats).numpy(), torch.stack(fake_feats).numpy()
        mu1, mu2 = r.mean(0), f.mean(0)
        s1, s2 = np.cov(r, rowvar=False), np.cov(f, rowvar=False)
        covmean = linalg.sqrtm(s1.dot(s2))            # (no disp=: removed in recent scipy)
        if not np.isfinite(covmean).all():
            off = np.eye(s1.shape[0]) * 1e-6
            covmean = linalg.sqrtm((s1 + off).dot(s2 + off))
        covmean = covmean.real
        return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))

    results = {'settings': {'fid_ref': args.fid_ref, 'judge': args.judge, 'judge_real_acc': acc_real.tolist()}}
    md = []
    for mode in ('latent', 'reference'):
        mdir = os.path.join(args.edits, mode)
        if not os.path.isdir(mdir):
            continue
        row = {}
        for tg, jt in ORDER:
            tdir = os.path.join(mdir, task_dir(tg, jt))
            files = sorted(f for f in os.listdir(tdir) if f.endswith('.png')) if os.path.isdir(tdir) else []
            if not files:
                row[TASK_NAME[(tg, jt)]] = None
                continue
            i = TAGS.index(tg)
            fake_feats, hits = [], 0
            for fs in batches(files, args.batch):
                y = torch.stack([load_png(os.path.join(tdir, f)) for f in fs]).to(device)        # [0, 1]
                p = judge_probs(judge, y * 2 - 1, cidx)[:, i]
                hits += int(((p > 0.5).float() == jt).sum())
                fake_feats += list(fid_all.inception((y * 255).byte()).double().cpu())
            fid = fid_from([real_feat[k] for k in real_sets[(tg, jt)]], fake_feats)
            row[TASK_NAME[(tg, jt)]] = {'fid': fid, 'acc': 100.0 * hits / len(files), 'n': len(files),
                                        'n_real': len(real_sets[(tg, jt)])}
            print(f'{mode:9s} {TASK_NAME[(tg, jt)]:7s} n={len(files):5d}  FID {fid:6.2f}  Acc {row[TASK_NAME[(tg, jt)]]["acc"]:6.2f}',
                  flush=True)
        vals = [v for v in row.values() if v is not None]
        if vals:
            row['Average'] = {'fid': sum(v['fid'] for v in vals) / len(vals), 'acc': sum(v['acc'] for v in vals) / len(vals),
                              'complete': len(vals) == 6}
        results[mode] = row
        head = [TASK_NAME[o] for o in ORDER] + ['Average']
        table = 'Table II (latent-guided)' if mode == 'latent' else 'Table III (reference-guided)'
        md += [f'## {table}', '', '| | ' + ' | '.join(f'{h} FID↓ | {h} Acc↑' for h in head) + ' |',
               '|---|' + '---|---|' * len(head)]
        if mode in paper:
            md.append(f'| {pname} (paper) | ' + ' | '.join(f'{a:.2f} | {b:.2f}' for a, b in paper[mode]) + ' |')
        cells = []
        for h in head:
            v = row.get(h)
            cells.append('-- | --' if v is None else f'{v["fid"]:.2f} | {v["acc"]:.2f}')
        md.append(f'| {pname} (ours) | ' + ' | '.join(cells) + ' |')
        md += ['', f'n per task: ' + ', '.join(f'{h} {row[h]["n"]}' for h in head[:-1] if row.get(h)), '']
    ref_desc = {'target_test': 'test images with the target attribute', 'all_test': 'all test images',
                'target_train': 'train images with the target attribute', 'all_train': 'all train images'}[args.fid_ref]
    md += [f'FID real set: {ref_desc}; '
           f'judge {os.path.basename(args.judge)} on real test images: '
           + ', '.join(f'{t} {a:.1%}' for t, a in zip(TAGS, acc_real)) + '.']
    text = '\n'.join(md) + '\n'
    print('\n' + text)
    name = f'scores_{args.fid_ref}{args.suffix}'
    open(os.path.join(args.edits, name + '.md'), 'w').write(text)
    json.dump(results, open(os.path.join(args.edits, name + '.json'), 'w'), indent=1)
    print(f'saved {os.path.join(args.edits, name + ".md")}')


if __name__ == '__main__':
    main()
