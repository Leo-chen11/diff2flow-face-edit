"""Train AttDiff-GAN (re-implementation, models/attdiff_gan.py; docs/attdiff_gan_reproduction.md).

Paper settings (Sec. IV-B): DiffAE's UNet and semantic encoder frozen; M, E, T and D trained jointly; Adam,
lr 1e-4 for E, T, D and 1e-6 for M; 256 x 256; batch 16; 60 epochs; all loss weights 1 (eq. 6).
Training never runs the diffusion model: every loss lives on the 512 x 4 x 4 encoder feature (eq. 3, 4) or on the
512-d semantic code (eq. 5), so one step costs about one frozen-encoder forward plus the small new networks.

One step (HiSD-style sampling, which this family of methods uses): a tag i and a source attribute j are drawn,
the batch holds images with attribute j under tag i, and a target j' is drawn.
    f        = InputBlocks(x)                       (frozen, no gradient)
    s_ij     = E_i(x)          s_ij' = M_ij'(z, x)
    f_rec    = T_i(f, s_ij)    f_ij' = T_i(f, s_ij')    f''  = T_i(f_ij', s_ij)
    L_rec    = |f_rec - f|_1 + |f'' - f|_1                                         (eq. 3)
    L_adv    D: 2 log D_ij(f) + log(1 - D_ij'(f_ij')) + log(1 - D_ij(f''))        (eq. 4)
             G: non-saturating, -log D_ij'(f_ij') - log D_ij(f'')
    L_cls    BCE(C(c_ij'), l), c_ij' = Output(Middle(f_ij')), l = the source labels with tag i set to j'  (eq. 5)

    python -m training.train_attdiff_gan --check ...     # loads everything, checks DiffAE + classifier, exits
    python -m training.train_attdiff_gan --data_root data/attdiff_celebahq --diffae_dir ~/diffae \
        --diffae_ckpt ~/diffae/checkpoints/ffhq256_autoenc/last.ckpt \
        --cls_ckpt ~/diffae/checkpoints/ffhq256_autoenc_cls/last.ckpt \
        --latent_pkl ~/diffae/checkpoints/ffhq256_autoenc/latent.pkl --out output/attdiff_gan/paper
Resumes from <out>/last.pt when it exists.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler

from models.attdiff_gan import (TAGS, TAG_TO_CELEBA, AttDiffGAN, DiffAEAttrClassifier, FeatureDiscriminator,
                                kaiming_init, load_diffae)


def read_split(root, split):
    from scripts.train_attr_classifier import read_attr_file, resolve_images
    files, labels = read_attr_file(os.path.join(root, split, 'attributes.txt'))
    paths, keep = resolve_images(os.path.join(root, split, 'images'), files)
    if len(keep) != len(files):
        raise SystemExit(f'{root}/{split}: {len(files) - len(keep)} listed images are missing')
    lab = labels[:, [TAG_TO_CELEBA[t] for t in TAGS]]
    return paths, lab


class FaceDataset(Dataset):
    """items are (index, tag, source attribute, target attribute) tuples from TagBatchSampler"""

    def __init__(self, paths, labels, img_size=256, flip=True):
        self.paths, self.labels = paths, labels
        tf = [T.Resize((img_size, img_size))]
        if flip:
            tf.append(T.RandomHorizontalFlip())
        self.tf = T.Compose(tf + [T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, item):
        idx, i, j, jt = item
        x = self.tf(Image.open(self.paths[idx]).convert('RGB'))
        return x, self.labels[idx], i, j, jt


class TagBatchSampler(Sampler):
    """Each batch: tag i and source attribute j uniform, then `batch` images with attribute j under tag i
    (reshuffled pools, without replacement inside a pass), and one target attribute j' for the batch
    ('random': uniform as in HiSD, may equal j; 'flip': always 1 - j)."""

    def __init__(self, labels, batch, n_batches, target='random', seed=0):
        self.batch, self.n, self.target = batch, n_batches, target
        self.pools = {(i, j): (labels[:, i] == j).nonzero().flatten().tolist()
                      for i in range(labels.size(1)) for j in (0, 1)}
        for k, v in self.pools.items():
            if len(v) < batch:
                raise SystemExit(f'tag {TAGS[k[0]]} attribute {k[1]}: only {len(v)} images')
        self.rng = random.Random(seed)
        self.queues = {k: [] for k in self.pools}

    def _take(self, key):
        q = self.queues[key]
        if len(q) < self.batch:
            p = list(self.pools[key]); self.rng.shuffle(p); q.extend(p)
        out, self.queues[key] = q[:self.batch], q[self.batch:]
        return out

    def __len__(self):
        return self.n

    def __iter__(self):
        for _ in range(self.n):
            i, j = self.rng.randrange(len(TAGS)), self.rng.randrange(2)
            jt = 1 - j if self.target == 'flip' else self.rng.randrange(2)
            yield [(k, i, j, jt) for k in self._take((i, j))]


def d_loss_fn(kind, logit, real):
    if kind == 'hinge':
        return F.relu(1 - logit).mean() if real else F.relu(1 + logit).mean()
    return F.binary_cross_entropy_with_logits(logit, torch.full_like(logit, float(real)))


def g_loss_fn(kind, logit):
    if kind == 'hinge':
        return -logit.mean()
    return F.binary_cross_entropy_with_logits(logit, torch.ones_like(logit))   # non-saturating -log D


class EMA:
    def __init__(self, modules, beta):
        self.beta = beta
        self.shadow = {k: {n: t.detach().clone() for n, t in m.state_dict().items()} for k, m in modules.items()}

    @torch.no_grad()
    def update(self, modules):
        for k, m in modules.items():
            sh = self.shadow[k]
            for n, t in m.state_dict().items():
                if t.dtype.is_floating_point:
                    sh[n].lerp_(t, 1 - self.beta)
                else:
                    sh[n].copy_(t)


def save_atomic(obj, path):
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def build(args, device, with_cls=True):
    unet, _ = load_diffae(args.diffae_dir, args.diffae_ckpt, args.diffae_weights, img_size=args.img_size)
    enc = unet.encoder
    del unet                                   # training needs only the semantic encoder
    net = AttDiffGAN(enc, img_size=args.img_size, style_dim=args.style_dim, d=args.d_model, heads=args.heads, m_layers=args.m_layers,
                     e_layers=args.e_layers, ff=args.d_ff, t_ch=args.t_ch, t_blocks=args.t_blocks,
                     cnn_ch=args.cnn_ch, e_input=args.e_input).to(device)
    D = FeatureDiscriminator(net.F._feat_ch(), args.d_ch).to(device)
    D.apply(kaiming_init)
    C = DiffAEAttrClassifier(args.cls_ckpt, args.latent_pkl).to(device) if with_cls else None
    return net, D, C


@torch.no_grad()
def check(args, device):
    """The things that can silently be wrong on a new machine: the DiffAE weights, the encoder split, the
    classifier's attribute indices and normalisation, the split sizes."""
    tr_paths, tr_lab = read_split(args.data_root, 'train')
    te_paths, te_lab = read_split(args.data_root, 'test')
    print(f'split: train {len(tr_paths)} (paper 27,176), test {len(te_paths)} (paper 2,824)')
    net, D, C = build(args, device)
    ds = FaceDataset(te_paths, te_lab, img_size=args.img_size, flip=False)
    n = min(len(ds), args.check_n)
    correct, tot, maxdiff = torch.zeros(len(TAGS)), 0, 0.0
    for s in range(0, n, 16):
        b = [ds[(k, 0, 0, 0)] for k in range(s, min(n, s + 16))]
        x = torch.stack([t[0] for t in b]).to(device)
        lab = torch.stack([t[1] for t in b])
        f = net.F.features(x)
        c = net.F.head(f)
        if s == 0:
            print(f'encoder feature f: {tuple(f.shape[1:])} (expected (512, 4, 4)); code c: {tuple(c.shape[1:])}')
        # the split must reproduce DiffAE's own encoder.forward
        maxdiff = max(maxdiff, (net.F.enc_forward(x) - c).abs().max().item())
        pred = (C(c) > 0).float().cpu()
        correct += (pred == lab).float().sum(0); tot += len(b)
    print(f'InputBlocks -> Middle -> Output vs DiffAE encoder.forward: max |diff| {maxdiff:.2e} (should be ~0)')
    acc = correct / tot
    print('DiffAE classifier on the semantic codes of real test images (should be well above chance): '
          + ', '.join(f'{t} {a:.1%}' for t, a in zip(TAGS, acc)))
    s = net.style_latent(x, 0, 1); e = net.style_ref(x, 0)
    print(f'style codes {tuple(s.shape)} {tuple(e.shape)}; D logit {tuple(D(f, 0, 1).shape)}')
    nparam = {k: sum(p.numel() for p in m.parameters()) / 1e6 for k, m in net.new_modules().items()}
    nparam['D'] = sum(p.numel() for p in D.parameters()) / 1e6
    print('trainable parameters (M): ' + ', '.join(f'{k} {v:.1f}' for k, v in nparam.items()))
    if acc.min() < 0.7:
        print('!! the classifier is near chance on some attribute: wrong cls checkpoint / latent.pkl / indices?')
    print('check done' + ('' if acc.min() >= 0.7 else ' (with a warning)'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_root', default='./data/attdiff_celebahq')
    ap.add_argument('--diffae_dir', default='~/diffae')
    ap.add_argument('--diffae_ckpt', default=None, help='default <diffae_dir>/checkpoints/ffhq256_autoenc/last.ckpt')
    ap.add_argument('--diffae_weights', default='ema', choices=['ema', 'model'])
    ap.add_argument('--cls_ckpt', default=None, help='default <diffae_dir>/checkpoints/ffhq256_autoenc_cls/last.ckpt')
    ap.add_argument('--latent_pkl', default=None, help='default <diffae_dir>/checkpoints/ffhq256_autoenc/latent.pkl')
    ap.add_argument('--out', default='./output/attdiff_gan/paper')
    # paper
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--img_size', type=int, default=256, help='256 = DiffAE ffhq256 (the paper)')
    ap.add_argument('--epochs', type=float, default=60)
    ap.add_argument('--lr', type=float, default=1e-4, help='E, T, D')
    ap.add_argument('--lr_m', type=float, default=1e-6, help='PriorMapper M')
    ap.add_argument('--w_rec', type=float, default=1.0)
    ap.add_argument('--w_adv', type=float, default=1.0)
    ap.add_argument('--w_cls', type=float, default=1.0)
    # v2 (docs/attdiff_gan_reproduction.md, section 10): the paper's losses as written let E collapse to a code that
    # makes T return its input, which turns the cycle term into a penalty on the edit; HiSD's style reconstruction
    # (the translator's source, [34]) is what prevents that, with E reading the encoder feature (the released code's
    # encoder2 route) so it can read EDITED features without diffusion sampling
    ap.add_argument('--e_input', default='feat', choices=['feat', 'image'], help='v2 feat; the paper text: image')
    ap.add_argument('--w_sty', type=float, default=1.0, help='HiSD style reconstruction |E_i(f_ij\') - s_ij\'|_1 (v2)')
    ap.add_argument('--paper_literal', action='store_true', help='v1: --e_input image --w_sty 0 (the paper as written)')
    # not in the paper (ASSUMPTIONS, docs/attdiff_gan_reproduction.md)
    ap.add_argument('--betas', type=float, nargs=2, default=[0.0, 0.99], help='Adam betas (HiSD / StarGAN v2)')
    ap.add_argument('--gan_loss', default='bce', choices=['bce', 'hinge'], help='bce = the log form of eq. 4')
    ap.add_argument('--target', default='random', choices=['random', 'flip'])
    ap.add_argument('--ema', type=float, default=0.999, help='EMA of M, E, T kept for testing (0 = off)')
    ap.add_argument('--no_flip', action='store_true', help='no horizontal-flip augmentation')
    ap.add_argument('--style_dim', type=int, default=256)
    ap.add_argument('--d_model', type=int, default=512)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--m_layers', type=int, default=4)
    ap.add_argument('--e_layers', type=int, default=4)
    ap.add_argument('--d_ff', type=int, default=2048)
    ap.add_argument('--t_ch', type=int, default=512)
    ap.add_argument('--t_blocks', type=int, default=6)
    ap.add_argument('--cnn_ch', type=int, default=64)
    ap.add_argument('--d_ch', type=int, default=512)
    # run
    ap.add_argument('--max_iters', type=int, default=None, help='override epochs')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--log_every', type=int, default=100)
    ap.add_argument('--save_every', type=int, default=2000, help='last.pt (resume)')
    ap.add_argument('--keep_every_epochs', type=float, default=10, help='weights_<step>.pt (EMA + raw, no optimiser)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--check_n', type=int, default=256)
    args = ap.parse_args()
    for k, rel in (('diffae_ckpt', 'ffhq256_autoenc/last.ckpt'), ('cls_ckpt', 'ffhq256_autoenc_cls/last.ckpt'),
                   ('latent_pkl', 'ffhq256_autoenc/latent.pkl')):
        if getattr(args, k) is None:
            setattr(args, k, os.path.join(os.path.expanduser(args.diffae_dir), 'checkpoints', rel))
        setattr(args, k, os.path.expanduser(getattr(args, k)))
    if args.paper_literal:
        args.e_input, args.w_sty = 'image', 0.0
    if args.w_sty > 0 and args.e_input != 'feat':
        raise SystemExit('--w_sty needs --e_input feat (E must read edited features)')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed); random.seed(args.seed)
    if args.check:
        return check(args, device)

    paths, labels = read_split(args.data_root, 'train')
    per_epoch = math.ceil(len(paths) / args.batch)
    total = args.max_iters or int(round(args.epochs * per_epoch))
    keep_every = max(1, int(round(args.keep_every_epochs * per_epoch)))
    os.makedirs(args.out, exist_ok=True)
    print(f'{len(paths)} training images, {per_epoch} steps per epoch, {total} steps')

    net, D, C = build(args, device)
    mods = net.new_modules()
    e_params = list(mods['E'].parameters()) + (list(mods['P'].parameters()) if 'P' in mods else [])
    opt_g = torch.optim.Adam([{'params': e_params, 'lr': args.lr},
                              {'params': mods['T'].parameters(), 'lr': args.lr},
                              {'params': mods['M'].parameters(), 'lr': args.lr_m}], betas=tuple(args.betas))
    opt_d = torch.optim.Adam(D.parameters(), lr=args.lr, betas=tuple(args.betas))
    ema = EMA(mods, args.ema) if args.ema > 0 else None
    step = 0
    last = os.path.join(args.out, 'last.pt')
    if os.path.exists(last):
        ck = torch.load(last, map_location='cpu', weights_only=False)
        if ck['cfg'].get('e_input', 'image') != net.cfg['e_input']:
            raise SystemExit(f'{last} was trained with e_input {ck["cfg"].get("e_input", "image")}, this run is '
                             f'{net.cfg["e_input"]}: use another --out')
        net.load_trainable(ck['net']); D.load_state_dict(ck['D'])
        opt_g.load_state_dict(ck['opt_g']); opt_d.load_state_dict(ck['opt_d'])
        if ema is not None and ck.get('ema') is not None:
            ema.shadow = {k: {n: t.to(device) for n, t in v.items()} for k, v in ck['ema'].items()}
        step = ck['step']
        random.seed(args.seed + step); torch.manual_seed(args.seed + step)
        print(f'resumed from {last} at step {step}')
    json.dump({**vars(args), 'model_cfg': net.cfg, 'total_steps': total}, open(os.path.join(args.out, 'config.json'), 'w'),
              indent=1)

    ds = FaceDataset(paths, labels, img_size=args.img_size, flip=not args.no_flip)
    sampler = TagBatchSampler(labels, args.batch, total - step, args.target, seed=args.seed + step)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=args.workers, pin_memory=True,
                        persistent_workers=args.workers > 0)

    def ckpt(full):
        obj = {'step': step, 'cfg': net.cfg, 'net': net.trainable_state_dict(),
               'ema': ema.shadow if ema is not None else None, 'args': vars(args)}
        if full:
            obj.update(D=D.state_dict(), opt_g=opt_g.state_dict(), opt_d=opt_d.state_dict())
        return obj

    net.train(); D.train()
    meter, t0 = {}, time.time()
    for x, lab, i, j, jt in loader:
        x, lab = x.to(device, non_blocking=True), lab.to(device, non_blocking=True)
        i, j, jt = int(i[0]), int(j[0]), int(jt[0])
        with torch.no_grad():
            f = net.F.features(x)
        Tr = net.F.translators[i]

        # generator side: M, E, the prior CNN, T
        D.requires_grad_(False)
        prior = net.prior(x)
        s_self = net.style_feat(f, i) if net.e_input == 'feat' else net.E(x, i, prior)
        s_trg = net.M(net.M.sample_z(x.size(0), device), prior, i, jt)
        f_rec = Tr(f, s_self)
        f_trg = Tr(f, s_trg)
        f_cyc = Tr(f_trg, s_self)
        l_rec = (f_rec - f).abs().mean() + (f_cyc - f).abs().mean()
        logits = C(net.F.head(f_trg))
        target = lab.clone(); target[:, i] = jt
        l_cls = F.binary_cross_entropy_with_logits(logits, target)
        l_adv = g_loss_fn(args.gan_loss, D(f_trg, i, jt)) + g_loss_fn(args.gan_loss, D(f_cyc, i, j))
        l_sty = (net.style_feat(f_trg, i) - s_trg).abs().mean() if args.w_sty > 0 else torch.zeros([], device=device)
        l_g = args.w_rec * l_rec + args.w_adv * l_adv + args.w_cls * l_cls + args.w_sty * l_sty
        if not torch.isfinite(l_g):
            raise SystemExit(f'non-finite generator loss at step {step + 1} (rec {float(l_rec):.4g} adv '
                             f'{float(l_adv):.4g} cls {float(l_cls):.4g}); {last} holds the last good state')
        opt_g.zero_grad(set_to_none=True)
        l_g.backward()
        opt_g.step()
        if ema is not None:
            ema.update(mods)

        # discriminator: real f under (i, j); fakes f_ij' under (i, j') and f'' under (i, j)
        D.requires_grad_(True)
        d_real = D(f, i, j)
        l_d = (2 * d_loss_fn(args.gan_loss, d_real, True)
               + d_loss_fn(args.gan_loss, D(f_trg.detach(), i, jt), False)
               + d_loss_fn(args.gan_loss, D(f_cyc.detach(), i, j), False))
        opt_d.zero_grad(set_to_none=True)
        l_d.backward()
        opt_d.step()
        step += 1

        with torch.no_grad():
            move = (f_trg - f).abs().mean()
            stats = [('rec', l_rec), ('adv_g', l_adv), ('cls', l_cls), ('sty', l_sty), ('d', l_d),
                     ('acc_trg', ((logits[:, i] > 0).float() == jt).float().mean()),
                     ('d_real', torch.sigmoid(d_real).mean()),
                     ('move', move / f.abs().mean())]                    # edit size relative to |f|
            if net.e_input == 'feat':
                # E read back from the edited feature and applied again: about 1 = E carries the edit, about 0 = E
                # collapsed to "change nothing" (what v1 did: reference-guided edits were exactly empty)
                stats.append(('ref_ratio', (Tr(f, net.style_feat(f_trg, i)) - f).abs().mean() / move.clamp(min=1e-8)))
            for k, v in stats:
                meter[k] = meter.get(k, 0.0) + float(v)
        if step % args.log_every == 0 or step == total:
            n = args.log_every if step % args.log_every == 0 else step % args.log_every
            rate = n / (time.time() - t0)
            eta = (total - step) / max(rate, 1e-9) / 3600
            print(f'step {step}/{total} (epoch {step / per_epoch:.2f}) ' + ' '.join(f'{k} {v / n:.4f}' for k, v in meter.items())
                  + f'  {rate:.2f} it/s, {eta:.1f} h left', flush=True)
            meter, t0 = {}, time.time()
        if step % args.save_every == 0 or step == total:
            save_atomic(ckpt(True), last)
        if step % keep_every == 0 or step == total:
            save_atomic(ckpt(False), os.path.join(args.out, f'weights_{step:07d}.pt'))
        if step >= total:
            break
    print(f'done: {args.out}/weights_{step:07d}.pt')


if __name__ == '__main__':
    main()
