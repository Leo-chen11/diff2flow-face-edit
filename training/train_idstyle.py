"""Train the ID-Style baseline (models/idstyle.py; Mohammadbagheri et al., CVIU 2024,
arXiv:2309.14267) on this repo's data, as the official core/solver.py + train.sh do, so that it
is compared on the same generator, inversion, train split, attribute teacher and test faces as
every other method.

One model edits all --attrs (the official one edits 4). Per step: every latent of the batch is
edited once per attribute, each edit flipping that attribute (c_m = +1 add / -1 remove, from the
r34 label), and

    2.0 * BCE(r34(G(edit_m)), flipped label of m), mean over m        cls
  + 0.3 * mean_m ||edit_m - w||_F                                      nb (neighbourhood)
  + 1.0 * mean_m ||P_m||_1                                             sparsity of the global directions
  + 1.0 * (1 - mean |cos(l_ft * P_m / |P_m|_1, P_m)|)                  direction
  + 5.0 * (1 - cos(ID(G(w)), ID(G(edit_m))))  for ONE m per step, m = step mod M (as released)

AdaBelief (lr 1e-3, betas 0.98 / 0.98, eps 1e-16, weight decay 1e-5 decoupled), 1000 warm-up
steps then cosine to 1e-8, batch 2, 100000 iterations, seed 1234 -- the official train.sh.

Deviations from the official code, all listed in config.json:
  * attributes: any CelebA ids (--attrs); the release hard-codes Gender, Glasses, Age, Smile.
  * layer embedding (--layer_embedding, default hybrid): the release multiplies each attribute's
    edit by a FROZEN hand-set W+ layer mask (Male 0-7, Eyeglasses 2-3, Young 4-7, Smiling 4-5);
    the paper (Eq. 5) describes a learnable sigmoid(E_m). hybrid = the released mask where there
    is one, the paper's learnable row otherwise (Bangs). official = masks only; learnable = Eq. 5.
  * attribute classifier: the official one is its own StarGAN-v2 discriminator; this uses the r34
    teacher every retrained baseline here (and our model) trains against.
  * identity loss: the official one is the IR-SE50 ArcFace -- the evaluation's id_arc judge
    (models/arcface.py). This uses the facenet (VGGFace2) identity loss the editor of this repo
    and the other baselines train with (common/id_loss.py), so no method trains on an
    evaluation judge.
  * the identity reference is G(w), the reconstruction (the official dataset images are G(w) of
    StyleFlow's sampled latents, so this is the same quantity on e4e latents); the generator is
    this repo's StyleGAN2 (the same FFHQ weights), constant noise, resized to 256 with antialiased
    bicubic as training/train_adatrans.py.
  * data: the e4e W+ latents of the TRAIN split and their r34 labels, instead of StyleFlow's 10k
    sampled latents.

    python training/train_idstyle.py --out ./output/baselines/idstyle --attrs 15 20 39 31 5

Writes <out>/model.pth + config.json (+ samples/, log.txt); scripts/editing_curves.py
--method idstyle --idstyle_dir <out> evaluates it, --scales being the multiplier alpha on its
Delta w (1 = its trained edit).
"""
import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'models', 'stylegan2'))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
import torch.nn.functional as F


def load_train_split(args):
    """(N, 18, 512) absolute W+ latents and (N, 40) attribute probabilities of the TRAIN split."""
    from models.dataset import SDFlowDataset
    ds = SDFlowDataset(index_file=args.index_file, image_root=args.image_root,
                       latents_file=args.latent_file, preds_file=args.preds_file, train=True)
    files = list(ds.image_list)
    W = torch.stack([torch.as_tensor(ds._lookup_precomputed(ds.latents, f)).float().reshape(18, 512) for f in files])
    P = torch.stack([torch.as_tensor(ds._lookup_precomputed(ds.preds, f)).float().reshape(-1)[:40] for f in files])
    if P.min() < 0 or P.max() > 1:          # logits, not probabilities
        P = torch.sigmoid(P)
    print(f'train split: {len(files)} faces')
    return W, P


def build_optimizer(args, model):
    if args.optim == 'AdaBelief':
        try:
            from adabelief_pytorch import AdaBelief
        except ImportError as exc:
            raise SystemExit('ID-Style trains with AdaBelief: pip install adabelief-pytorch '
                             '(or --optim Adam, and report the deviation)') from exc
        return AdaBelief(model.parameters(), lr=args.lr, eps=1e-16, betas=(0.98, 0.98),
                         weight_decay=args.weight_decay, weight_decouple=True, rectify=False,
                         amsgrad=False, fixed_decay=False, print_change_log=False)
    return torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.98, 0.98), weight_decay=args.weight_decay)


def lr_at(step, args):
    """The official CosineAnnealingWarmupRestarts with one cycle: linear warm-up from min_lr to lr,
    then cosine back to min_lr at --iters."""
    if step < args.warmup_steps:
        return args.min_lr + (args.lr - args.min_lr) * step / args.warmup_steps
    t = min(1.0, (step - args.warmup_steps) / max(1, args.iters - args.warmup_steps))
    return args.min_lr + (args.lr - args.min_lr) * (1 + math.cos(math.pi * t)) / 2


def compute_losses(args, step, model, render, clf, id_loss_fn, latents, labels):
    """labels: (B, M) 0/1 r34 labels of the trained attributes. Returns (loss, {name: float})."""
    B, M = labels.shape
    edited, res = model(latents, (1.0 - labels) * 2.0 - 1.0)         # every attribute flipped
    faces = render(edited.reshape(B * M, 18, 512)).view(B, M, 3, 256, 256)
    logs = {}

    cls, hits = [], []
    for m, a in enumerate(args.attrs):
        logit = clf(faces[:, m])[0][:, a]
        cls.append(F.binary_cross_entropy_with_logits(logit, 1.0 - labels[:, m]))
        logs[f'cls_{a}'] = cls[-1].item()
        hits.append(((logit.detach() > 0) != (labels[:, m] > 0.5)).float().mean())
    cls_loss = torch.stack(cls).mean()
    nb_loss = (edited - latents.unsqueeze(1)).flatten(2).norm(dim=2).mean()
    sparsity_loss = model.directions.abs().sum(1).mean()
    p = model.directions[None, :, None, :].expand_as(res)
    direction_loss = 1.0 - F.cosine_similarity(res, p, dim=3).abs().mean()
    with torch.no_grad():
        e_src = id_loss_fn.extract_features(render(latents))
    id_ms = range(M) if args.id_all_attrs else [step % M]
    id_loss = torch.stack([(1.0 - F.cosine_similarity(e_src, id_loss_fn.extract_features(faces[:, m]), dim=1)).mean()
                           for m in id_ms]).mean()

    loss = (args.cls_loss_weight * cls_loss + args.nb_loss_weight * nb_loss
            + args.sparsity_loss_weight * sparsity_loss + args.direction_loss_weight * direction_loss
            + args.id_loss_weight * id_loss)
    logs.update(cls=cls_loss.item(), nb=nb_loss.item(), sparsity=sparsity_loss.item(),
                direction=direction_loss.item(), id=id_loss.item(), total=loss.item())
    logs['teacher_acc'] = torch.stack(hits).mean().item()     # edits the r34 teacher reads as flipped
    return loss, logs


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, default=str)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', default='./output/baselines/idstyle')
    p.add_argument('--attrs', nargs='*', type=int, default=[15, 20, 39, 31, 5],
                   help='CelebA ids edited by the one model (give the same set as the other methods)')
    p.add_argument('--layer_embedding', default='hybrid', choices=['official', 'learnable', 'hybrid'],
                   help='official: released frozen layer masks; learnable: paper Eq. 5; hybrid: released '
                        'mask where there is one, learnable otherwise')
    p.add_argument('--index_file', default='./data/ffhq.txt')
    p.add_argument('--image_root', default='data/FFHQ')
    p.add_argument('--latent_file', default='./data/ffhq_e4e_latents.pth')
    p.add_argument('--preds_file', default='./data/ffhq_e4e_preds.pth')
    p.add_argument('--stygan2_weights', default='./data/stylegan2-ffhq-config-f.pt')
    p.add_argument('--attribute_weights', default='./data/r34_a40_age_256_classifier.pth')
    p.add_argument('--iters', type=int, default=100000)
    p.add_argument('--batch', type=int, default=2)
    p.add_argument('--optim', default='AdaBelief', choices=['AdaBelief', 'Adam'])
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--min_lr', type=float, default=1e-8)
    p.add_argument('--weight_decay', type=float, default=1e-5)
    p.add_argument('--warmup_steps', type=int, default=1000)
    p.add_argument('--cls_loss_weight', type=float, default=2.0)
    p.add_argument('--nb_loss_weight', type=float, default=0.3)
    p.add_argument('--sparsity_loss_weight', type=float, default=1.0)
    p.add_argument('--direction_loss_weight', type=float, default=1.0)
    p.add_argument('--id_loss_weight', type=float, default=5.0)
    p.add_argument('--id_all_attrs', action='store_true',
                   help='identity loss on every attribute\'s edit each step (official: one, cycling)')
    p.add_argument('--log_freq', type=int, default=100)
    p.add_argument('--save_freq', type=int, default=5000)
    p.add_argument('--resume', action='store_true', help='continue from <out>/model.pth + optimizer.pth')
    p.add_argument('--seed', type=int, default=1234)
    args = p.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    from common.id_loss import IDLoss
    from common.ops import load_network
    from models.attribute_estimator import AttributeClassifier
    from models.idstyle import IDStyle
    from models.stylegan2.model import Generator
    from torchvision.utils import save_image

    W, P = load_train_split(args)
    labels_all = (P[:, args.attrs] > 0.5).float()

    ckpt = torch.load(args.stygan2_weights, map_location='cpu')
    G = Generator(size=1024, style_dim=512, n_mlp=8)
    G.load_state_dict(ckpt['g_ema'])
    G.cuda().eval()
    for q in G.parameters():
        q.requires_grad_(False)

    def render(w):
        img = G([w], input_is_latent=True, randomize_noise=False)[0]
        return F.interpolate(img, size=256, mode='bicubic', align_corners=True, antialias=True)

    clf = AttributeClassifier(backbone='r34')
    clf.load_state_dict(load_network(args.attribute_weights))
    clf.cuda().eval()
    for q in clf.parameters():
        q.requires_grad_(False)
    id_loss_fn = IDLoss(crop=True).cuda().eval()
    for q in id_loss_fn.parameters():
        q.requires_grad_(False)

    model = IDStyle(args.attrs, layer_embedding=args.layer_embedding).cuda()
    opt = build_optimizer(args, model)
    n_params = sum(q.numel() for n, q in model.named_parameters()
                   if n != 'layer_logits' or model.learnable_rows.any())
    print(f'ID-Style: {n_params:,} parameters; layer weights per attribute:')
    for a, row, learn in zip(args.attrs, model.layer_weights().detach().cpu(), model.learnable_rows.tolist()):
        print(f'  {a:>2}: {"learnable (Eq. 5)" if learn else "released mask":<18} '
              f'layers {[i for i, v in enumerate(row.tolist()) if v > 0] if not learn else "all, sigmoid(E)"}')

    path, opt_path = os.path.join(args.out, 'model.pth'), os.path.join(args.out, 'optimizer.pth')
    start = 0
    cfg = dict(vars(args), n_params=n_params, deviations={
        'attributes': 'any CelebA ids; official: Gender, Glasses, Age, Smile',
        'layer_embedding': f'{args.layer_embedding} (official: frozen masks; paper Eq. 5: learnable)',
        'attribute_classifier': 'r34 teacher of this repo; official: its StarGAN-v2 discriminator',
        'id_loss': 'facenet VGGFace2 (common/id_loss.py); official: IR-SE50 ArcFace (= the eval id_arc judge)',
        'id_reference': 'G(w) reconstruction, 256 antialiased bicubic',
        'data': 'e4e W+ latents of the train split + r34 labels; official: StyleFlow 10k sampled latents',
    })
    if args.resume and os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location='cpu'))
        if os.path.exists(opt_path):
            opt.load_state_dict(torch.load(opt_path, map_location='cpu'))
        with open(os.path.join(args.out, 'config.json')) as f:
            start = int(json.load(f).get('iters_done', 0))
        print(f'resumed at iteration {start}')
    cfg['iters_done'] = start
    save_json(os.path.join(args.out, 'config.json'), cfg)

    g = torch.Generator().manual_seed(args.seed)
    order, cursor = torch.randperm(len(W), generator=g), 0
    preview = torch.arange(4)
    running = defaultdict(float)
    t0 = time.time()
    model.train()
    for it in range(start, args.iters):
        if cursor + args.batch > len(W):          # whole batches of a reshuffled pass, as drop_last
            order, cursor = torch.randperm(len(W), generator=g), 0
        idx = order[cursor:cursor + args.batch]
        cursor += args.batch
        for grp in opt.param_groups:
            grp['lr'] = lr_at(it, args)
        loss, logs = compute_losses(args, it, model, render, clf, id_loss_fn, W[idx].cuda(), labels_all[idx].cuda())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        for k, v in logs.items():
            running[k] += v / args.log_freq
        done = it + 1
        if done % args.log_freq == 0:
            msg = (f'[idstyle] {done}/{args.iters}  lr {opt.param_groups[0]["lr"]:.2e}  '
                   + '  '.join(f'{k} {v:.4f}' for k, v in running.items()) + f'  [{time.time() - t0:.0f}s]')
            print(msg)
            with open(os.path.join(args.out, 'log.txt'), 'a') as f:
                f.write(msg + '\n')
            running.clear()
        if done % args.save_freq == 0 or done == args.iters:
            torch.save(model.state_dict(), path)
            torch.save(opt.state_dict(), opt_path)
            cfg['iters_done'] = done
            save_json(os.path.join(args.out, 'config.json'), cfg)
            model.eval()
            with torch.no_grad():                  # rows: train faces; columns: source, then each attribute flipped
                lat, lab = W[preview].cuda(), labels_all[preview].cuda()
                edited, _ = model(lat, (1.0 - lab) * 2.0 - 1.0)
                grid = torch.stack([render(lat)] + [render(edited[:, m]) for m in range(len(args.attrs))], 1)
                os.makedirs(os.path.join(args.out, 'samples'), exist_ok=True)
                save_image(grid.flatten(0, 1).clamp(-1, 1) * 0.5 + 0.5,
                           os.path.join(args.out, 'samples', f'{done:07d}.png'), nrow=len(args.attrs) + 1)
            model.train()
            print(f'saved {path} ({done} iterations)')


if __name__ == '__main__':
    main()
