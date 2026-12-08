"""
Train the ID-Style baseline (models/idstyle.py) under the SAME conditions as
SDFlow / LAG-DOF in this repo, so the two can be compared fairly.

What is shared with training/train_sdflow.py (the "controlled" part):
  * data:            SDFlowDataset train split of --index_file, the same e4e
                     W+ latents (--latent_file) and the same binary attribute
                     labels (--preds_file) that SDFlow.transform uses.
  * generator:       the same StyleGAN2-FFHQ-1024 checkpoint (--stygan2_weights).
  * attribute judge: the same frozen r34 teacher (--attribute_weights). The
                     released ID-Style trains against its own StarGAN-v2
                     discriminator; swapping in this repo's teacher means
                     neither method gets a stronger/weaker attribute signal.
  * identity net:    the same common.id_loss.IDLoss used by SDFlow's id loss.
  * attributes:      --attribute_index (same CelebA indices as SDFlow).

What follows ID-Style's own published recipe (the method under test), taken
from the authors' code (core/solver.py, train.sh) and paper (Sec. 3.4, 4):
  * losses:   L = 2*L_cls + 0.3*L_nb + 1*L_sparsity + 1*L_direction + 5*L_id
              - L_cls: BCE of the toggled attribute on each of the M edits
              - L_nb:  mean_m ||w_m - w||_F
              - L_sparsity: mean_m ||P_m||_1
              - L_direction: 1 - mean |cos(l_ft * P_m/|P_m|_1, P_m)|
              - L_id: cosine-embedding loss vs. the source image, applied to
                ONE attribute per step, cycling (iter % M), as released.
  * optimiser: AdaBelief(lr 1e-3, betas (0.98, 0.98), eps 1e-16, wd 1e-5,
               decoupled), linear warm-up 1000 steps then cosine to 1e-8.
  * schedule: batch 2, 100k iterations, seed 1234.

Usage:
  python training/train_idstyle.py --attribute_index 15 20 39 --run_name idstyle_3attr
  python training/train_idstyle.py --attribute_index 15 20 31 33 39 --run_name idstyle_5attr

Checkpoints: ./output/IDStyle/<run_name>/save_models/idstyle-<step:07d>
(+ config.json next to save_models/, read by the evaluation scripts).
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
import torchvision.transforms as T
from torch.utils import data
from torchvision.utils import save_image

from common.id_loss import IDLoss
from common.ops import load_network
from models.attribute_estimator import AttributeClassifier
from models.dataset import SDFlowDataset
from models.idstyle import IDStyle
from models.stylegan2.model import Generator


def build_optimizer(args, model):
    if args.optim == 'AdaBelief':
        try:
            from adabelief_pytorch import AdaBelief
        except ImportError as exc:
            raise ImportError(
                'ID-Style is trained with AdaBelief: pip install adabelief-pytorch '
                '(or pass --optim Adam and report the deviation).') from exc
        return AdaBelief(model.parameters(), lr=args.lr, eps=1e-16, betas=(0.98, 0.98),
                         weight_decay=args.weight_decay, weight_decouple=True,
                         rectify=False, amsgrad=False, fixed_decay=False,
                         print_change_log=False)
    if args.optim == 'Adam':
        return torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.98, 0.98),
                                weight_decay=args.weight_decay)
    raise ValueError(args.optim)


def lr_at(step, args):
    """CosineAnnealingWarmupRestarts(first_cycle_steps=total_iters, max_lr=lr,
    min_lr=1e-8, warmup_steps) with a single cycle, as in the released code."""
    if step < args.warmup_steps:
        return args.min_lr + (args.lr - args.min_lr) * step / args.warmup_steps
    t = (step - args.warmup_steps) / max(1, args.total_iters - args.warmup_steps)
    return args.min_lr + (args.lr - args.min_lr) * (1 + math.cos(math.pi * min(t, 1.0))) / 2


def infinite(loader):
    while True:
        for batch in loader:
            yield batch


def render(G, latents):
    return G([latents], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)


def compute_losses(args, step, model, G, attr_teacher, id_criterion, img, lat, lab_src):
    """lab_src: [B, M] binary source labels. Returns (total, dict of floats)."""
    B, M = lab_src.shape
    lab_trg = (1.0 - lab_src) * 2.0 - 1.0                     # flip every attribute
    edited, res = model(lat, lab_trg)                          # [B, M, 18, 512]

    faces = render(G, edited.reshape(B * M, *lat.shape[1:]))
    faces = F.interpolate(faces, (256, 256)).view(B, M, 3, 256, 256)

    logs = {}
    total = 0.0

    # Classification: the toggled attribute of each edit, frozen repo teacher.
    cls = []
    for m, a in enumerate(args.attribute_index):
        logits = attr_teacher(faces[:, m])[0][:, a]
        cls.append(F.binary_cross_entropy_with_logits(logits, 1.0 - lab_src[:, m]))
        logs[f'cls_{a}'] = cls[-1].item()
    loss_cls = torch.stack(cls).mean() * args.lambda_cls
    total = total + loss_cls
    logs['cls'] = loss_cls.item()

    # Sparsity of the raw global directions.
    loss_sp = model.directions.abs().sum(dim=1).mean() * args.lambda_sparsity
    total = total + loss_sp
    logs['sparsity'] = loss_sp.item()

    # Direction: fine-tuned direction must stay (anti)parallel to P_m.
    p = model.directions[None, :, None, :].expand_as(res)
    loss_dir = (1.0 - F.cosine_similarity(res, p, dim=3).abs().mean()) * args.lambda_dir
    total = total + loss_dir
    logs['direction'] = loss_dir.item()

    # Identity (cosine embedding vs. the source image).
    src = F.interpolate(img, (256, 256))
    src_feat = id_criterion.extract_features(src).detach()
    id_attrs = range(M) if args.id_all_attrs else [step % M]
    loss_id = 0.0
    for m in id_attrs:
        edit_feat = id_criterion.extract_features(faces[:, m])
        loss_id = loss_id + (1.0 - F.cosine_similarity(src_feat, edit_feat, dim=1)).mean()
    loss_id = loss_id / len(id_attrs) * args.lambda_id
    total = total + loss_id
    logs['id'] = loss_id.item()

    # Neighbourhood: stay close to the source latent.
    loss_nb = (edited - lat.unsqueeze(1)).flatten(2).norm(dim=2).mean() * args.lambda_nb
    total = total + loss_nb
    logs['nb'] = loss_nb.item()

    logs['total'] = float(total.item())
    return total, logs


@torch.no_grad()
def save_preview(path, model, G, lat, lab_src):
    model.eval()
    B, M = lab_src.shape
    edited, _ = model(lat, (1.0 - lab_src) * 2.0 - 1.0)
    rows = [render(G, lat)] + [render(G, edited[:, m]) for m in range(M)]
    grid = torch.stack(rows, dim=1).flatten(0, 1)              # B rows of (src, edits)
    grid = F.interpolate(grid, (256, 256), mode='bilinear', align_corners=False)
    save_image(grid * 0.5 + 0.5, path, nrow=M + 1, padding=2)
    model.train()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Shared with train_sdflow.py -- keep identical for a fair comparison.
    p.add_argument('--latent_file', default='./data/ffhq_e4e_latents.pth')
    p.add_argument('--preds_file', default='./data/ffhq_e4e_preds.pth')
    p.add_argument('--index_file', default='./data/ffhq.txt')
    p.add_argument('--image_root', default='data/FFHQ')
    p.add_argument('--stygan2_weights', default='./data/stylegan2-ffhq-config-f.pt')
    p.add_argument('--attribute_weights', default='./data/r34_a40_age_256_classifier.pth')
    p.add_argument('--attribute_index', nargs='*', type=int, default=[15, 20, 39])
    p.add_argument('--run_name', default='default')
    p.add_argument('--num_workers', type=int, default=4)

    # ID-Style recipe (authors' train.sh / paper Sec. 4).
    p.add_argument('--layer_embedding', default='hybrid', choices=['official', 'learnable', 'hybrid'],
                   help='official: released frozen layer masks; learnable: paper Eq.5 sigmoid(E); '
                        'hybrid: released mask when available, learnable otherwise.')
    p.add_argument('--batch', type=int, default=2)
    p.add_argument('--total_iters', type=int, default=100000)
    p.add_argument('--optim', default='AdaBelief', choices=['AdaBelief', 'Adam'])
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--min_lr', type=float, default=1e-8)
    p.add_argument('--weight_decay', type=float, default=1e-5)
    p.add_argument('--warmup_steps', type=int, default=1000)
    p.add_argument('--lambda_cls', type=float, default=2.0)
    p.add_argument('--lambda_nb', type=float, default=0.3)
    p.add_argument('--lambda_sparsity', type=float, default=1.0)
    p.add_argument('--lambda_dir', type=float, default=1.0)
    p.add_argument('--lambda_id', type=float, default=5.0)
    p.add_argument('--id_all_attrs', action='store_true',
                   help='Apply L_id to all M edits each step (released code: one per step, cycling).')
    p.add_argument('--seed', type=int, default=1234)

    p.add_argument('--print_every', type=int, default=100)
    p.add_argument('--sample_every', type=int, default=5000)
    p.add_argument('--save_every', type=int, default=5000)
    p.add_argument('--resume_step', type=int, default=None)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = 'cuda'

    run_root = os.path.join('./output', 'IDStyle', args.run_name)
    models_dir = os.path.join(run_root, 'save_models')
    sample_dir = os.path.join(run_root, 'samples')
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(sample_dir, exist_ok=True)
    cfg = dict(vars(args), method='idstyle')
    with open(os.path.join(run_root, 'config.json'), 'w') as f:
        json.dump(cfg, f, indent=2)

    transform = T.Compose([T.ToTensor(), T.Resize((256, 256)), T.Normalize(mean=0.5, std=0.5)])
    common = dict(index_file=args.index_file, image_root=args.image_root,
                  latents_file=args.latent_file, preds_file=args.preds_file, transform=transform)
    train_set = SDFlowDataset(train=True, **common)
    test_set = SDFlowDataset(train=False, **common)
    loader = data.DataLoader(train_set, batch_size=args.batch, shuffle=True, drop_last=True,
                             num_workers=args.num_workers, pin_memory=True)
    print(f'train {len(train_set)} / test {len(test_set)} samples; '
          f'{args.total_iters * args.batch} latents will be seen '
          f'(~{args.total_iters * args.batch / len(train_set):.1f} epochs)')

    model = IDStyle(args.attribute_index, layer_embedding=args.layer_embedding).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'ID-Style trainable parameters: {n_params:,}  layer weights per attribute:')
    for a, row, learn in zip(args.attribute_index, model.layer_weights().detach().cpu(),
                             model.learnable_rows.cpu().tolist()):
        kind = 'learnable (paper Eq.5)' if learn else 'released mask'
        print(f'  attr {a:>2}: {kind:<22} {[round(v, 2) for v in row.tolist()]}')

    ckpt = torch.load(args.stygan2_weights, map_location='cpu')
    G = Generator(size=1024, style_dim=512, n_mlp=8)
    G.load_state_dict(ckpt['g_ema'])
    G.to(device).eval().requires_grad_(False)

    attr_teacher = AttributeClassifier(backbone='r34')
    attr_teacher.load_state_dict(load_network(args.attribute_weights))
    attr_teacher.to(device).eval().requires_grad_(False)

    id_criterion = IDLoss(crop=True).to(device).eval().requires_grad_(False)

    optim = build_optimizer(args, model)
    start = 0
    if args.resume_step:
        state = torch.load(os.path.join(models_dir, f'idstyle-{args.resume_step:07d}'), map_location='cpu')
        model.load_state_dict(state)
        opt_path = os.path.join(models_dir, f'optimizer-{args.resume_step:07d}')
        if os.path.exists(opt_path):
            optim.load_state_dict(torch.load(opt_path, map_location='cpu'))
        start = args.resume_step

    attr_idx = torch.tensor(args.attribute_index, dtype=torch.long)
    preview = next(iter(data.DataLoader(test_set, batch_size=4, shuffle=False)))
    preview_lat = preview[1].to(device)
    preview_lab = (preview[2][:, attr_idx] > 0.5).float().to(device)

    log_path = os.path.join(run_root, 'log.txt')
    running = defaultdict(float)
    t0 = time.time()
    batches = infinite(loader)
    model.train()
    for step in range(start, args.total_iters):
        img, lat, preds = next(batches)
        img, lat = img.to(device, non_blocking=True), lat.to(device, non_blocking=True)
        lab_src = (preds[:, attr_idx] > 0.5).float().to(device)

        for g in optim.param_groups:
            g['lr'] = lr_at(step, args)
        loss, logs = compute_losses(args, step, model, G, attr_teacher, id_criterion, img, lat, lab_src)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()

        for k, v in logs.items():
            running[k] += v / args.print_every
        if (step + 1) % args.print_every == 0:
            msg = (f'[{step + 1}/{args.total_iters}] {time.time() - t0:.0f}s '
                   f'lr={optim.param_groups[0]["lr"]:.2e} '
                   + ' '.join(f'{k}={v:.4f}' for k, v in running.items()))
            print(msg)
            with open(log_path, 'a') as f:
                f.write(msg + '\n')
            running.clear()
        if (step + 1) % args.sample_every == 0:
            save_preview(os.path.join(sample_dir, f'{step + 1:07d}.png'),
                         model, G, preview_lat, preview_lab)
        if (step + 1) % args.save_every == 0 or step + 1 == args.total_iters:
            torch.save(model.state_dict(), os.path.join(models_dir, f'idstyle-{step + 1:07d}'))
            torch.save(optim.state_dict(), os.path.join(models_dir, f'optimizer-{step + 1:07d}'))
            print(f'saved step {step + 1}')


if __name__ == '__main__':
    main()
