"""Reproduce a training preview and isolate the bank, flow and appearance projection.

Run from the repo root. See docs/phase1_5.md. No training or checkpoint writes.
"""
import argparse
import csv
import json
from itertools import count
import re
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from common.bank_data import _aligned, read_split, manifest

TARGETS = (15, 20, 39, 31, 5)
COLUMNS = ('Recon', 'Run', 'Bank', 'Flow', 'Mix 50%', 'Bank - proj', 'Flow - proj')


def reserve_output(path):
    """Reserve a fresh directory, even if concurrent runs request the same path."""
    for n in count():
        candidate = path if n == 0 else path.with_name(f'{path.name}_rerun{n}')
        try:
            candidate.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            if not candidate.is_dir() or not path.name or path.name == '..':
                raise
            continue
        return candidate


def preview_ids(dataset, attrs, count):
    # Match train_sdflow._build_fixed_preview_batch, including argsort's tie handling.
    scores = torch.stack([dataset._lookup_precomputed(dataset.preds, f)[attrs].float()
                          for f in dataset.image_list])
    order = [int(torch.argsort(scores[:, i], descending=desc)[0])
             for i in range(len(attrs)) for desc in (False, True)]
    return list(dict.fromkeys(order + list(range(len(scores)))))[:count]


def fit_basis(w, scores):
    """OLS W+ slopes of makeup and lipstick conditional on the 5 edit scores.
    Orthogonalize separately per layer so masked layers stay zero.
    """
    x = scores[:, [*TARGETS, 18, 36]].double()
    x = x - x.mean(0)
    if not torch.isfinite(x).all() or torch.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError('Need seven finite, independent continuous training attributes.')
    weights = torch.linalg.pinv(x)[-2:].float()
    slopes = (weights @ w.flatten(1).float()).reshape(2, *w.shape[1:]).permute(1, 2, 0)
    if not torch.isfinite(slopes).all() or (torch.linalg.matrix_rank(slopes) < 2).any():
        raise ValueError('Degenerate makeup/lipstick slopes')
    return torch.linalg.qr(slopes, mode='reduced')[0]


def load_basis(args, train):
    w = _aligned(args.latent_file, ('values', 'latents', 'latent', 'w', 'w_plus', 'wplus'), train)[0]
    scores = _aligned(args.continuous_preds_file, ('values', 'preds', 'predictions'), train)[0]
    return fit_basis(w.reshape(len(train), 18, 512), scores)


def project(delta, q, strength):
    coeff = torch.einsum('bld,ldk->blk', delta, q)
    return delta - strength * torch.einsum('blk,ldk->bld', coeff, q)


def variants(bank, w, a, change, i, flow, q, strength, cap):
    """Preserve the learned gate, magnitude, layer controls and caps on all arms."""
    idx = torch.full((len(w),), i, dtype=torch.long, device=w.device)
    mode, mix = bank.bank_mode, bank.bank_mix

    def apply(delta):
        return cap(bank(delta, change, attr_idx=idx, latent=w, route_scores=a))

    try:
        live = apply(flow)
        bank.set_mode('anneal')
        bank.set_mix(0.)
        flow_only = apply(flow)
        bank.set_mix(.5)
        mixed = apply(flow)
        bank.set_mode('replace')
        # With zero flow the orthogonal residual is exactly zero.
        bank_only = apply(torch.zeros_like(flow))
    finally:
        bank.set_mode(mode)
        bank.set_mix(mix)
    return dict(zip(COLUMNS, (torch.zeros_like(w), live, bank_only, flow_only, mixed,
                              project(bank_only, q, strength), project(flow_only, q, strength))))


def sheet(images, ids, title, zoom=False):
    cell, left, top = 216, 84, 64
    canvas = Image.new('RGB', (left + cell * len(images), top + cell * len(ids)), '#101924')
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 16)
    except OSError:
        font = ImageFont.load_default()
    draw.text((10, 6), title, fill='#82dfda', font=font)
    for j, (label, batch) in enumerate(images.items()):
        x = left + j * cell
        draw.text((x + 8, 37), label, fill='white', font=font)
        for k, face in enumerate(batch):
            y = top + k * cell
            if j == 0:
                draw.text((6, y + 85), f'#{k+1}\n{ids[k]}', fill='white', font=font)
            im = Image.fromarray(((face.clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).numpy())
            if zoom:
                n = im.width
                im = im.crop((n//4, n//2, 3*n//4, n))
            canvas.paste(im.resize((cell-2, cell-2), getattr(Image, 'Resampling', Image).LANCZOS), (x, y))
    return canvas


def check_reference(ref, run_images, out):
    """Use the exact training grid layout before comparing first-column pixel errors."""
    from torchvision.utils import make_grid
    from torchvision.transforms.functional import to_pil_image
    grids = [make_grid(x, nrow=1, normalize=True, value_range=(-1, 1)) for x in run_images]
    rows = len(run_images[0])
    grid = to_pil_image(torch.cat(grids, 2)).resize((256*len(grids), 256*rows))
    grid.save(out / 'replay.png')
    if not ref.is_file():
        print('No reference grid. Compare replay.png with the original before interpreting.')
        return None
    from PIL import ImageChops, ImageStat
    original = Image.open(ref).convert('RGB')
    if original.width * rows != original.height * len(grids):
        raise ValueError(f'Unexpected preview layout in {ref}. Check face count and attribute order.')
    errors = ImageChops.difference(original.resize(grid.size), grid)
    return [[round(sum(ImageStat.Stat(errors.crop((256*j, 256*i, 256*j+256, 256*i+256))).mean)/3, 3)
             for j in range(len(grids))] for i in range(rows)]


def preview_args(argv):
    """If given a training PNG alone, infer its run and step."""
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument('--reference_grid', type=Path)
    probe.add_argument('--checkpoint_dir')
    probe.add_argument('--step', type=int)
    opts, _ = probe.parse_known_args(argv)
    ref = opts.reference_grid
    if ref is None:
        return argv
    if not ref.is_file():
        raise FileNotFoundError(ref)
    m = re.fullmatch(r'(\d+)_\d+_test\.png', ref.name)
    if ref.parent.name == 'save_images' and m:
        if opts.checkpoint_dir is None:
            argv = [*argv, '--checkpoint_dir', str(ref.parent.parent)]
        if opts.step is None:
            argv = [*argv, '--step', m.group(1)]
    elif opts.step is None:
        raise ValueError('Pass --checkpoint_dir and --step for a renamed preview.')
    return argv


def write_summary(rows, out):
    # A compact view for spotting an edit that got weaker along with the artifact.
    metrics = ('progress', 'id_cos', 'drift', 'lipstick_change', 'makeup_change', 'norm')
    with (out/'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['attribute', 'variant', 'n', *metrics])
        writer.writeheader()
        for name in dict.fromkeys(r['attribute'] for r in rows):
            for label in COLUMNS[1:]:
                group = [r for r in rows if r['attribute'] == name and r['variant'] == label]
                def avg(key):
                    vals = [r[key] for r in group]
                    if key in ('lipstick_change', 'makeup_change'):
                        vals = [abs(v) for v in vals]
                    return sum(vals)/len(vals)
                writer.writerow(dict(attribute=name, variant=label, n=len(group),
                                     **{key: avg(key) for key in metrics}))


@torch.no_grad()
def main():
    import torchvision.transforms as T
    from evaluation import evaluate_sdflow as E
    from models.dataset import SDFlowDataset

    p = E.build_parser()
    p.add_argument('--face_ids', type=int, nargs='+', help='Ordered split=1 indices from training log')
    p.add_argument('--preview_scale', type=float)
    p.add_argument('--reference_grid', type=Path)
    p.add_argument('--projection', type=float, default=1.)
    p.add_argument('--continuous_preds_file', default='data/ffhq_e4e_preds_continuous.pth')
    p.add_argument('--out_dir', type=Path, help='Existing directories are preserved. Reruns append _rerun1, _rerun2, ...')
    args = p.parse_args(preview_args(sys.argv[1:]))
    run = Path(args.checkpoint_dir)
    if run.name == 'save_models':
        run = run.parent
        args.checkpoint_dir = str(run)
    args = E.apply_run_config(args)
    cfg = json.loads((run/'config.json').read_text())
    explicit = {t.split('=')[0] for t in sys.argv[1:]}
    for key in ('index_file', 'image_root', 'latent_file', 'preds_file', 'attribute_weights', 'stygan2_weights'):
        if cfg.get(key) and '--'+key not in explicit:
            setattr(args, key, cfg[key])
    if args.step is None:
        args.step = E._latest_step(args.checkpoint_dir)
    if args.step is None or not Path(E._ckpt_path(args.checkpoint_dir, 'direction_bank', args.step)).is_file():
        p.error('Need a saved direction_bank checkpoint at the same step as the preview.')
    if not args.direction_bank_path or args.force_bank_directions:
        p.error('Use the bank from this run, without --force_bank_directions.')
    if args.preview_scale is None:
        args.preview_scale = cfg['preview_scale']
    if not 0 <= args.projection <= 1 or args.preview_scale <= 0 or args.batch < 1:
        p.error('Check --projection [0,1], positive --preview_scale and --batch')
    attrs = list(args.attribute_index)
    if set(attrs) != set(TARGETS) or len(attrs) != 5:
        p.error('Expected the five-attribute checkpoint')
    if not args.face_ids and cfg.get('preview_mode') != 'fixed_balanced':
        p.error('Need --face_ids for a non-fixed preview')
    train, heldout = read_split(args.index_file)
    requested = args.out_dir or run / ('phase1_5_s%d_' % args.step + datetime.now().strftime('%Y%m%d_%H%M%S'))
    out = reserve_output(requested)
    if out != requested:
        print('Keeping existing results in', requested)
    args.out_dir = out
    print('Output:', out, flush=True)
    q = load_basis(args, train).cuda()
    size = args.img_size
    tf = T.Compose([T.ToTensor(), T.Resize((size, size)), T.Normalize(.5, .5)])
    ds = SDFlowDataset(args.index_file, args.image_root, args.latent_file, args.preds_file,
                       train=False, transform=tf)
    if list(ds.image_list) != heldout:
        p.error('Preview order differs from split=1 in the index')
    ids = args.face_ids or preview_ids(ds, attrs, min(cfg['batch'], 8))
    if len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= len(ds):
        p.error('Face indices must be distinct and within split=1')
    print('Selected preview indices:', ids)
    prior, cond, G, id_model, _, _, bank = E.load_models(args)
    judge = E.CelebAAttrClassifierJudge(args.celeba_attr_judge_weights, 'cuda')
    cap_norm = E.train_caps(args)['final']
    ref = args.reference_grid or run / 'save_images' / f'{args.step}_0_test.png'
    print('Run:', run, 'step:', args.step, 'mode:', bank.bank_mode, 'mix:', bank.bank_mix,
          'preview_scale:', args.preview_scale)
    meta = dict(step=args.step, ids=ids, paths=[heldout[i] for i in ids], mode=bank.bank_mode,
                mix=bank.bank_mix if bank.bank_mode == 'anneal' else None, split=manifest(train, heldout),
                reference=str(ref), attrs=attrs, args=vars(args))
    rows, replay = [], []

    def render(w):
        img = G([w], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        return F.interpolate(img, (size, size))

    def score(img):
        x = F.interpolate(img, (256, 256), mode='area')
        return judge.scores(x), id_model.extract_features(x)

    samples = [ds[i] for i in ids]
    img, w = [torch.stack([s[j] for s in samples]).cuda() for j in (0, 1)]
    c, h, a = cond.make_condition(img, w, id_model)
    z = prior(w, c)
    recon = torch.cat([render(b) for b in w.split(args.batch)])
    replay.append(recon.cpu())
    source, source_id = score(recon)
    for i, attr in enumerate(attrs):
        name = E.ATTR_NAMES[attr]
        target = a.clone()
        target[:, i] = a[:, i]*(1-args.preview_scale) + (1-a[:, i])*args.preview_scale
        flow = prior(z, torch.cat([h, target], 1), reverse=True) - w
        edits = variants(bank, w, a, target-a, i, flow, q, args.projection,
                         lambda d: E.cap_delta_norm(d, cap_norm))
        images = {}
        for label, delta in edits.items():
            face = recon if label == 'Recon' else torch.cat([render(b) for b in (w+delta).split(args.batch)])
            images[label] = face.cpu()
            probs, embeddings = score(face)
            sim = F.cosine_similarity(embeddings, source_id)
            others = [j for j in attrs if j != attr]
            drift = (probs[:, others] - source[:, others]).abs().mean(1)
            for k, idx in enumerate(ids):
                change = float(target[k,i] - a[k,i])
                sign = int(change > 0) - int(change < 0)
                rows.append(dict(row=k+1, face=idx, attribute=name, variant=label,
                                 cond=float(a[k,i]), requested_delta=change,
                                 source=float(source[k,attr]), edited=float(probs[k,attr]),
                                 progress=sign*float(probs[k,attr]-source[k,attr]),
                                 id_cos=float(sim[k]), drift=float(drift[k]),
                                 lipstick_change=float(probs[k,36]-source[k,36]),
                                 makeup_change=float(probs[k,18]-source[k,18]),
                                 norm=float(delta[k].norm())))
        replay.append(images['Run'])
        title = f'{name}   /   step {args.step}   /   scale {args.preview_scale:g}   /   projection {args.projection:g}'
        sheet(images, ids, title).save(out / f'{name}.png')
        if attr == 20:
            sheet(images, ids, title + '   /   lower face', zoom=True).save(out/'Male_detail.png')
    errors = check_reference(ref, replay, out)
    meta['grid_mae_255'] = errors
    meta['recon_mae_255'] = [r[0] for r in errors] if errors else None
    with (out/'cases.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_summary(rows, out)
    (out/'run.json').write_text(json.dumps(meta, indent=2, default=str))
    print('Reference row errors (0-255):', meta['recon_mae_255'])
    if meta['recon_mae_255'] and max(meta['recon_mae_255']) > 5:
        print('WARNING: Possible face mismatch. Check replay.png and --face_ids before comparing.')
    if errors and max(max(r) for r in errors) > 5:
        print('WARNING: Replay differs from the reference. Verify step, scale and checkpoint.')
    if bank.bank_mode == 'anneal' and bank.bank_mix == 0:
        print('Run uses zero bank mix. Run and Flow should coincide.')
    print('Done:', out)


if __name__ == '__main__':
    main()
