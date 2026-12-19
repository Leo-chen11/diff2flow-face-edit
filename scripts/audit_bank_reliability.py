"""Score the bank's own proposal on TRAINING images, before any flow residual.
Run from the repo root: python -m scripts.audit_bank_reliability --checkpoint_dir RUN --step 70000
"""
import csv
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from common.bank_reliability import measure_bank


@torch.no_grad()
def main():
    import torchvision.transforms as T
    from torch.utils.data import DataLoader, Subset
    from common.ops import load_network
    from evaluation.evaluate_sdflow import build_parser, apply_run_config, load_models, edited_attr_value, _latest_step
    from models.attribute_estimator import make_attr_classifier
    from models.dataset import SDFlowDataset

    p = build_parser()
    p.add_argument('--audit_scale', type=float, default=1.)
    p.add_argument('--audit_csv')
    p.set_defaults(edit_target='train', fast_edit=True)
    args = apply_run_config(p.parse_args())
    run = Path(args.checkpoint_dir)
    cfg = json.loads((run / 'config.json').read_text())
    if args.step is None:
        args.step = _latest_step(args.checkpoint_dir)
    if args.audit_scale <= 0 or args.num_samples < 1 or args.sample_offset < 0:
        p.error('Need positive audit scale, sample count and non-negative offset')
    if cfg.get('attribute_backbone', 'r34') != 'r34':
        p.error('The shared evaluation loader expects the r34 training teacher')
    explicit = {t.split('=')[0] for t in sys.argv[1:]}
    for key in ('attribute_weights', 'index_file', 'latent_file', 'preds_file', 'image_root'):
        if cfg.get(key) and '--' + key not in explicit:
            setattr(args, key, cfg[key])
    flow, conditioner, G, id_model, main_teacher, _, bank = load_models(args)
    if bank is None:
        p.error('This checkpoint has no direction bank')
    teachers = [main_teacher]
    if cfg.get('extra_teacher_weights'):
        extra = make_attr_classifier(cfg['extra_teacher_backbone'])
        extra.load_state_dict(load_network(cfg['extra_teacher_weights']))
        teachers.append(extra.cuda().eval())
    resize = cfg.get('train_resize', 'nearest')
    margin = cfg.get('bank_prior_margin', .5)
    attrs = args.attribute_index
    tf = T.Compose([T.ToTensor(), T.Resize((args.img_size, args.img_size)), T.Normalize(.5, .5)])
    ds = SDFlowDataset(index_file=args.index_file, image_root=args.image_root,
                       latents_file=args.latent_file, preds_file=args.preds_file, train=True, transform=tf)
    start = args.sample_offset
    ids = range(start, min(len(ds), start + args.num_samples))
    if not ids:
        p.error('No training rows in range')
    loader = DataLoader(Subset(ds, ids), batch_size=args.batch, shuffle=False)
    rows = []
    for img, w, _ in loader:
        img, w = img.cuda(), w.cuda()
        _, h, a = conditioner.make_condition(img, w, id_model)
        z = flow(w, torch.cat([h, a], 1))
        source = G([w], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        source = F.interpolate(source, (args.img_size, args.img_size), mode=resize)
        for k, attr in enumerate(attrs):
            target = a.clone()
            target[:, k] = edited_attr_value(a[:, k], args.audit_scale, attr)
            delta = flow(z, torch.cat([h, target], 1), reverse=True) - w
            idx = torch.full((len(w),), k, device=w.device, dtype=torch.long)
            bank(delta, target - a, attr_idx=idx, latent=w, route_scores=a)
            d = bank._last_dir_delta
            change = target[:, k] - a[:, k]
            scores = measure_bank(G, id_model, teachers, w, source, d, attrs, idx, change, resize)
            cos = F.cosine_similarity(d.flatten(1), delta.flatten(1))
            valid = d.flatten(1).norm(dim=1) > 1e-8
            scores.update(cos=cos, valid=valid, active=valid & (cos < margin), change=change)
            values = {key: value.tolist() for key, value in scores.items()}
            for b in range(len(w)):
                rows.append(dict(train_index=start+b, attribute=attr, **{k: v[b] for k, v in values.items()}))
        start += len(w)
    out = Path(args.audit_csv) if args.audit_csv else run / f'bank_reliability_s{args.step}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for attr in attrs:
        selected = [r for r in rows if r['attribute'] == attr and r['valid']]
        print('attr', attr, 'valid', len(selected), '/', len(ids),
              {key: sum(r[key] for r in selected) / len(selected) if selected else None
               for key in ('target', 'identity', 'preserve', 'reliability', 'active')})
    print('Wrote', out)


if __name__ == '__main__':
    main()
