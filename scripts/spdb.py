"""Probe a frozen no-bank B0 with train-only directions. See docs/spdb.md."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch
import torch.nn.functional as F

from common.bank_data import manifest, read_split
from common.spdb import Reading, candidates, compare, load_local, metrics, oracle, splice
from common.spdb_geometry import Bank
from common.version import code_version
from scripts.phase1_5 import reserve_output, sheet

NAMES = {15: 'Eyeglasses', 20: 'Male', 39: 'Young', 31: 'Smiling', 5: 'Bangs'}
GROUP_NAMES = ('coarse', 'middle', 'fine')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint_dir', type=Path,
                   default=Path('output/SDFlow/b0_no_bank_final256fix'))
    p.add_argument('--step', type=int, default=100000)
    p.add_argument('--bank', type=Path, default=Path('data/direction_bank_trainonly.pth'))
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--scale', type=float, default=1.)
    p.add_argument('--angle', type=float, default=10., help='Maximum angle in degrees')
    p.add_argument('--per_direction', type=int, default=20, help='Per attribute per sign')
    p.add_argument('--logit_tol', type=float, default=.5)
    p.add_argument('--tolerances', type=Path, help='Optional JSON, attribute ID to list of teacher tolerances')
    p.add_argument('--id_margin', type=float, default=.005)
    p.add_argument('--drift_tol', type=float, default=0.)
    p.add_argument('--out_dir', type=Path)
    p.add_argument('--selector', type=Path, help='Apply an offline selector on dev instead of auditing')
    p.add_argument('--dev_faces', type=int, default=200)
    args = p.parse_args(argv)
    if args.checkpoint_dir.name == 'save_models':
        args.checkpoint_dir = args.checkpoint_dir.parent
    if min(args.batch, args.step, args.per_direction, args.dev_faces) < 1:
        p.error('Step, batch size and counts must be positive')
    if not 0 < args.angle <= 90 or not 0 < args.scale <= 1.5:
        p.error('Use 0 < angle <= 90 and 0 < scale <= 1.5')
    if not all(math.isfinite(v) and v >= 0 for v in (args.logit_tol, args.id_margin, args.drift_tol)):
        p.error('Margins and tolerances must be finite and nonnegative')
    if args.selector and args.dev_faces > 200:
        p.error('This command is limited to the first 200 development faces')
    return args


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def b0_config(run):
    if not (run/'config.json').is_file():
        raise FileNotFoundError(f'Missing {run}/config.json. Check B0 training and --checkpoint_dir.')
    cfg = json.loads((run / 'config.json').read_text())
    if (cfg.get('model_name') != 'SDFlow' or cfg.get('velocity_field') != 'dof'
            or cfg.get('direction_bank_path', 'unknown') is not None
            or cfg.get('bank_prior_weight') != 0 or cfg.get('resume_direction_bank')
            or cfg.get('bank_reliability') or any((run/'save_models').glob('direction_bank-*'))):
        raise ValueError('Use the no-bank B0 run from scripts.train_b0, not the old bank run')
    if cfg.get('attribute_backbone', 'r34') != 'r34':
        raise ValueError('Expected the B0 R34 training teacher')
    return cfg


def inputs(args):
    run = args.checkpoint_dir
    cfg = b0_config(run)
    if cfg.get('resume_dir'):
        parent = Path(cfg['resume_dir'])
        if parent.name == 'save_models':
            parent = parent.parent
        if not (parent/'config.json').exists():
            parent = run.parent / parent.name
        stage1 = b0_config(parent)
        if stage1.get('resume_dir') or stage1['attribute_index'] != cfg['attribute_index']:
            raise ValueError('Expected a fresh B0 stage 1 with identical attribute order')
    files = {m: run/'save_models'/f'{m}-{args.step:07d}' for m in ('prior', 'conditioner')}
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(f'{path} missing. Wait for B0 step {args.step} to finish saving.')
    attrs = cfg['attribute_index']
    split = read_split(cfg['index_file'])
    expected = manifest(*split)
    meta_path = args.bank.with_name(args.bank.stem + '_meta.json')
    meta = json.loads(meta_path.read_text())
    digest = sha256(args.bank)
    if (meta.get('bank_sha256') != digest or meta.get('fit_split') != expected
            or meta.get('attribute_index') != attrs):
        raise ValueError('Bank hash, train split or attribute order differs from the run/sidecar')
    bank = Bank(load_local(args.bank), attrs, expected)
    signature = dict(version=1, attrs=attrs, step=args.step, scale=args.scale,
                     angle=args.angle, bank_sha256=digest, config_sha256=sha256(run/'config.json'),
                     weights={m: sha256(path) for m, path in files.items()})
    return cfg, split, bank, signature


def balanced_requests(ds, attrs, count, seed):
    """Preselect distinct training rows using stored labels, never edit outcomes."""
    scores = torch.stack([ds._lookup_precomputed(ds.preds, f).reshape(-1)[attrs].float()
                          for f in ds.image_list])
    if not torch.isfinite(scores).all():
        raise ValueError('Invalid training labels')
    order = torch.randperm(len(scores), generator=torch.Generator().manual_seed(seed))
    pools = {}
    for k in range(len(attrs)):
        values = scores[order, k]
        for sign in (1, -1):
            pools[k, sign] = order[values < .5 if sign == 1 else values > .5].tolist()
    # Prefer rare pools so a common attribute does not consume most of their rows.
    used, result = set(), {}
    for key in sorted(pools, key=lambda x: len(pools[x])):
        ids = []
        for i in pools[key]:
            if i not in used:
                used.add(i)
                ids.append(i)
                if len(ids) == count:
                    break
        if len(ids) != count:
            raise ValueError(f'Not enough distinct training faces for {key}. Lower --per_direction.')
        result[key] = ids
    return result


class Editor:
    """Load B0 exactly as in editing_curves. Keep the external bank out of E.load_models."""
    def __init__(self, args, cfg, paths, bank):
        from evaluation import evaluate_sdflow as E
        from models.dataset import SDFlowDataset
        import torchvision.transforms as T

        self.device = 'cuda'
        self.batch, self.scale, self.angle = args.batch, args.scale, args.angle
        self.bank, self.attrs = bank, cfg['attribute_index']
        ev = E.build_parser().parse_args(['--checkpoint_dir', str(args.checkpoint_dir),
                                          '--step', str(args.step)])
        ev = E.apply_run_config(ev)
        for key in ('index_file', 'image_root', 'latent_file', 'preds_file',
                    'stygan2_weights', 'attribute_weights'):
            if cfg.get(key):
                setattr(ev, key, cfg[key])
        if ev.direction_bank_path or ev.attribute_index != self.attrs:
            raise ValueError('Unexpected eval bank or attribute configuration')
        self.E, self.cap = E, E.train_caps(ev)['final']
        self.size, self.resize = ev.img_size, cfg.get('train_resize', 'nearest')
        self.prior, self.cond, self.G, self.id_model, main, _, loaded = E.load_models(ev)
        if loaded is not None:
            raise ValueError('B0 must not contain a bank')
        self.teachers = []
        if not args.selector:
            self.teachers.append(main)
            if cfg.get('extra_teacher_weights'):
                from models.attribute_estimator import make_attr_classifier
                from common.ops import load_network
                extra = make_attr_classifier(cfg['extra_teacher_backbone'])
                extra.load_state_dict(load_network(cfg['extra_teacher_weights']))
                self.teachers.append(extra.to(self.device).eval().requires_grad_(False))
        transform = T.Compose([T.ToTensor(), T.Resize((self.size, self.size)), T.Normalize(.5, .5)])
        self.ds = SDFlowDataset(ev.index_file, ev.image_root, ev.latent_file, ev.preds_file,
                                train=not args.selector, transform=transform)
        if list(self.ds.image_list) != paths:
            raise ValueError('Dataset differs from the verified split')

    def condition(self, img, w):
        _, h, a = self.cond.make_condition(img, w, self.id_model)
        return h, a

    def flow(self, w, h, a, k, sign):
        # Use the same source, explicit request and ODE path as edit_single_attribute.
        pad = w.new_zeros(len(w), 18, 1)
        z, _ = self.prior(w, torch.cat([h, a], 1), pad)
        target = a.clone()
        target[:, k] = self.E.edited_attr_value(a[:, k], self.scale, self.attrs[k], direction=sign)
        raw, _ = self.prior(z, torch.cat([h, target], 1), pad, reverse=True)
        return self.E.cap_delta_norm(raw - w, self.cap)

    def render(self, w):
        x = self.G([w], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        if self.teachers:
            return F.interpolate(x, (self.size, self.size), mode=self.resize)
        return F.interpolate(x, (256, 256), mode='area')

    def read(self, img):
        logits = torch.stack([t(img)[0][:, self.attrs] for t in self.teachers], 1)
        return Reading(logits, self.id_model.extract_features(img))

    def correct(self, flow, a, k, sign, selector):
        plus, _, _, features, valid = candidates(self.bank, flow, a, k, sign, self.scale, self.angle)
        choice, confidence = selector.choose(features, valid)
        return splice(flow, plus, choice), choice, confidence


def tolerances(args, attrs, n_teachers):
    custom = json.loads(args.tolerances.read_text()) if args.tolerances else {}
    if not isinstance(custom, dict) or set(custom) - set(map(str, attrs)):
        raise ValueError('Tolerance JSON must map known attribute IDs to lists')
    table = {}
    for attr in attrs:
        row = custom.get(str(attr), [args.logit_tol] * n_teachers)
        if (not isinstance(row, list) or len(row) != n_teachers
                or not all(isinstance(x, (float, int)) and math.isfinite(x) and x >= 0 for x in row)):
            raise ValueError(f'Need {n_teachers} nonnegative logit tolerances for {attr}')
        table[str(attr)] = row
    return table


def write_rows(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, cases):
    def mean(field):
        return sum(r[field] for r in rows) / len(rows)

    return dict(attribute=rows[0]['attribute'] if len({r['attribute'] for r in rows}) == 1 else 'ALL',
                requests=len(rows), unique_faces=len({r['face'] for r in rows}),
                source_agree=sum(r['source_ok'] for r in rows),
                b0_success=sum(r['source_ok'] and r['target_ok'] for r in rows),
                matched_groups=sum(c['reason'] in ('accept', 'id_vs_b0', 'id_vs_mirror', 'drift')
                                   for c in cases),
                accepted_groups=sum(c['accept'] for c in cases),
                oracle_requests=sum(r['choice'] != 'keep' for r in rows),
                oracle_coverage=mean('intervene'), b0_id=mean('b0_id'),
                oracle_id_gain=mean('oracle_gain'), oracle_drift_change=mean('drift_change'))


def observe(ctx, w, h, a, k, sign, tol, args, ids, rows, cases, previews):
    """One ODE solve pair for a batch. Score the B0 anchor once for all groups."""
    flow = ctx.flow(w, h, a, k, sign)
    plus, minus, slots, features, active = candidates(ctx.bank, flow, a, k, sign, ctx.scale, ctx.angle)
    src_img, base_img = ctx.render(w), ctx.render(w + flow)
    src = ctx.read(src_img)

    def score(img):
        return metrics(src, ctx.read(img), k, sign)

    base = score(base_img)
    name = NAMES[ctx.attrs[k]]
    direction = 'add' if sign[0] > 0 else 'remove'
    images = {'Recon': src_img, 'B0': base_img}
    labels, gains, drift = [], [], []
    for g, group in enumerate(GROUP_NAMES):
        which = torch.full_like(slots, g)
        pi = ctx.render(w + splice(flow, plus, which))
        mi = ctx.render(w + splice(flow, minus, which))
        images[group+' +'], images[group+' -'] = pi, mi
        p, m = score(pi), score(mi)
        result = compare(base, p, m, active[:, g], tol, args.id_margin, args.drift_tol)
        labels.append(result['accept'])
        gains.append(result['gain'])
        drift.append(p['drift'] - base['drift'])
        fields = dict(slot=slots, valid=active[:, g], **result)
        for variant, reading in [('b0', base), ('plus', p), ('minus', m)]:
            for key in ('identity', 'drift', 'target_ok', 'source_ok'):
                fields[f'{variant}_{key}'] = reading[key]
            for j, progress in enumerate(reading['progress'].unbind(1)):
                fields[f'{variant}_q{j}'] = progress
        columns = {key: val.tolist() if torch.is_tensor(val) else val for key, val in fields.items()}
        for i, face in enumerate(ids):
            cases.append(dict(face=face, attribute=name, direction=direction, group=group,
                              **{key: val[i] for key, val in columns.items()}))
    labels, gains = torch.stack(labels, 1), torch.stack(gains, 1)
    best, uplift = oracle(labels, gains)
    delta = torch.stack(drift, 1).gather(1, best.clamp_min(0)[:, None]).squeeze(1)
    for i, face in enumerate(ids):
        g = int(best[i])
        rows.append(dict(face=face, attribute=name, direction=direction, slot=int(slots[i]),
                         source_ok=bool(base['source_ok'][i]), target_ok=bool(base['target_ok'][i]),
                         b0_id=float(base['identity'][i]), b0_drift=float(base['drift'][i]),
                         choice=GROUP_NAMES[g] if g >= 0 else 'keep', intervene=int(g >= 0),
                         oracle_gain=float(uplift[i]), drift_change=float(delta[i]) if g >= 0 else 0.))
        # Fixed first two per sign, never pick previews using gains.
        if len(previews) < 2:
            previews.append((face, {key: val[i].cpu() for key, val in images.items()}))
    return dict(features=features.cpu(), valid=active.cpu(), labels=labels.cpu(),
                gain=gains.cpu(), faces=torch.tensor(ids, dtype=torch.long))


def audit(ctx, out, args, table):
    requests = balanced_requests(ctx.ds, ctx.attrs, args.per_direction, args.seed)
    rows, cases, samples = [], [], []
    for k, attr in enumerate(ctx.attrs):
        name = NAMES[attr]
        tol = torch.tensor(table[str(attr)], device=ctx.device)
        for s in (1, -1):
            previews = []
            indices = requests[k, s]
            for start in range(0, len(indices), ctx.batch):
                ids = indices[start:start+ctx.batch]
                photo, w, _ = zip(*(ctx.ds[i] for i in ids))
                w = torch.stack(w).to(ctx.device)
                h, a = ctx.condition(torch.stack(photo).to(ctx.device), w)
                sign = a.new_full((len(ids),), s)
                samples.append(observe(ctx, w, h, a, k, sign, tol, args, ids, rows, cases, previews))
            label = 'add' if s > 0 else 'remove'
            pics = {key: [im[key] for _, im in previews] for key in previews[0][1]}
            title = f'{name} / {label} / step {args.step} / scale {ctx.scale:g} / angle <= {ctx.angle:g} deg'
            sheet(pics, [i for i, _ in previews], title).save(out/f'{name}_{label}.png')
            print(f'{name} {label}: {len(rows)}/{len(ctx.attrs)*2*args.per_direction}', flush=True)
    write_rows(out/'cases.csv', cases)
    write_rows(out/'requests.csv', rows)
    summary = [summarize([r for r in rows if r['attribute'] == name],
                         [c for c in cases if c['attribute'] == name]) for name in NAMES.values()]
    summary.append(summarize(rows, cases))
    write_rows(out/'summary.csv', summary)
    reasons = Counter(c['reason'] for c in cases)
    (out/'reasons.json').write_text(json.dumps(reasons, indent=2) + '\n')
    torch.save({key: torch.cat([batch[key] for batch in samples]) for key in samples[0]},
               out/'samples.pt')
    print('Pilot only, optimistic selection using training teachers:', summary[-1])
    print('First rejection reason per group:', dict(reasons))


@torch.no_grad()
def main(argv=None):
    args = parse_args(argv)
    cfg, split, bank, signature = inputs(args)
    if not torch.cuda.is_available():
        raise RuntimeError('The SDFlow / StyleGAN2 models require CUDA.')
    mode = 'dev' if args.selector else 'train'
    names = ['r34'] + ([cfg['extra_teacher_backbone']] if cfg.get('extra_teacher_weights') else [])
    table = tolerances(args, cfg['attribute_index'], len(names))
    out = reserve_output(args.out_dir or args.checkpoint_dir/f'spdb_{mode}_s{args.step}')
    print('SPDB output:', out, flush=True)
    info = dict(complete=False, split=mode, args=vars(args), signature=signature,
                index_sha256=sha256(cfg['index_file']), torch_version=str(torch.__version__),
                code=code_version(), fit_split=manifest(*split),
                label_teachers=names if not args.selector else [], tolerances=table if not args.selector else {})
    meta = out / 'run.json'
    meta.write_text(json.dumps(info, indent=2, default=str) + '\n')
    train, heldout = split
    ctx = Editor(args, cfg, heldout if args.selector else train, bank)
    # The CNF samples Hutchinson noise. Seed after all training model constructors.
    torch.manual_seed(args.seed)
    if args.selector:
        from scripts.fit_spdb import load_selector
        from scripts.spdb_dev import run_dev
        selector = load_selector(args.selector, signature, ctx.device)
        info.update(selector_sha256=sha256(args.selector), calibration=selector.summary)
        run_dev(ctx, selector, out, args.dev_faces)
    else:
        audit(ctx, out, args, table)
    info['complete'] = True
    meta.write_text(json.dumps(info, indent=2, default=str) + '\n')
    if not args.selector:
        # Small diagnostic bundle without images, model tensors or local file paths.
        report = out / 'spdb_report.zip'
        with ZipFile(report, 'x', compression=ZIP_DEFLATED) as z:
            for name in ('summary.csv', 'requests.csv', 'cases.csv', 'reasons.json'):
                z.write(out/name, name)
            public = dict(info, args={k: v for k, v in vars(args).items() if not isinstance(v, Path)})
            z.writestr('run.json', json.dumps(public, indent=2))
        print('Diagnostic report:', report, flush=True)
    print('Finished SPDB:', out, flush=True)


if __name__ == '__main__':
    main()
