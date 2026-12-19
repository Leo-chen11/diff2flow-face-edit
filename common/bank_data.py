"""Data provenance for FFHQ direction banks. Keep fit and validation inputs disjoint."""
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath

import torch


def _path(value):
    if (not isinstance(value, str) or not value.strip() or value != value.strip()
            or '\\' in value or PurePosixPath(value).is_absolute()
            or '..' in value.split('/') or str(PurePosixPath(value)) != value or value == '.'):
        raise ValueError(f'Expected a canonical image path relative to image_root, got {value!r}')
    return value


def read_split(index_file):
    """Same binary split convention as SDFlowDataset. Never infer a split from row numbers."""
    train, heldout, seen = [], [], set()
    with open(index_file, newline='', encoding='utf-8-sig') as src:
        for row in csv.DictReader(src):
            path = _path(row['path'])
            if path in seen or row['split'] not in ('0', '1'):
                raise ValueError(f'Duplicate path or invalid split in {index_file}: {path}')
            seen.add(path)
            (train if row['split'] == '0' else heldout).append(path)
    if not train:
        raise ValueError(f'No training rows (split=0) in {index_file}')
    return train, heldout


def _digest(paths):
    return hashlib.sha256(json.dumps(sorted(paths), ensure_ascii=False).encode()).hexdigest()


def manifest(train, heldout):
    return dict(version=1, split='train', train_count=len(train), heldout_count=len(heldout),
                train_sha256=_digest(train), heldout_sha256=_digest(heldout))


def add_fit_args(parser):
    parser.add_argument('--index_file', default='./data/ffhq.txt', help='CSV with path,split (0 train, 1 held out)')
    parser.add_argument('--seed', type=int, default=0, help='Seed for direction construction')


def _aligned(file, keys, train):
    payload = torch.load(file, map_location='cpu')
    if not isinstance(payload, dict) or 'paths' not in payload:
        raise ValueError(f'{file}: missing paths. Recompute with path metadata to verify the split.')
    paths = payload['paths']
    positions = {_path(path): i for i, path in enumerate(paths)}
    if len(positions) != len(paths):
        raise ValueError(f'{file}: duplicate paths')
    missing = set(train).difference(positions)
    if missing:
        raise ValueError(f'{file}: missing {len(missing)} training images, e.g. {min(missing)}')
    data = next((payload[k] for k in keys if torch.is_tensor(payload.get(k))), None)
    if data is None or data.shape[0] != len(paths):
        raise ValueError(f'{file}: missing tensor or inconsistent row count')
    rows = torch.tensor([positions[p] for p in train], dtype=torch.long)
    return data.index_select(0, rows).float(), payload, rows


def training_inputs(args):
    """Gather every source independently by name before strata, statistics or fallbacks."""
    train, heldout = read_split(args.index_file)
    info = manifest(train, heldout)
    print(f'[Bank] {len(train)} train, {len(heldout)} held out, train SHA256={info["train_sha256"]}')
    torch.manual_seed(args.seed)
    latents = _aligned(args.latent_file, ('latents', 'latent', 'w', 'w_plus', 'wplus', 'values'), train)[0]
    if latents.ndim == 4 and latents.shape[1] == 1:
        latents = latents.squeeze(1)
    if latents.shape[1:] != (18, 512):
        raise ValueError(f'Expected [N,18,512] latents, got {latents.shape}')
    keys = ('preds', 'values', 'predictions', 'attrs', 'labels')
    binary = _aligned(args.preds_file, keys, train)[0]
    scores, raw, rows = _aligned(args.continuous_preds_file, keys, train)
    if any(t.ndim != 2 or t.size(1) < 40 for t in (binary, scores)):
        raise ValueError('Expected [N,40] attribute predictions')
    cross = {}
    if getattr(args, 'require_cross_judge_agree', None):
        clip = raw.get('values_cross_clip')
        ids = raw.get('cross_attribute_index', [])
        if not torch.is_tensor(clip) or clip.shape != (len(raw['paths']), len(ids)):
            raise ValueError('Missing or misaligned values_cross_clip/cross_attribute_index')
        filtered = clip.index_select(0, rows).float()
        cross = {int(a): filtered[:, i] for i, a in enumerate(ids)}
    return latents, binary, scores, train, cross, info


def save_bank(bank, path, info, args):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    bank['fit_split'] = info
    bank['build_history'] = [*bank.get('build_history', []), vars(args).copy()]
    torch.save(bank, path)
    summary = dict(fit_split=info, attribute_index=bank['attribute_index'],
                   num_k=bank['direction_units'].shape[1], build_history=bank['build_history'],
                   bank_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path.with_name(path.stem + '_meta.json').write_text(json.dumps(summary, indent=2) + '\n')


def require_split(bank, expected):
    if bank.get('fit_split') != expected:
        raise ValueError('Missing or incompatible bank split. Rebuild all rows from this --index_file.')


def check_training_bank(args, resume_save_dir):
    """Check provenance BEFORE creating a run or overwriting a config on resume."""
    path = Path(args.direction_bank_path)
    bank = torch.load(path, map_location='cpu')
    if 'fit_split' not in bank:
        if not args.allow_legacy_bank:
            raise ValueError('Unverified direction bank. Rebuild it or use --allow_legacy_bank for legacy runs only.')
        print('[WARN] Legacy bank: training-only provenance NOT verified.')
        return None
    require_split(bank, manifest(*read_split(args.index_file)))
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    if resume_save_dir:
        cfg = Path(resume_save_dir).parent / 'config.json'
        parent = json.loads(cfg.read_text()) if cfg.is_file() else {}
        if (parent.get('bank_sha256') != fingerprint
                or parent.get('attribute_index') != args.attribute_index):
            raise ValueError('Unverified or different parent bank/attribute order. Start a fresh run '
                             'or resume from the same verified bank and attribute order.')
    return fingerprint


def validation_indices(index_file, validation_file, limit):
    """Select a validation subset of split=1, never arbitrary training paths."""
    _, heldout = read_split(index_file)
    if validation_file:
        positions = {p: i for i, p in enumerate(heldout)}
        with open(validation_file, newline='', encoding='utf-8-sig') as src:
            requested = [_path(row['path']) for row in csv.DictReader(src)]
        if len(set(requested)) != len(requested) or set(requested).difference(positions):
            raise ValueError('Validation paths must be unique and belong to split=1')
        indices = [positions[p] for p in requested]
    else:
        indices = list(range(len(heldout)))
    if limit <= 0 or not indices:
        raise ValueError('No validation samples selected')
    return indices[:limit]
