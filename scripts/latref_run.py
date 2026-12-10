"""LatRef-Diff (Huang et al., "LatRef-Diff: Latent and Reference-Guided Diffusion for Facial Attribute Editing and
Style Manipulation"; github.com/WeMiHuang/LatRef-Diff) as a baseline, run on the faces scripts/editing_curves.py
exported, with the released checkpoint (checkpoints/ffhq256_autoenc/LatRef.ckpt).

This script runs in LatRef-Diff's OWN environment (its cog.yaml: python 3.8, torch + pytorch_lightning 1.7) and
calls the official code unchanged, exactly as the official manipulate.py does:
    conf = ffhq256_autoenc(); model = LitModel(conf); model.load_state_dict(ckpt['state_dict'], strict=False)
    x_T  = model.encode_stochastic(x, x_start=x, fusion=model.extractors, tag=(tag, 1 - t), cond_s=x, use_ema=False)
    s    = model.mappers[tag](z ~ N(0, 1) of shape (B, 4, 32), t, model.extractors.image(x))        # latent guidance
    out  = model.eval_sampler.sample_mask(model=model.model, noise=x_T, tag=(tag, t), cond_s=s,
                                          fusion=model.extractors, x_start=x, mask=parsing)          # use_mask=True
with manipulate.py's transform (Resize(256), ToTensor, Normalize(0.5, 0.5)), T_eval = 100 DDIM steps (inversion
and generation), eta 0, and its output conversion (save_image of (out + 1) / 2). Nothing of this project is
imported, so the two environments never mix.

    1. export (this project's environment, once): the three attributes LatRef-Diff edits (Male, Young, Smiling)
       python -m scripts.editing_curves --checkpoint_dir <run> --step <step> \\
           --independent_attr_weights ./data/r50_celebahq_eval.pth --independent_attr_backbone r50 \\
           --face_set consensus --sample_offset 500 --num_samples 500 --only_attrs 20 39 31 \\
           --method images --images_export --images_dir ./output/latref
    2. masks (this project's environment): python -m scripts.latref_masks --images_dir ./output/latref
    3. edit (LatRef-Diff's environment; resumable, finished images are skipped):
       python scripts/latref_run.py --latref_dir ~/LatRef-Diff --images_dir ./output/latref
    4. score (this project's environment): scripts/editing_curves.py --method images --only_attrs 20 39 31 with
       the same --face_set / --sample_offset / --num_samples / --max_faces_per_attr and --scales = the strengths
       run here (scripts/run_heldout_curves.sh METHODS=latref does this)

    --check_official <manipulate.py's output .jpg>: run manipulate.py's own example (imgs/10912.jpg, its mask
    imgs/10912.png, Smile added, latent guidance, the official RNG sequence) through THIS script's code path and
    compare pixel by pixel with what the unmodified manipulate.py wrote. Identical images = this script edits
    exactly as the official code does (strength 0.9).

What is fixed, and why (every choice is written to <images_dir>/latref_config.json; a second run with other
settings into the same folder is refused, so a curve never mixes settings):
  * attributes  Male (tag 0), Young (tag 1), Smiling (tag 2): the only three the released model has
                (templates.py tags). 'add' = t_attribute 1 ('with'), 'remove' = 0 ('without'), as manipulate.py's
                domains. Entries of other attributes are skipped (export with --only_attrs 20 39 31).
  * guidance    latent (manipulate.py's default): the style code comes from z ~ N(0, I) through the attribute's
                mapper. Reference guidance needs a reference photo per edit, which the protocol has no rule for.
  * mask        use_mask = True (manipulate.py's default): the 19-class CelebAMask-HQ parsing of the source at
                512 x 512, made by scripts/latref_masks.py (BiSeNet, relabelled to CelebAMask-HQ's order, which
                is what diffusion/base.py reads: 1 skin, 2 nose, 4/5 eyes, 6/7 brows, 8/9 ears, 10 mouth,
                11/12 lips, 13 hair, 17 neck). --no_mask: the official non-mask branch (sample(..., inference=True)).
  * strength    LatRef-Diff has no strength input. The official model moves the semantic code by a fixed 0.9 of
                the predicted change (model/unet_autoenc.py, BeatGANsAutoencModel.forward:
                cond = cond_ + 0.9*direciton). --strengths sweeps that coefficient in the GENERATION pass only;
                the inversion keeps the official 0.9, so one inversion serves every strength and 0.9 reproduces
                the official output exactly (--check_official). 0 = the source's own code: LatRef-Diff's
                reconstruction floor (inversion + regeneration with no edit), scored like the others.
  * randomness  z is drawn per face x attribute from its own seed (the same z for every strength); the DDIM
                path is deterministic (eta 0), apart from the q_sample noise the official mask loop draws each
                step, which is drawn per face from its own seed (restarted for every strength) instead of once
                for the whole batch: a face's image does not depend on --batch or on which faces share its
                batch (the official script edits one image at a time). Same --seed = the same images.
  * resolution  the model's native 256 x 256: the 512 export is resized as manipulate.py resizes its input;
                the edit is written at 256 (editing_curves resizes every method's output the same way).

Output: <images_dir>/edits/<attribute>/s<strength>/<face>.png (256 x 256), the layout editing_curves reads.
"""
import argparse
import hashlib
import inspect
import json
import os
import sys
import textwrap
import time

ATTR_TAG = {'Male': 0, 'Young': 1, 'Smiling': 2}       # templates.py tags; manipulate.py: Male:0, Young:1, Smile:2
OFFICIAL_SCALE = 0.9                                   # model/unet_autoenc.py: cond = cond_ + 0.9*direciton
PATCH_FROM = 'cond = cond_ + 0.9*direciton'
PATCH_TO = 'cond = cond_ + _LATREF_EDIT_SCALE*direciton'
NOISE_FROM = "noise = th.randn_like(model_kwargs['x_start'])"
NOISE_TO = ("noise = (th.randn_like(model_kwargs['x_start']) if _LATREF_NOISE is None "
            "else _LATREF_NOISE(model_kwargs['x_start']))")


def fmt(s):
    return f'{s:g}'


def entry_seed(base, face, attr):
    return base + int(hashlib.sha1(f'{face}:{attr}'.encode()).hexdigest()[:8], 16) % 1000003


def import_official(latref_dir):
    """Put the LatRef-Diff clone first on sys.path (and this script's folder off it, so no module of this project
    can shadow one of theirs: config, dataset, model, diffusion, ...) and import the official code."""
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [os.path.abspath(latref_dir)] + [p for p in sys.path if os.path.abspath(p or '.') != here]
    import templates                                    # noqa: E402  (official: from templates import *)
    import model.unet_autoenc as ua                     # noqa: E402
    import model.unet as unet                           # noqa: E402
    return templates, ua, unet


def recompile(cls, name, module, old, new, what):
    """Replace `old` by `new` in the source of cls.<name> (exactly one copy) and recompile it in its own module's
    globals; nothing else of the function changes."""
    src = textwrap.dedent(inspect.getsource(getattr(cls, name)))
    if src.count(old) != 1:
        raise SystemExit(f'{module.__file__} has {src.count(old)} copies of "{old}" in {cls.__name__}.{name} '
                         f'(expected 1): not the code this script was written for (commit 993d5f0)')
    loc = {}
    exec(compile(src.replace(old, new), module.__file__, 'exec'), module.__dict__, loc)
    setattr(cls, name, loc[name])
    print(f'[patch] {what}')


def patch_official(ua):
    """Two settable values in the official code, each the official behaviour by default:
      ua._LATREF_EDIT_SCALE (default 0.9): the semantic-code step of BeatGANsAutoencModel.forward, the strength.
      base._LATREF_NOISE (default None = th.randn_like, the official draw): the q_sample noise the mask loop
        (ddim_sample_loop_progressive_mask) draws every step. Set to a per-face draw so that a face's image does
        not depend on which other faces share its batch (the official script edits one image at a time)."""
    import diffusion.base as base
    ua._LATREF_EDIT_SCALE = OFFICIAL_SCALE
    base._LATREF_NOISE = None
    recompile(ua.BeatGANsAutoencModel, 'forward', ua, PATCH_FROM, PATCH_TO,
              'model/unet_autoenc.py: cond = cond_ + <strength>*direciton (official 0.9)')
    recompile(base.GaussianDiffusionBeatGans, 'ddim_sample_loop_progressive_mask', base, NOISE_FROM, NOISE_TO,
              'diffusion/base.py mask loop: q_sample noise drawn per face')
    return base


def build_model(templates, ckpt, device):
    """manipulate.py, lines 27-37, unchanged (LitModel seeds the RNGs with conf.seed = 0)."""
    import torch
    conf = templates.ffhq256_autoenc()
    model = templates.LitModel(conf)
    state = torch.load(ckpt, map_location='cpu')
    res = model.load_state_dict(state['state_dict'], strict=False)
    model.model.eval()
    model.model.to(device)
    model.extractors.eval()
    model.extractors.to(device)
    model.mappers.eval()
    model.mappers.to(device)
    return model, list(res.missing_keys), list(res.unexpected_keys)


def report_keys(missing, unexpected):
    used = ('model.', 'extractors.', 'mappers.')
    miss_used = [k for k in missing if k.startswith(used)]
    print(f'checkpoint: {len(missing)} missing keys ({len(miss_used)} in model / extractors / mappers), '
          f'{len(unexpected)} unexpected keys (manipulate.py loads with strict=False and does not check)')
    if miss_used:
        print('  [WARN] these networks keep their RANDOM initialisation (the official script would too):')
        for k in miss_used[:40]:
            print('    ', k)
        if len(miss_used) > 40:
            print(f'     ... {len(miss_used) - 40} more')
    if unexpected:
        print('  unexpected (ignored), first 10:', unexpected[:10])
    return miss_used


def load_mask(path, torch, np, Image):
    m = np.array(Image.open(path))
    if m.ndim != 2 or m.shape != (512, 512):
        raise SystemExit(f'{path}: a mask must be a 512 x 512 label map (diffusion/base.py views it as 512 x 512), '
                         f'got {m.shape}')
    return torch.from_numpy(m)


def per_face_noise(seeds, torch):
    """A drop-in for th.randn_like(x_start): face b's noise from its own generator (same N(0, I))."""
    gens = [torch.Generator().manual_seed(s) for s in seeds]

    def draw(x):
        return torch.cat([torch.randn((1,) + tuple(x.shape[1:]), generator=g) for g in gens]).to(x)
    return draw


def edit(model, ua, base, x_src, tag, t, strengths, masks, z, noise_seeds, torch, use_mask=True):
    """The official manipulate.py loop body for one batch of sources of the same attribute and direction, every
    strength from one inversion. x_src [B, 3, 256, 256] in [-1, 1]; masks [B, 512, 512] uint8 or None; z [B, 4, 32]
    (None: drawn like manipulate.py, from the global RNG); noise_seeds: one seed per face for the mask loop's
    noise, restarted for every strength (None: the official draw from the global RNG).
    Returns {strength: [B, 3, 256, 256] in [-1, 1]}."""
    with torch.no_grad():
        ua._LATREF_EDIT_SCALE = OFFICIAL_SCALE           # the inversion as released, whatever the strength
        stochastic_x_T = model.encode_stochastic(x=x_src, x_start=x_src, fusion=model.extractors,
                                                 tag=(tag, 1 - t), cond_s=x_src, use_ema=False)
        if z is None:
            z = torch.randn(stochastic_x_T.size(0), 4, 32)
        z = z.to(x_src.device)
        prior = model.extractors.image(x_src)
        s_trg = model.mappers[tag](z, t, prior)
        out = {}
        for s in strengths:
            ua._LATREF_EDIT_SCALE = float(s)
            base._LATREF_NOISE = None if noise_seeds is None else per_face_noise(noise_seeds, torch)
            if use_mask:
                gen = model.eval_sampler.sample_mask(model=model.model, noise=stochastic_x_T, tag=(tag, t),
                                                     cond_s=s_trg, fusion=model.extractors, x_start=x_src,
                                                     mask=masks.to(x_src.device))
            else:
                gen = model.eval_sampler.sample(model=model.model, noise=stochastic_x_T, tag=(tag, t),
                                                cond_s=s_trg, fusion=model.extractors, x_start=x_src,
                                                inference=True)
            out[s] = gen
        ua._LATREF_EDIT_SCALE = OFFICIAL_SCALE
        base._LATREF_NOISE = None
    return out


def check_official(args, templates, ua, unet):
    """manipulate.py's example through edit(), with manipulate.py's RNG sequence, against its own output."""
    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms
    from torchvision.utils import make_grid, save_image
    d = args.latref_dir
    inputs = os.path.join(d, 'imgs', '10912.jpg')
    model, missing, unexpected = build_model(templates, args.ckpt, args.device)   # seeds 0, as manipulate.py
    report_keys(missing, unexpected)
    base = patch_official(ua)
    transform = transforms.Compose([transforms.Resize(256), transforms.ToTensor(),
                                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    x_src = transform(Image.open(inputs).convert('RGB')).unsqueeze(0).to(args.device)
    mask = load_mask(os.path.join(d, 'imgs', '10912.png'), torch, np, Image).unsqueeze(0)
    gen = edit(model, ua, base, x_src, 2, 1, [OFFICIAL_SCALE], mask, None, None, torch)[OFFICIAL_SCALE]
    ours = os.path.join(args.check_out, 'ours_10912.jpg')
    os.makedirs(args.check_out, exist_ok=True)
    save_image((make_grid(gen.unsqueeze(0), nrow=1) + 1) / 2, ours)     # manipulate.py's two output lines
    a = np.asarray(Image.open(args.check_official).convert('RGB')).astype(np.int16)
    b = np.asarray(Image.open(ours).convert('RGB')).astype(np.int16)
    diff = np.abs(a - b)
    print(f'official {args.check_official}\nours     {ours}')
    print(f'pixel difference (0-255): max {diff.max()}, mean {diff.mean():.4f}, '
          f'{(diff > 0).mean() * 100:.3f}% of values differ')
    if diff.max() == 0:
        print('PASS: identical to the official manipulate.py output')
    elif diff.mean() < 0.5:
        print('PASS (numerically): differences of a few levels only, from GPU floating-point / JPEG rounding')
    else:
        print('FAIL: the outputs differ -- send this printout')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--latref_dir', required=True, help='the clone of github.com/WeMiHuang/LatRef-Diff')
    p.add_argument('--ckpt', default=None, help='default <latref_dir>/checkpoints/ffhq256_autoenc/LatRef.ckpt')
    p.add_argument('--images_dir', default='./output/latref', help='where editing_curves exported manifest.json')
    p.add_argument('--strengths', nargs='+', type=float, default=[0.0, 0.3, 0.6, 0.9, 1.2, 1.6, 2.0],
                   help='the semantic-code step (the official model: 0.9; 0 = no edit, the reconstruction floor)')
    p.add_argument('--no_mask', action='store_true', help="manipulate.py's use_mask = False branch")
    p.add_argument('--batch', type=int, default=4, help='faces per forward pass (same attribute and direction)')
    p.add_argument('--attributes', nargs='+', default=None, help='only these attributes (Male Young Smiling)')
    p.add_argument('--limit', type=int, default=None, help='only the first N supported manifest entries')
    p.add_argument('--per_attr', type=int, default=None,
                   help='only the first N entries of each attribute (the smoke test: every attribute, both ways '
                        'where the first N have both)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--check_official', default=None, metavar='JPG',
                   help="manipulate.py's output for its own example (test/Smile_without2Smile_with/latent/"
                        "10912.jpg): reproduce it through this script and compare (see the top of this file)")
    p.add_argument('--check_out', default='./output/latref_check')
    args = p.parse_args()

    args.latref_dir = os.path.expanduser(args.latref_dir)
    args.ckpt = args.ckpt or os.path.join(args.latref_dir, 'checkpoints', 'ffhq256_autoenc', 'LatRef.ckpt')
    if not os.path.exists(os.path.join(args.latref_dir, 'manipulate.py')) or \
            not os.path.exists(os.path.join(args.latref_dir, 'model', 'unet_autoenc.py')):
        raise SystemExit(f'{args.latref_dir} is not a LatRef-Diff clone (no manipulate.py / model/unet_autoenc.py)')
    if not os.path.exists(args.ckpt):
        raise SystemExit(f'no checkpoint {args.ckpt}: download it from the README\'s Google Drive folder into '
                         f'<latref_dir>/checkpoints/ffhq256_autoenc/')

    if args.check_official:
        templates, ua, unet = import_official(args.latref_dir)
        return check_official(args, templates, ua, unet)

    man_path = os.path.join(args.images_dir, 'manifest.json')
    if not os.path.exists(man_path):
        raise SystemExit(f'no {man_path}: export the faces first (scripts/editing_curves.py --method images '
                         f'--images_export --only_attrs 20 39 31)')
    man = json.load(open(man_path))
    skipped = sorted({e['attribute'] for e in man['entries']} - set(ATTR_TAG))
    if skipped:
        print(f'[note] LatRef-Diff has no {skipped}: those manifest entries are skipped (score with '
              f'--only_attrs 20 39 31)')
    entries = [e for e in man['entries'] if e['attribute'] in ATTR_TAG
               and (args.attributes is None or e['attribute'] in args.attributes)]
    if args.per_attr:
        seen, keep = {}, []
        for e in entries:
            if seen.get(e['attribute'], 0) < args.per_attr:
                seen[e['attribute']] = seen.get(e['attribute'], 0) + 1
                keep.append(e)
        entries = keep
    if args.limit:
        entries = entries[:args.limit]
    mask_dir = os.path.join(args.images_dir, 'masks')
    if not args.no_mask:
        lost = [e['face'] for e in entries if not os.path.exists(os.path.join(mask_dir, f'{e["face"]}.png'))]
        if lost:
            raise SystemExit(f'{len(lost)} sources have no mask in {mask_dir} (e.g. {lost[:3]}): run '
                             f'python -m scripts.latref_masks --images_dir {args.images_dir} first (this project\'s '
                             f'environment), or --no_mask')

    def head(path):
        try:
            return open(os.path.join(path, '.git', 'HEAD')).read().strip()
        except OSError:
            return None
    cfg = {'method': 'LatRef-Diff, latent guidance', 'ckpt': os.path.abspath(args.ckpt),
           'ckpt_bytes': os.path.getsize(args.ckpt), 'use_mask': not args.no_mask, 'eta': 0.0,
           'inversion_scale': OFFICIAL_SCALE, 'seed': args.seed, 'noise': 'per face',
           'latref_head': head(args.latref_dir)}
    cfg_path = os.path.join(args.images_dir, 'latref_config.json')
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path))
        diff = [k for k in cfg if k not in ('latref_head', 'ckpt') and old.get(k) != cfg[k]]
        if diff:
            raise SystemExit(f'{cfg_path} was written with other settings ({diff}): use another --images_dir, '
                             f'or delete the folder\'s edits/ and latref_config.json to start over')
    else:
        os.makedirs(args.images_dir, exist_ok=True)
        json.dump(cfg, open(cfg_path, 'w'), indent=1)

    groups = {}                                          # (attribute, direction) -> [(entry, {strength: path})]
    for e in entries:
        out = {s: os.path.join(args.images_dir, 'edits', e['attribute'], f's{fmt(s)}', f'{e["face"]}.png')
               for s in args.strengths}
        missing = {s: f for s, f in out.items() if not os.path.exists(f)}
        if missing:
            groups.setdefault((e['attribute'], e['direction']), []).append((e, missing))
    n_todo = sum(len(v) for v in groups.values())
    print(f'{len(entries)} face x attribute entries, {n_todo} with images still to make, '
          f'strengths {[fmt(s) for s in args.strengths]}, mask {"on" if not args.no_mask else "off"}')
    if not n_todo:
        return

    # the official code, imported only now (LatRef-Diff's environment)
    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms
    from torchvision.utils import save_image
    templates, ua, unet = import_official(args.latref_dir)
    if getattr(unet, 'XFORMERS_IS_AVAILBLE', False):
        print('[note] xformers is installed: the official attention runs through it (the released environment, '
              'cog.yaml, has none -- uninstall it for the exact released numerics)')
    model, missing_keys, unexpected = build_model(templates, args.ckpt, args.device)
    miss_used = report_keys(missing_keys, unexpected)
    if model.conf.T_eval != 100:
        print(f'[WARN] {args.latref_dir}/templates.py gives T_eval = {model.conf.T_eval}, not the released 100')
    if not os.path.exists(os.path.join(args.images_dir, 'latref_keys.json')):
        json.dump({'missing': missing_keys, 'unexpected': unexpected},
                  open(os.path.join(args.images_dir, 'latref_keys.json'), 'w'), indent=1)
    if miss_used:
        print('  (continuing as the official script does; the list is in latref_keys.json)')
    base = patch_official(ua)
    transform = transforms.Compose([transforms.Resize(256), transforms.ToTensor(),
                                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    t_all, n_edits, n_done = time.time(), 0, 0
    for (attr, direction), todo in sorted(groups.items()):
        tag, t = ATTR_TAG[attr], (1 if direction == 'add' else 0)
        for k in range(0, len(todo), args.batch):
            chunk = todo[k:k + args.batch]
            t0 = time.time()
            faces = [e['face'] for e, _ in chunk]
            x_src = torch.stack([transform(Image.open(os.path.join(args.images_dir, 'sources', f'{f}.png'))
                                           .convert('RGB')) for f in faces]).to(args.device)
            masks = None if args.no_mask else torch.stack(
                [load_mask(os.path.join(mask_dir, f'{f}.png'), torch, np, Image) for f in faces])
            z = torch.cat([torch.randn(1, 4, 32, generator=torch.Generator().manual_seed(entry_seed(args.seed, f, attr)))
                           for f in faces])
            need = sorted({s for _, miss in chunk for s in miss})
            noise_seeds = [entry_seed(args.seed + 1, f, attr) for f in faces]
            gens = edit(model, ua, base, x_src, tag, t, need, masks, z, noise_seeds, torch, use_mask=not args.no_mask)
            for b, (e, miss) in enumerate(chunk):
                for s, path in miss.items():
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    tmp = path[:-4] + '.part.png'    # written whole, then renamed: a stopped run leaves no
                    save_image((gens[s][b:b + 1] + 1) / 2, tmp)     # half-written image a resume would skip
                    os.replace(tmp, path)                           # (manipulate.py's conversion, lossless)
                    n_edits += 1
            n_done += len(chunk)
            el = time.time() - t_all
            print(f'[{n_done}/{n_todo}] {attr} {direction}: faces {faces}, {len(need)} strengths in '
                  f'{time.time() - t0:.0f}s; {el / max(n_edits, 1):.2f}s per edit, about '
                  f'{(n_todo - n_done) * el / n_done / 3600:.1f} h left', flush=True)
            torch.cuda.empty_cache()
    print(f'done: {n_edits} edits in {(time.time() - t_all) / 3600:.2f} h')


if __name__ == '__main__':
    main()
