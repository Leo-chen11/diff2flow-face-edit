"""FlowEdit (Li et al., "Pixel-Perfect Puppetry: Precision-Guided Enhancement for Face Image and Video Editing",
ICLR 2026; github.com/yl4467/flow_edit) as a baseline: its image editor h_Edit_p2p_flowedit_w_guide (h-Edit-R +
Prompt-to-Prompt on Stable Diffusion v1.4, with an edit mask from the h-space direction similarity) run on the
faces scripts/editing_curves.py exported. Its video editing has no code in the repository and is not used.

This script runs in the method's OWN environment (its environment_p2p.yaml, the same edit_p2p environment as
h-Edit: python 3.8, torch 1.13.1, diffusers 0.18.0) and calls the official code unchanged, as the official
main_flowedit.py does: inversion_forward_process_ddpm, make_controller, register_attention_control,
h_Edit_p2p_flowedit_w_guide, with main_flowedit.py's get_h and local_encoder_pullback_zt bound to the UNet. It does
not import anything from this project but scripts/hedit_run.py's prompt table (plain python), so the two
environments never mix.

    1. export (this project's environment, once):
       python -m scripts.editing_curves --checkpoint_dir <run> --step <step> \\
           --independent_attr_weights ./data/r50_celebahq_eval.pth --independent_attr_backbone r50 \\
           --face_set consensus --sample_offset 500 --num_samples 500 --max_faces_per_attr 100 \\
           --method images --images_export --images_dir ./output/flowedit
    2. edit (the edit_p2p environment; resumable, finished images are skipped):
       python scripts/flowedit_run.py --flowedit_dir ~/flow_edit --images_dir ./output/flowedit
    3. score (this project's environment): scripts/editing_curves.py --method images with the same
       --face_set / --sample_offset / --num_samples / --max_faces_per_attr and --scales = the strengths run here

What is fixed, and why (every choice is written to <images_dir>/flowedit_config.json; a second run with other
settings into the same folder is refused, so a curve never mixes settings):
  * method       main_flowedit.py as the README's recommended command runs it: 50 steps, random (edit-friendly)
                 inversion (eta 1), w_orig 1, one optimisation step. That command leaves --mode at its default
                 "guide", and main_flowedit.py builds a Prompt-to-Prompt controller only for a mode ending in "p2p",
                 so the official run registers a plain AttentionStore: no attention replacement, no re-weighting,
                 no local blend (its --xa / --sa do nothing), although the README calls it "FlowEdit with P2P".
                 --controller store (default) is that; --controller p2p is the README's description (P2P cross /
                 self 0.4 / 0.35, local blend on the subject word, word weight 2.0 plus preprocessing()'s
                 heuristic, as main_flowedit.py builds it for a p2p mode), a variant to report as such. The edit step inside
                 h_Edit_p2p_flowedit_w_guide is hard-coded (-0.35 * correction, the reconstruction term commented
                 out), so --weight_reconstruction has no effect there; it is not exposed here
  * strength     w_edit (cfg_tar) swept over --strengths, with w^_orig (cfg_src_edit) tied to it as
                 max(w_orig, ratio * w_edit), ratio 2/3: the edit is -0.35 * (eps_tar - eps_src_edit), so the two
                 guidance weights are its only knob. The rule and the grid are scripts/hedit_run.py's, so the two
                 Stable Diffusion editors have one definition of strength; it passes through main_flowedit.py's
                 default (7.5, 5.0)
  * prompts      scripts/hedit_run.py's PROMPTS (or --prompts_json): the same source / target pair per attribute
                 and direction as h-Edit. The paper's own face prompts say "a person"; with that word Stable
                 Diffusion changed the gender along with the attribute in the h-Edit runs, so the subject noun
                 (man / woman, from the manifest) is used for both methods
  * randomness   main_flowedit.py sets no seed. Here the inversion is seeded per face x attribute (it depends
                 only on the image and the source prompt, and is shared by every strength), and every edit is
                 seeded again per face x attribute x strength before it starts (local_encoder_pullback_zt draws
                 a random start vector at every step): an image is the same whatever order, batch or resume
                 made it, and the strengths of one face differ only in w_edit
  * s0           --save_recon writes the VAE encode/decode of the source as strength 0: the method's floor
  * logging      the official cal_cosine prints one number per step; that output is swallowed (the computation
                 is untouched)

Output: <images_dir>/edits/<attribute>/s<strength>/<face>.png (512 x 512), the layout editing_curves reads.
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hedit_run import PROMPTS, entry_seed, fmt   # noqa: E402  (plain python, no project imports)


def strength_seed(base, face, attr, s):
    return entry_seed(base + 1, face, attr) + int(hashlib.sha1(fmt(s).encode()).hexdigest()[:6], 16) % 999983


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--flowedit_dir', required=True, help='the clone of github.com/yl4467/flow_edit')
    p.add_argument('--images_dir', default='./output/flowedit', help='where editing_curves exported manifest.json')
    p.add_argument('--strengths', nargs='+', type=float, default=[1.5, 2.5, 3.5, 5.0, 7.5, 10.0, 12.5, 15.0],
                   help='w_edit values (main_flowedit.py\'s default is 7.5)')
    p.add_argument('--orig_ratio', type=float, default=2.0 / 3.0, help='w^_orig = max(w_orig, ratio * w_edit)')
    p.add_argument('--cfg_src', type=float, default=1.0, help='w_orig (inversion and reconstruction)')
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--skip', type=int, default=0)
    p.add_argument('--controller', choices=['store', 'p2p'], default='store',
                   help='store: what the official command runs (no P2P); p2p: the README\'s "with P2P" variant')
    p.add_argument('--xa', type=float, default=0.4)
    p.add_argument('--sa', type=float, default=0.35)
    p.add_argument('--model_id', default='CompVis/stable-diffusion-v1-4')
    p.add_argument('--prompts_json', default=None, help='replace PROMPTS: {attr: {add|remove: [src, tar, blend]}}')
    p.add_argument('--attributes', nargs='+', default=None, help='only these attributes (names)')
    p.add_argument('--limit', type=int, default=None, help='only the first N manifest entries')
    p.add_argument('--per_attr', type=int, default=None, help='only the first N entries of each attribute')
    p.add_argument('--save_recon', action='store_true', help='also write the VAE round trip as strength 0')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--official_rng', action='store_true',
                   help='(checks only, one strength) no seed before the edit: the random draws continue from the '
                        'inversion, as main_flowedit.py seeded once would draw them')
    args = p.parse_args()

    if args.official_rng and len(args.strengths) != 1:
        raise SystemExit('--official_rng is for a check with one strength')
    fe = os.path.abspath(os.path.expanduser(args.flowedit_dir))
    for f in ('main_flowedit.py', os.path.join('inversion', 'p2p_h_edit.py')):
        if not os.path.exists(os.path.join(fe, f)):
            raise SystemExit(f'{fe} is not a clone of github.com/yl4467/flow_edit (no {f})')

    man_path = os.path.join(args.images_dir, 'manifest.json')
    if not os.path.exists(man_path):
        raise SystemExit(f'no {man_path}: export the faces first (scripts/editing_curves.py --method images '
                         f'--images_export)')
    man = json.load(open(man_path))
    prompts = PROMPTS
    if args.prompts_json:
        prompts = {a: {k: tuple(v) for k, v in dv.items()} for a, dv in json.load(open(args.prompts_json)).items()}
    entries = [e for e in man['entries'] if args.attributes is None or e['attribute'] in args.attributes]
    if args.per_attr:
        seen_attr, keep = {}, []
        for e in entries:
            if seen_attr.get(e['attribute'], 0) < args.per_attr:
                seen_attr[e['attribute']] = seen_attr.get(e['attribute'], 0) + 1
                keep.append(e)
        entries = keep
    if args.limit:
        entries = entries[:args.limit]
    bad = sorted({e['attribute'] for e in entries} - set(prompts))
    if bad:
        raise SystemExit(f'no prompts for {bad}')
    if any('subject' not in e for e in entries) and '{s}' in json.dumps(prompts):
        raise SystemExit(f'{man_path} has no subject per face (an older export): export the faces again')
    for s in args.strengths:
        if not (args.cfg_src <= max(args.cfg_src, args.orig_ratio * s) < s):
            print(f'[warn] w_edit {fmt(s)}: w^_orig = {fmt(max(args.cfg_src, args.orig_ratio * s))} breaks '
                  f'w_orig <= w^_orig < w_edit (kept, but say so)')

    cfg = {'method': 'FlowEdit (h_Edit_p2p_flowedit_w_guide)', 'model_id': args.model_id, 'steps': args.steps,
           'skip': args.skip, 'eta': 1.0, 'cfg_src': args.cfg_src, 'orig_ratio': args.orig_ratio,
           'controller': args.controller, 'optimization_steps': 1, 'seed': args.seed,
           'seeding': 'one seed per face x attribute, the edit continuing its draws (check)' if args.official_rng
           else 'inversion per face x attribute, edit per face x attribute x strength',
           'prompts': {a: {k: list(v) for k, v in dv.items()} for a, dv in prompts.items()}}
    if args.controller == 'p2p':
        cfg.update(xa=args.xa, sa=args.sa)
    cfg_path = os.path.join(args.images_dir, 'flowedit_config.json')
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path))
        diff = [k for k in cfg if old.get(k) != cfg[k]]
        if diff:
            raise SystemExit(f'{cfg_path} was written with other settings ({diff}): use another --images_dir, '
                             f'or delete the folder\'s edits/ and flowedit_config.json to start over')
    else:
        json.dump(cfg, open(cfg_path, 'w'), indent=1)

    todo = []
    for e in entries:
        out = {s: os.path.join(args.images_dir, 'edits', e['attribute'], f's{fmt(s)}', f'{e["face"]}.png')
               for s in args.strengths}
        if args.save_recon:
            out[0.0] = os.path.join(args.images_dir, 'edits', e['attribute'], 's0', f'{e["face"]}.png')
        missing = {s: f for s, f in out.items() if not os.path.exists(f)}
        if missing:
            todo.append((e, missing))
    print(f'{len(entries)} face x attribute entries, {len(todo)} with images still to make, '
          f'strengths {[fmt(s) for s in args.strengths]}')
    if not todo:
        return

    # the official code, imported only now (the edit_p2p environment). main_flowedit.py runs its module level on
    # import (the imports and the nltk downloads it needs); its __main__ block does not run
    sys.path.insert(0, fe)
    import types
    import torch
    from torch import autocast, inference_mode
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    import main_flowedit
    from utils.utils import tensor_to_pil
    from inversion.ddpm_inversion import inversion_forward_process_ddpm
    from inversion.p2p_h_edit import h_Edit_p2p_flowedit_w_guide
    from p2p.ptp_classes import AttentionStore, load_512
    from p2p.ptp_utils import register_attention_control
    from p2p.ptp_controller_utils import make_controller, preprocessing

    device = args.device
    pipe = StableDiffusionPipeline.from_pretrained(args.model_id)
    # as main_flowedit.py: its get_h (the UNet down + mid blocks) and the power iteration on it
    pipe.unet.get_h = types.MethodType(main_flowedit.get_h, pipe.unet)
    pipe.unet.local_encoder_pullback_zt = types.MethodType(main_flowedit.local_encoder_pullback_zt, pipe.unet)
    pipe = pipe.to(device)
    pipe.scheduler = DDIMScheduler.from_config(args.model_id, subfolder='scheduler')
    pipe.scheduler.config.timestep_spacing = 'leading'
    pipe.scheduler.set_timesteps(args.steps)
    # main_flowedit.py deep-copies the pipeline per image so no attention controller carries over; restoring the
    # default attention processors before each inversion does the same without the copy. diffusers'
    # set_attn_processor POPS the entries of the dict it is given, so it always gets a fresh copy
    default_procs = dict(pipe.unet.attn_processors)
    after = args.steps - args.skip
    use_cuda = str(device).startswith('cuda')

    def save(x, path):     # main_flowedit.py's decode and its utils.tensor_to_pil (via image_grid of one image)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with autocast('cuda', enabled=use_cuda), inference_mode():
            img = pipe.vae.decode(1 / 0.18215 * x).sample
        if img.dim() < 4:
            img = img[None]
        tmp = path[:-4] + '.part.png'      # written whole, then renamed: a stopped run leaves no half image
        tensor_to_pil(img)[0].save(tmp)
        os.replace(tmp, path)

    t_all, n_edits = time.time(), 0
    for k, (e, missing) in enumerate(todo):
        src, tar, blend = (x.replace('{s}', e['subject']) for x in prompts[e['attribute']][e['direction']])
        blended_word = blend.split(' ')
        t0 = time.time()
        torch.manual_seed(entry_seed(args.seed, e['face'], e['attribute']))
        x0 = load_512(os.path.join(args.images_dir, 'sources', f'{e["face"]}.png'), 0, 0, 0, 0, device)
        with autocast('cuda', enabled=use_cuda), inference_mode():
            w0 = (pipe.vae.encode(x0).latent_dist.mode() * 0.18215).float()
        if 0.0 in missing:
            save(w0, missing.pop(0.0))
        if not missing:
            continue
        pipe.unet.set_attn_processor(dict(default_procs))
        _, zs, wts, _ = inversion_forward_process_ddpm(pipe, w0, etas=1.0, prompt=src, cfg_scale_src=args.cfg_src,
                                                       num_inference_steps=args.steps, prog_bar=False)
        for s, path in sorted(missing.items()):
            if args.controller == 'store':    # main_flowedit.py for a mode not ending in "p2p" (its default)
                controller = AttentionStore()
            else:                               # main_flowedit.py for a p2p mode (word weight 2.0)
                _, eq_heur = preprocessing(src, tar, is_global_edit=True)
                eq = {'words': (blended_word[1],), 'values': (2.0,)}
                if eq_heur is not None:
                    eq = {'words': eq['words'] + eq_heur['words'], 'values': eq['values'] + eq_heur['values']}
                controller = make_controller(prompts=[src, tar],
                                             is_replace_controller=len(src.split(' ')) == len(tar.split(' ')),
                                             cross_replace_steps=args.xa, self_replace_steps=args.sa,
                                             blend_word=((blended_word[0],), (blended_word[1],)),
                                             equilizer_params=eq, num_steps=after, tokenizer=pipe.tokenizer,
                                             device=pipe.device)
            register_attention_control(pipe, controller)
            cfgs = [args.cfg_src, max(args.cfg_src, args.orig_ratio * s), s]
            if not args.official_rng:
                torch.manual_seed(strength_seed(args.seed, e['face'], e['attribute'], s))
            with contextlib.redirect_stdout(io.StringIO()):
                edited, _ = h_Edit_p2p_flowedit_w_guide(pipe, xT=wts[after], eta=1.0, prompts=[src, tar],
                                                        cfg_scales=cfgs, prog_bar=False, zs=zs[:after],
                                                        controller=controller, optimization_steps=1,
                                                        after_skip_steps=after, is_ddim_inversion=False)
            save(edited, path)
            n_edits += 1
            pipe.unet.set_attn_processor(dict(default_procs))
            del controller
            if use_cuda:
                torch.cuda.empty_cache()
        el = time.time() - t_all
        print(f'[{k + 1}/{len(todo)}] face {e["face"]} {e["attribute"]} {e["direction"]}: '
              f'{len(missing)} strengths in {time.time() - t0:.0f}s; {el / max(n_edits, 1):.1f}s per edit, '
              f'about {(len(todo) - k - 1) * (time.time() - t0) / 3600:.1f} h left', flush=True)
    print(f'done: {n_edits} edits in {(time.time() - t_all) / 3600:.2f} h')


if __name__ == '__main__':
    main()
