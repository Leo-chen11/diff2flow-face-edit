"""h-Edit (Nguyen et al., "h-Edit: Effective and Flexible Diffusion-Based Editing via Doob's h-Transform",
CVPR 2025; github.com/nktoan/h-edit, Apache-2.0) as a baseline: the method's main setting, implicit h-Edit-R +
Prompt-to-Prompt on Stable Diffusion v1.4, run on the faces scripts/editing_curves.py exported.

This script runs in h-Edit's OWN environment (its text-guided/environment_p2p.yaml: python 3.8, torch 1.13.1,
diffusers 0.18.0) and calls the official functions unchanged -- inversion_forward_process_ddpm, make_controller,
register_attention_control, h_Edit_p2p_implicit -- exactly as the official text-guided/main_demo.py does. It does
not import anything from this project, so the two environments never mix.

    1. export (this project's environment, once):
       python -m scripts.editing_curves --checkpoint_dir <run> --step <step> \\
           --independent_attr_weights ./data/r50_celebahq_eval.pth --independent_attr_backbone r50 \\
           --face_set consensus --sample_offset 500 --num_samples 500 --max_faces_per_attr 100 \\
           --method images --images_export --images_dir ./output/hedit
    2. edit (h-Edit's environment; resumable, finished images are skipped):
       python scripts/hedit_run.py --hedit_dir ~/h-edit --images_dir ./output/hedit
    3. score (this project's environment): scripts/editing_curves.py --method images with the same
       --face_set / --sample_offset / --num_samples / --max_faces_per_attr and --scales = the strengths run here

What is fixed, and why (every choice is written to <images_dir>/hedit_config.json; a second run with other
settings into the same folder is refused, so a curve never mixes settings):
  * method       implicit h-Edit-R + P2P, one optimisation step, 50 steps, random (edit-friendly) inversion,
                 w_orig = 1, P2P cross / self attention 0.4 / 0.35, local blend on the subject word, the official
                 word re-weighting (2.0 on the blend word, 1.5 on the changed words): the paper's PIE-Bench setting
                 and main_demo.py's defaults
  * strength     w_edit (the target guidance, the paper's "higher w_edit = stronger edit", App. F.2), swept over
                 --strengths, with w^_orig tied to it as w^_orig = max(w_orig, ratio * w_edit), ratio 2/3: this
                 passes through the paper's default (7.5, 5.0) and keeps its rule w_orig <= w^_orig < w_edit
  * prompts      one source / target pair per attribute and direction (PROMPTS below; --prompts_json to
                 change): a word replaced where the attribute has an antonym (woman/man, old/young,
                 serious/smiling), a phrase added (glasses, bangs) or removed. The removal of an added phrase
                 needs no negation: the h-Edit update subtracts the source-prompt score
  * inversion    once per face x attribute (it depends only on the image and the source prompt) and shared by
                 every strength, seeded per face x attribute: the strengths of one face differ only in w_edit
  * s0           --save_recon writes the VAE encode/decode of the source as strength 0: the method's floor
                 (what any edit of it loses before editing), scored like the others

Output: <images_dir>/edits/<attribute>/s<strength>/<face>.png (512 x 512), the layout editing_curves reads.
"""
import argparse
import hashlib
import json
import os
import sys
import time


PROMPTS = {   # attribute -> direction -> (source prompt, target prompt, "source_blend_word target_blend_word");
    # {s} = the face's subject noun (man / woman, from the manifest): the source prompt is a caption of the source
    # image, as in the method's own benchmark. A gender-free "person" let Stable Diffusion's prior change the
    # gender with the attribute (a man given bangs became a woman), which no other method is asked to risk.
    'Male': {'add': ('a photo of a woman', 'a photo of a man', 'woman man'),
             'remove': ('a photo of a man', 'a photo of a woman', 'man woman')},
    'Young': {'add': ('a photo of an old {s}', 'a photo of a young {s}', '{s} {s}'),
              'remove': ('a photo of a young {s}', 'a photo of an old {s}', '{s} {s}')},
    'Smiling': {'add': ('a photo of a serious {s}', 'a photo of a smiling {s}', '{s} {s}'),
                'remove': ('a photo of a smiling {s}', 'a photo of a serious {s}', '{s} {s}')},
    'Eyeglasses': {'add': ('a photo of a {s}', 'a photo of a {s} with eyeglasses', '{s} {s}'),
                   'remove': ('a photo of a {s} with eyeglasses', 'a photo of a {s}', '{s} {s}')},
    'Bangs': {'add': ('a photo of a {s}', 'a photo of a {s} with bangs', '{s} {s}'),
              'remove': ('a photo of a {s} with bangs', 'a photo of a {s}', '{s} {s}')},
}


def fmt(s):
    return f'{s:g}'


def entry_seed(base, face, attr):
    return base + int(hashlib.sha1(f'{face}:{attr}'.encode()).hexdigest()[:8], 16) % 1000003


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--hedit_dir', required=True, help='the clone of github.com/nktoan/h-edit (or its text-guided/)')
    p.add_argument('--images_dir', default='./output/hedit', help='where editing_curves exported manifest.json')
    p.add_argument('--strengths', nargs='+', type=float, default=[1.5, 2.5, 3.5, 5.0, 7.5, 10.0, 12.5, 15.0],
                   help='w_edit values (the paper default is 7.5)')
    p.add_argument('--orig_ratio', type=float, default=2.0 / 3.0, help='w^_orig = max(w_orig, ratio * w_edit)')
    p.add_argument('--cfg_src', type=float, default=1.0, help='w_orig (inversion and reconstruction)')
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--skip', type=int, default=0)
    p.add_argument('--xa', type=float, default=0.4)
    p.add_argument('--sa', type=float, default=0.35)
    p.add_argument('--optimization_steps', type=int, default=1)
    p.add_argument('--weight_reconstruction', type=float, default=0.1, help='used only with optimization_steps > 1')
    p.add_argument('--model_id', default='CompVis/stable-diffusion-v1-4')
    p.add_argument('--prompts_json', default=None, help='replace PROMPTS: {attr: {add|remove: [src, tar, blend]}}')
    p.add_argument('--attributes', nargs='+', default=None, help='only these attributes (names)')
    p.add_argument('--limit', type=int, default=None, help='only the first N manifest entries')
    p.add_argument('--per_attr', type=int, default=None,
                   help='only the first N entries of each attribute (a smoke test that sees every attribute\'s '
                        'prompts: the manifest lists the faces attribute by attribute, so --limit alone may '
                        'see only one attribute)')
    p.add_argument('--save_recon', action='store_true', help='also write the VAE round trip as strength 0')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()

    tg = args.hedit_dir if os.path.basename(os.path.normpath(args.hedit_dir)) == 'text-guided' \
        else os.path.join(args.hedit_dir, 'text-guided')
    if not os.path.exists(os.path.join(tg, 'inversion', 'p2p_h_edit.py')):
        raise SystemExit(f'{tg} is not h-Edit\'s text-guided folder (no inversion/p2p_h_edit.py)')
    sys.path.insert(0, os.path.abspath(tg))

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
        seen_attr = {}
        keep = []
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
        raise SystemExit(f'{man_path} has no subject per face (an older export): export the faces again '
                         f'(scripts/editing_curves.py --method images --images_export)')
    for s in args.strengths:
        if not (args.cfg_src <= max(args.cfg_src, args.orig_ratio * s) < s):
            print(f'[warn] w_edit {fmt(s)}: w^_orig = {fmt(max(args.cfg_src, args.orig_ratio * s))} breaks the '
                  f'paper\'s rule w_orig <= w^_orig < w_edit (kept, but say so)')

    cfg = {'method': 'h-Edit-R + P2P, implicit', 'model_id': args.model_id, 'steps': args.steps, 'skip': args.skip,
           'eta': 1.0, 'cfg_src': args.cfg_src, 'orig_ratio': args.orig_ratio, 'xa': args.xa, 'sa': args.sa,
           'optimization_steps': args.optimization_steps, 'weight_reconstruction': args.weight_reconstruction,
           'seed': args.seed, 'prompts': {a: {k: list(v) for k, v in dv.items()} for a, dv in prompts.items()}}
    cfg_path = os.path.join(args.images_dir, 'hedit_config.json')
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path))
        diff = [k for k in cfg if old.get(k) != cfg[k]]
        if diff:
            raise SystemExit(f'{cfg_path} was written with other settings ({diff}): use another --images_dir, '
                             f'or delete the folder\'s edits/ and hedit_config.json to start over')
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

    # the official code, imported only now (h-Edit's environment)
    import nltk
    import torch
    from torch import autocast, inference_mode
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from PIL import Image
    from inversion.ddpm_inversion import inversion_forward_process_ddpm
    from inversion.p2p_h_edit import h_Edit_p2p_implicit
    from p2p.ptp_classes import load_512
    from p2p.ptp_utils import register_attention_control
    from p2p.ptp_controller_utils import make_controller, preprocessing
    for pkg in ('punkt', 'punkt_tab'):     # word_tokenize in preprocessing(), as main_demo.py downloads them
        nltk.download(pkg, quiet=True)

    device = args.device
    pipe = StableDiffusionPipeline.from_pretrained(args.model_id).to(device)
    pipe.scheduler = DDIMScheduler.from_config(args.model_id, subfolder='scheduler')
    pipe.scheduler.config.timestep_spacing = 'leading'
    pipe.scheduler.set_timesteps(args.steps)
    # restored before each inversion (no stale controller). diffusers' set_attn_processor POPS the entries of the
    # dict it is given, so it always gets a fresh copy
    default_procs = dict(pipe.unet.attn_processors)
    after = args.steps - args.skip

    def save(x, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with autocast('cuda'), inference_mode():
            img = pipe.vae.decode(1 / 0.18215 * x).sample
        arr = ((img[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        tmp = path[:-4] + '.part.png'      # written whole, then renamed: a stopped run leaves no half image
        Image.fromarray(arr).save(tmp)
        os.replace(tmp, path)

    t_all, n_edits = time.time(), 0
    for k, (e, missing) in enumerate(todo):
        src, tar, blend = (x.replace('{s}', e['subject']) for x in prompts[e['attribute']][e['direction']])
        blended_word = blend.split(' ')
        t0 = time.time()
        torch.manual_seed(entry_seed(args.seed, e['face'], e['attribute']))
        x0 = load_512(os.path.join(args.images_dir, 'sources', f'{e["face"]}.png'), 0, 0, 0, 0, device)
        with autocast('cuda'), inference_mode():
            w0 = (pipe.vae.encode(x0).latent_dist.mode() * 0.18215).float()
        if 0.0 in missing:
            save(w0, missing.pop(0.0))
        if not missing:
            continue
        pipe.unet.set_attn_processor(dict(default_procs))
        _, zs, wts, _ = inversion_forward_process_ddpm(pipe, w0, etas=1.0, prompt=src, cfg_scale_src=args.cfg_src,
                                                       num_inference_steps=args.steps, prog_bar=False)
        for s, path in sorted(missing.items()):
            # the controller exactly as main_demo.py builds it for h_edit_R_p2p
            _, eq_heur = preprocessing(src, tar, is_global_edit=True)
            eq = {'words': (blended_word[1],), 'values': (1.25 if args.optimization_steps > 1 else 2.0,)}
            if eq_heur is not None:
                eq = {'words': eq['words'] + eq_heur['words'], 'values': eq['values'] + eq_heur['values']}
            controller = make_controller(prompts=[src, tar],
                                         is_replace_controller=len(src.split(' ')) == len(tar.split(' ')),
                                         cross_replace_steps=args.xa, self_replace_steps=args.sa,
                                         blend_word=((blended_word[0],), (blended_word[1],)), equilizer_params=eq,
                                         num_steps=after, tokenizer=pipe.tokenizer, device=pipe.device)
            register_attention_control(pipe, controller)
            cfgs = [args.cfg_src, max(args.cfg_src, args.orig_ratio * s), s]
            edited, _ = h_Edit_p2p_implicit(pipe, xT=wts[after], eta=1.0, prompts=[src, tar], cfg_scales=cfgs,
                                            prog_bar=False, zs=zs[:after], controller=controller,
                                            weight_reconstruction=args.weight_reconstruction,
                                            optimization_steps=args.optimization_steps, after_skip_steps=after,
                                            is_ddim_inversion=False)
            save(edited, path)
            n_edits += 1
        pipe.unet.set_attn_processor(dict(default_procs))
        del controller
        torch.cuda.empty_cache()                         # as main_demo.py does after every image
        el = time.time() - t_all
        print(f'[{k + 1}/{len(todo)}] face {e["face"]} {e["attribute"]} {e["direction"]}: '
              f'{len(missing)} strengths in {time.time() - t0:.0f}s; {el / max(n_edits, 1):.1f}s per edit, '
              f'about {(len(todo) - k - 1) * (time.time() - t0) / 3600:.1f} h left', flush=True)
    print(f'done: {n_edits} edits in {(time.time() - t_all) / 3600:.2f} h')


if __name__ == '__main__':
    main()
