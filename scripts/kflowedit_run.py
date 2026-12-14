"""FlowEdit (Kulikov, Kleiner, Huberman-Spiegelglas, Michaeli, "FlowEdit: Inversion-Free Text-Based Editing Using
Pre-Trained Flow Models", ICCV 2025; github.com/fallenshock/FlowEdit, MIT) as a baseline, on the faces
scripts/editing_curves.py exported. Not the same method as scripts/flowedit_run.py (Li et al.'s "FlowEdit",
yl4467/flow_edit, h-Edit on Stable Diffusion 1.4): this one is called FlowEdit-SD3 in the tables.

The method needs no inversion: it walks from the source image along the difference of the flow model's velocities
under the target and the source prompt (V_tar - V_src), each evaluated at a noisy copy of the source. This script
calls the official FlowEditSD3 (FlowEdit_utils.py) unchanged, with the official run_script.py's code around it
(model loading, the VAE encode with .mode(), the decode), on Stable Diffusion 3 medium, the paper's SD3 model.

It runs in an environment with diffusers / transformers / accelerate (the official README: torch, diffusers 0.30.x,
transformers, accelerate, sentencepiece, protobuf; FluxSpace's environment, diffusers 0.31.0, also works) and
imports nothing from this project but scripts/hedit_run.py's prompt table (plain python).

    1. export (this project's environment, once; 1024 = G's own output, the paper's image size):
       python -m scripts.editing_curves --checkpoint_dir <run> --step <step> \\
           --independent_attr_weights ./data/r50_celebahq_eval.pth --independent_attr_backbone r50 \\
           --face_set consensus --sample_offset 500 --num_samples 500 --max_faces_per_attr 100 \\
           --method images --images_export --images_size 1024 --images_dir ./output/kflowedit
    2. edit (resumable, finished images are skipped):
       python scripts/kflowedit_run.py --flowedit_dir ~/FlowEdit --images_dir ./output/kflowedit --save_recon
    3. score (this project's environment): scripts/editing_curves.py --method images with the same
       --face_set / --sample_offset / --num_samples / --max_faces_per_attr and --scales = 0 and the strengths run
       here (METHODS=kflowedit in scripts/run_heldout_curves.sh)

What is fixed, and why (every choice is written to <images_dir>/kflowedit_config.json; a second run with other
settings into the same folder is refused, so a curve never mixes settings):
  * model        stabilityai/stable-diffusion-3-medium-diffusers in float16, as run_script.py loads it, at 1024 x
                 1024 (the paper's images are 1024^2); negative prompt "" (run_script.py's)
  * method       the paper's SD3 setting (Sec. 6, SD3_exp.yaml): T = 50 steps, n_avg 1, n_min 0, source / target
                 classifier-free guidance 3.5 / 13.5, n_max 33
  * strength     --knob n_max (default): n_max swept over --strengths. The paper's own strength control (App. C):
                 the first T - n_max steps are skipped, "effectively shortening the edit path"; n_max = T walks the
                 whole path, the strongest edit. --knob tar_cfg: the target guidance swept at n_max 33 (the paper
                 sweeps 13.5 / 16.5 / 19.5, Table S1), a variant to report as such
  * prompts      scripts/hedit_run.py's PROMPTS (or --prompts_json): the same source / target caption pair per
                 attribute and direction as h-Edit and Li et al.'s FlowEdit ({s} = the face's subject noun)
  * randomness   run_script.py seeds once (42) for a whole run, so an image depends on what ran before it. Here
                 torch is seeded per face x attribute (--seed 42 plus a hash of both) right before each edit: an
                 image is the same whatever order or resume made it, and the strengths of one face differ only in
                 the knob
  * s0           --save_recon writes FlowEditSD3 with n_max 0 as strength 0: no edit step runs and it returns the
                 source latent, so s0 is the VAE encode / decode of the source, the method's floor
  * memory       the text encoders run once at start for every prompt the run needs (the same pipe.encode_prompt
                 FlowEditSD3 calls; FlowEditSD3 then reads those embeddings), and are freed. --offload t5 moves the
                 T5-XXL encoder (9.5 GB) to the GPU layer by layer while encoding, for a 12 GB card; the editing
                 then holds only the transformer and the VAE (about 5 GB). The images are the same in both modes

Output: <images_dir>/edits/<attribute>/s<strength>/<face>.png at the edit size (1024 x 1024); editing_curves
reads any size.
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hedit_run import PROMPTS, entry_seed, fmt   # noqa: E402  (plain python, no project imports)

PAPER = {'T_steps': 50, 'n_avg': 1, 'src_guidance_scale': 3.5, 'tar_guidance_scale': 13.5, 'n_min': 0, 'n_max': 33}
DEFAULT_STRENGTHS = {'n_max': [10, 15, 20, 25, 33, 40, 50], 'tar_cfg': [5.5, 7.5, 9.5, 13.5, 16.5, 19.5]}


def import_official(flowedit_dir):
    fe = os.path.abspath(os.path.expanduser(flowedit_dir))
    utils = os.path.join(fe, 'FlowEdit_utils.py')
    if not os.path.exists(utils) or 'def FlowEditSD3' not in open(utils).read():
        raise SystemExit(f'{fe} is not a clone of github.com/fallenshock/FlowEdit (no FlowEditSD3 in '
                         f'FlowEdit_utils.py)')
    sys.path.insert(0, fe)
    from FlowEdit_utils import FlowEditSD3
    try:
        commit = subprocess.run(['git', '-C', fe, 'rev-parse', '--short', 'HEAD'], capture_output=True,
                                text=True).stdout.strip() or 'unknown'
    except OSError:
        commit = 'unknown'
    return FlowEditSD3, commit


def load_pipe(model_id, prompts, device, offload):
    """run_script.py's StableDiffusion3Pipeline (float16). Every prompt is encoded here with the pipeline's own
    encode_prompt, called as FlowEditSD3 calls it; pipe.encode_prompt is then replaced by a lookup of those
    results and the text encoders are freed."""
    import torch
    from diffusers import StableDiffusion3Pipeline
    pipe = StableDiffusion3Pipeline.from_pretrained(model_id, torch_dtype=torch.float16)
    if offload == 't5':     # the CLIP encoders on the GPU, the T5 encoder (9.5 GB) moved in layer by layer
        from accelerate import cpu_offload
        pipe.text_encoder.to(device)
        pipe.text_encoder_2.to(device)
        cpu_offload(pipe.text_encoder_3, execution_device=torch.device(device))
    else:
        pipe = pipe.to(device)                      # run_script.py
    cache = {}
    with torch.no_grad():
        for p in sorted(set(prompts)):
            cache[p] = tuple(t.detach() for t in pipe.encode_prompt(
                prompt=p, prompt_2=None, prompt_3=None, negative_prompt='', do_classifier_free_guidance=True,
                device=device))
    for k in ('text_encoder', 'text_encoder_2', 'text_encoder_3'):
        setattr(pipe, k, None)
    gc.collect()
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    pipe.transformer.to(device)
    pipe.vae.to(device)

    def encode_prompt(prompt, prompt_2=None, prompt_3=None, negative_prompt=None, do_classifier_free_guidance=True,
                      device=None, **kw):
        if prompt_2 is not None or prompt_3 is not None or negative_prompt != '' or not do_classifier_free_guidance \
                or kw or prompt not in cache:
            raise RuntimeError('encode_prompt called otherwise than FlowEditSD3 calls it')
        return tuple(t.to(device) for t in cache[prompt])

    pipe.encode_prompt = encode_prompt
    pipe.set_progress_bar_config(disable=True)
    return pipe


def encode_source(pipe, path, device):
    """run_script.py: crop to a multiple of 16, preprocess, half, VAE encode (.mode()), shift and scale."""
    import torch
    from PIL import Image
    image = Image.open(path)
    image = image.crop((0, 0, image.width - image.width % 16, image.height - image.height % 16))
    image_src = pipe.image_processor.preprocess(image)
    image_src = image_src.to(device).half()
    with torch.autocast("cuda"), torch.inference_mode():
        x0_src_denorm = pipe.vae.encode(image_src).latent_dist.mode()
    x0_src = (x0_src_denorm - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
    return x0_src.to(device)


def decode(pipe, x0_tar):
    """run_script.py: unscale, unshift, VAE decode, postprocess."""
    import torch
    x0_tar_denorm = (x0_tar / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    with torch.autocast("cuda"), torch.inference_mode():
        image_tar = pipe.vae.decode(x0_tar_denorm, return_dict=False)[0]
    return pipe.image_processor.postprocess(image_tar)[0]


def save(img, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + '.part.png'      # written whole, then renamed: a stopped run leaves no half image
    img.save(tmp)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--flowedit_dir', required=True, help='the clone of github.com/fallenshock/FlowEdit')
    p.add_argument('--images_dir', default='./output/kflowedit', help='where editing_curves exported manifest.json')
    p.add_argument('--knob', choices=['n_max', 'tar_cfg'], default='n_max',
                   help='what --strengths set: n_max (the paper\'s strength control, default) or the target guidance')
    p.add_argument('--strengths', nargs='+', type=float, default=None,
                   help=f'the knob\'s values (default {DEFAULT_STRENGTHS["n_max"]} for n_max, '
                        f'{DEFAULT_STRENGTHS["tar_cfg"]} for tar_cfg)')
    p.add_argument('--size', type=int, default=1024, help='edit size; the sources must have it (see --resize_sources)')
    p.add_argument('--resize_sources', action='store_true',
                   help='resize sources of another size to --size (Lanczos; recorded in the config). Better: export '
                        'at the edit size (editing_curves --images_size 1024)')
    p.add_argument('--model_id', default='stabilityai/stable-diffusion-3-medium-diffusers')
    p.add_argument('--prompts_json', default=None, help='replace PROMPTS: {attr: {add|remove: [src, tar, blend]}}')
    p.add_argument('--attributes', nargs='+', default=None, help='only these attributes (names)')
    p.add_argument('--directions', nargs='+', choices=['add', 'remove'], default=None, help='only these directions')
    p.add_argument('--limit', type=int, default=None, help='only the first N manifest entries')
    p.add_argument('--per_attr', type=int, default=None, help='only the first N entries of each attribute')
    p.add_argument('--per_dir', type=int, default=None,
                   help='only the first N entries of each attribute x direction (a trial that sees add and remove)')
    p.add_argument('--save_recon', action='store_true', help='also write n_max 0 (no edit: VAE round trip) as s0')
    p.add_argument('--seed', type=int, default=42, help='run_script.py\'s seed, plus a hash of face and attribute')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--offload', choices=['none', 't5'], default='none',
                   help='none: the whole pipeline on the GPU while the prompts are encoded (about 16 GB); t5: the T5 '
                        'encoder moved to the GPU layer by layer while encoding (a 12 GB card). The edits hold the '
                        'transformer and VAE only (about 5 GB); the images are the same')
    args = p.parse_args()

    strengths = args.strengths or DEFAULT_STRENGTHS[args.knob]
    if any(s <= 0 for s in strengths):
        raise SystemExit('--strengths must be > 0 (strength 0 is --save_recon)')
    if args.knob == 'n_max' and any(s != int(s) or s > PAPER['T_steps'] for s in strengths):
        raise SystemExit(f'n_max strengths must be whole numbers <= T ({PAPER["T_steps"]})')
    if args.knob == 'tar_cfg' and any(s <= 1 for s in strengths):
        raise SystemExit('tar_cfg must be > 1 (FlowEditSD3 batches the guidance; at <= 1 it has no unconditional half)')
    man_path = os.path.join(args.images_dir, 'manifest.json')
    if not os.path.exists(man_path):
        raise SystemExit(f'no {man_path}: export the faces first (scripts/editing_curves.py --method images '
                         f'--images_export --images_size 1024)')
    man = json.load(open(man_path))
    src_size = man.get('source_size', 512)
    if src_size != args.size and not args.resize_sources:
        raise SystemExit(f'the sources are {src_size} x {src_size} and the edit size is {args.size}: export them at '
                         f'{args.size} (editing_curves --images_size {args.size}) or pass --resize_sources')
    prompts = PROMPTS
    if args.prompts_json:
        prompts = {a: {k: tuple(v) for k, v in dv.items()} for a, dv in json.load(open(args.prompts_json)).items()}
    entries = [e for e in man['entries'] if (args.attributes is None or e['attribute'] in args.attributes)
               and (args.directions is None or e['direction'] in args.directions)]
    for key, n in (('attribute', args.per_attr), (None, args.per_dir)):
        if n:
            seen, keep = {}, []
            for e in entries:
                k = e['attribute'] if key else (e['attribute'], e['direction'])
                if seen.get(k, 0) < n:
                    seen[k] = seen.get(k, 0) + 1
                    keep.append(e)
            entries = keep
    if args.limit:
        entries = entries[:args.limit]
    bad = sorted({e['attribute'] for e in entries} - set(prompts))
    if bad:
        raise SystemExit(f'no prompts for {bad}')
    if any('subject' not in e for e in entries):
        raise SystemExit(f'{man_path} has no subject per face (an older export): export the faces again')

    FlowEditSD3, commit = import_official(args.flowedit_dir)
    cfg = {'method': 'FlowEdit (Kulikov et al., ICCV 2025), official FlowEditSD3', 'flowedit_commit': commit,
           'model_id': args.model_id, 'dtype': 'fp16', 'size': args.size, 'source_size': src_size,
           'resize_sources': 'lanczos' if src_size != args.size else None, 'negative_prompt': '',
           'fixed': {k: v for k, v in PAPER.items() if k != {'n_max': 'n_max', 'tar_cfg': 'tar_guidance_scale'}[args.knob]},
           'knob': args.knob, 'prompts': {a: {k: list(v[:2]) for k, v in dv.items()} for a, dv in prompts.items()},
           'seed': args.seed, 'seeding': 'torch.manual_seed(seed + hash(face, attribute)) before each edit'}
    cfg_path = os.path.join(args.images_dir, 'kflowedit_config.json')
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path))
        diff = [k for k in cfg if old.get(k) != cfg[k]]
        if diff:
            raise SystemExit(f'{cfg_path} was written with other settings ({diff}): use another --images_dir, '
                             f'or delete the folder\'s edits/ and kflowedit_config.json to start over')
    else:
        json.dump(cfg, open(cfg_path, 'w'), indent=1)

    run_strengths = list(strengths) + ([0.0] if args.save_recon else [])
    todo = []
    for e in entries:
        out = {s: os.path.join(args.images_dir, 'edits', e['attribute'], f's{fmt(s)}', f'{e["face"]}.png')
               for s in run_strengths}
        missing = {s: f for s, f in out.items() if not os.path.exists(f)}
        if missing:
            todo.append((e, missing))
    print(f'{len(entries)} face x attribute entries, {len(todo)} with images still to make, '
          f'{args.knob} {[fmt(s) for s in strengths]}' + (' and s0' if args.save_recon else ''))
    if not todo:
        return

    import torch
    from PIL import Image
    device = args.device

    def pair(e):
        src, tar = prompts[e['attribute']][e['direction']][:2]
        return src.replace('{s}', e['subject']), tar.replace('{s}', e['subject'])

    t0 = time.time()
    need = {q for e, _ in todo for q in pair(e)}
    pipe = load_pipe(args.model_id, need, device, args.offload)
    scheduler = pipe.scheduler                      # run_script.py
    print(f'loaded in {time.time() - t0:.0f}s ({len(need)} prompts encoded, text encoders freed)', flush=True)
    if str(device).startswith('cuda'):
        free, total = torch.cuda.mem_get_info(torch.device(device))
        print(f'GPU memory after loading: {free / 2 ** 30:.1f} of {total / 2 ** 30:.1f} GiB free', flush=True)

    t_all, n_edits = time.time(), 0
    for k, (e, missing) in enumerate(todo):
        t0 = time.time()
        src_path = os.path.join(args.images_dir, 'sources', f'{e["face"]}.png')
        if src_size != args.size:
            tmp = os.path.join(args.images_dir, 'sources_resized', f'{args.size}', f'{e["face"]}.png')
            if not os.path.exists(tmp):
                save(Image.open(src_path).convert('RGB').resize((args.size, args.size), Image.LANCZOS), tmp)
            src_path = tmp
        x0_src = encode_source(pipe, src_path, device)
        src_prompt, tar_prompt = pair(e)
        for s in sorted(missing):
            hp = dict(PAPER)
            if s == 0.0:
                hp['n_max'] = 0
            elif args.knob == 'n_max':
                hp['n_max'] = int(s)
            else:
                hp['tar_guidance_scale'] = float(s)
            torch.manual_seed(entry_seed(args.seed, e['face'], e['attribute']))
            x0_tar = FlowEditSD3(pipe, scheduler, x0_src, src_prompt, tar_prompt, '', hp['T_steps'], hp['n_avg'],
                                 hp['src_guidance_scale'], hp['tar_guidance_scale'], hp['n_min'], hp['n_max'])
            save(decode(pipe, x0_tar), missing[s])
            n_edits += s != 0.0
        el = time.time() - t_all
        print(f'[{k + 1}/{len(todo)}] face {e["face"]} {e["attribute"]} {e["direction"]}: {len(missing)} images in '
              f'{time.time() - t0:.0f}s; about {(len(todo) - k - 1) * el / (k + 1) / 3600:.1f} h left', flush=True)
    print(f'done: {n_edits} edits in {(time.time() - t_all) / 3600:.2f} h')


if __name__ == '__main__':
    main()
