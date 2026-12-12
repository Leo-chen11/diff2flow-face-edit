"""FluxSpace (Dalva, Venkatesh, Yanardag, "FluxSpace: Disentangled Semantic Editing in Rectified Flow Models",
CVPR 2025; github.com/gemlab-vt/FluxSpace, MIT) as a baseline, on the faces scripts/editing_curves.py exported.

The released code edits images FLUX GENERATES (GenerationPipelineSemantic starts from a seed); it has no path for a
real image. The paper edits real images (Sec. 5.3, Fig. 5; supplementary Table 2) by plugging FluxSpace into
RF-Inversion (Rout et al., ICLR 2025): RF-Inversion's controlled forward ODE gives the structured noise, and its
controlled reverse ODE runs with FluxSpace's edit in place of RF-Inversion's prompt edit. That combination was not
released, so it is built here from the two public implementations, neither changed:
  * FluxSpace: the official flux_blocks.TransformerBlock / SingleTransformerBlock (installed with the official
    register_transformer_blocks) and, step for step, the official denoising loop's edit inputs: the coarse
    (pooled CLIP) mix computed once, then each step the edit / null context through context_embedder, the edit
    time embedding (get_temb_for_projections) and the joint_attention_kwargs the blocks read
  * RF-Inversion: the paper releases pseudo-code only (its Algorithms 1 and 2 and App. C's hyperparameters), and
    FluxSpace's supplementary (C.1) re-implemented it in diffusers without releasing that either. The public
    diffusers implementation is the community pipeline examples/community/pipeline_flux_rf_inversion.py (the
    Hugging Face team's, "modeled after RF Inversion"; its algorithm unchanged since it was added): invert() =
    Algorithm 1 and the do_rf_inversion branch of __call__ = Algorithm 2, taken statement for statement, including
    its reading of the pseudo-code's time arguments and noise schedule
Checks (docs/fluxspace_baseline.md section 1): with the edit off, an image here equals the community pipeline's
pixel for pixel; with RF-Inversion's controller off, an edit here equals the official FluxSpace pipeline's (its
Euler step written as RF-Inversion writes it); and an edit here equals the community pipeline run with the official
FluxSpace blocks and per-step inputs injected into it.

This script runs in FluxSpace's OWN environment (its requirements.txt: diffusers 0.31.0, transformers 4.45.2,
python 3.12, a CUDA build of torch) and imports nothing from this project but scripts/hedit_run.py's prompt table
(plain python).

    1. export (this project's environment, once):
       python -m scripts.editing_curves --checkpoint_dir <run> --step <step> \\
           --independent_attr_weights ./data/r50_celebahq_eval.pth --independent_attr_backbone r50 \\
           --face_set consensus --sample_offset 500 --num_samples 500 --max_faces_per_attr 100 \\
           --method images --images_export --images_dir ./output/fluxspace
    2. edit (the fluxspace environment; resumable, finished images are skipped):
       python scripts/fluxspace_run.py --fluxspace_dir ~/FluxSpace --images_dir ./output/fluxspace --save_recon
    3. score (this project's environment): scripts/editing_curves.py --method images with the same
       --face_set / --sample_offset / --num_samples / --max_faces_per_attr and --scales = the strengths run here

What is fixed, and why (every choice is written to <images_dir>/fluxspace_config.json; a second run with other
settings into the same folder is refused, so a curve never mixes settings):
  * model        FLUX.1-dev, bfloat16 (both papers), 30 steps for the inversion and the edit (FluxSpace's setting,
                 which its supplementary also used for RF-Inversion), FLUX guidance 3.5 when editing (both
                 papers), max_sequence_length 512 (the default of both pipelines), at the sources' 512 x 512
  * inversion    RF-Inversion Algorithm 1 as the community invert(): empty prompt, guidance 0, gamma 0.5 (the
                 paper's fixed value, App. C.1); the VAE sample and the target noise y1 are drawn after seeding
                 once per face x attribute, so every strength of a face starts from the same structured noise
  * controller   RF-Inversion's eta schedule (start step s, stop step tau, strength eta), per attribute from
                 RF-Inversion's App. C Table 4: Male = "gender editing" (0, 8, 1.0), Young = "age editing" (0, 5,
                 1.0), Eyeglasses = "adding glasses" (6, 25, 0.7); Smiling = the age setting, as FluxSpace's
                 supplementary (C.1) ran RF-Inversion's smile edit; Bangs has no published setting and takes the
                 glasses one (a local addition on the face), our choice. FluxSpace used "identical hyperparameters
                 for the inversion task" as RF-Inversion (Fig. 5), so these are its real-image settings too
  * edit         FluxSpace's per-attribute settings where the paper gives them (supplementary C.2): Eyeglasses
                 lambda_coarse 0.8, tau_m 0.5, start step 3, edit prompt "eyeglasses"; Smiling 0.5, 0.5, 5,
                 "smiling". The others take the paper's defaults (Sec. 5.1: lambda_coarse 0.5, tau_m 0.5) and start
                 step 3 (the eyeglasses value; for Male / Young it is moot, the controller holds the first 8 / 5
                 steps to the input with eta 1 and the model's output is not used there)
  * strength     lambda_fine, the paper's "linearly adjustable" edit scale (Eq. 5), swept over --strengths. The
                 edit prompt names the target state where it is a thing to add (eyeglasses, bangs, smiling, man /
                 woman, young / old); removing eyeglasses, bangs or a smile is the same prompt at -lambda_fine, as
                 the official demo.ipynb removes a smile ("smiling" at -5, lambda_coarse kept at +0.5;
                 --remove_coarse to change that). Out of <images_dir>/edits/<attr>/s<|lambda_fine|>/
  * prompts      the base prompt c is the source caption of scripts/hedit_run.py's PROMPTS (the face's subject
                 noun from the manifest), the same caption h-Edit and FlowEdit are given; it is also the prompt of
                 RF-Inversion's reverse pass
  * s0           --save_recon writes the same pipeline with no edit (inversion, controller, base prompt) as
                 strength 0: the method's floor, what it changes before editing

Output: <images_dir>/edits/<attribute>/s<strength>/<face>.png (512 x 512), the layout editing_curves reads.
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


# attribute -> {direction: [edit prompt, sign of lambda_fine]} and the attribute's FluxSpace / RF-Inversion settings
EDITS = {
    'Eyeglasses': {'add': ['eyeglasses', 1], 'remove': ['eyeglasses', -1],
                   'coarse': 0.8, 'tau_m': 0.5, 'start': 3, 'eta': [6, 25, 0.7]},
    'Smiling': {'add': ['smiling', 1], 'remove': ['smiling', -1],
                'coarse': 0.5, 'tau_m': 0.5, 'start': 5, 'eta': [0, 5, 1.0]},
    'Young': {'add': ['young', 1], 'remove': ['old', 1],
              'coarse': 0.5, 'tau_m': 0.5, 'start': 3, 'eta': [0, 5, 1.0]},
    'Male': {'add': ['man', 1], 'remove': ['woman', 1],
             'coarse': 0.5, 'tau_m': 0.5, 'start': 3, 'eta': [0, 8, 1.0]},
    'Bangs': {'add': ['bangs', 1], 'remove': ['bangs', -1],
              'coarse': 0.5, 'tau_m': 0.5, 'start': 3, 'eta': [6, 25, 0.7]},
}

NO_EDIT = 10 ** 9      # an edit window that never opens: the FluxSpace blocks run their plain FLUX forward


def import_official(fluxspace_dir):
    fs = os.path.abspath(os.path.expanduser(fluxspace_dir))
    for f in ('flux_semantic_pipeline.py', 'flux_blocks.py', 'utils.py'):
        if not os.path.exists(os.path.join(fs, f)):
            raise SystemExit(f'{fs} is not a clone of github.com/gemlab-vt/FluxSpace (no {f})')
    sys.path.insert(0, fs)
    import flux_semantic_pipeline
    try:
        commit = subprocess.run(['git', '-C', fs, 'rev-parse', '--short', 'HEAD'], capture_output=True,
                                text=True).stdout.strip() or 'unknown'
    except OSError:
        commit = 'unknown'
    return flux_semantic_pipeline, commit


def encode_prompts(fsp, model_id, prompts, dtype, device, max_sequence_length, offload='none'):
    """The official GenerationPipelineSemantic.encode_prompt for every prompt the run needs, before the transformer
    is loaded (the T5 encoder and the transformer never share the GPU), then the text encoders are freed. With
    --offload sequential the T5 encoder (9.5 GB in bf16) is offloaded the same way, layer by layer, so a 12 GB card
    never holds it whole: the same GPU kernels, the same embeddings."""
    import torch
    pipe = fsp.GenerationPipelineSemantic.from_pretrained(model_id, transformer=None, vae=None, torch_dtype=dtype)
    pipe.text_encoder.to(device)
    if offload == 'sequential':
        from accelerate import cpu_offload
        cpu_offload(pipe.text_encoder_2, execution_device=torch.device(device))
    else:
        pipe.text_encoder_2.to(device)
    out = {}
    with torch.no_grad():
        for p in sorted(set(prompts)):
            out[p] = pipe.encode_prompt(prompt=p, prompt_2=p, device=device, max_sequence_length=max_sequence_length)
    del pipe
    gc.collect()
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    return out


def load_editor(fsp, model_id, dtype, device, offload):
    """The official pipeline class holding the transformer (official FluxSpace blocks registered), VAE and
    scheduler; the text encoders are not loaded (encode_prompts ran before)."""
    import torch
    from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, FluxTransformer2DModel
    tr = FluxTransformer2DModel.from_pretrained(model_id, subfolder='transformer', torch_dtype=dtype)
    vae = AutoencoderKL.from_pretrained(model_id, subfolder='vae', torch_dtype=dtype)
    sch = FlowMatchEulerDiscreteScheduler.from_pretrained(model_id, subfolder='scheduler')
    pipe = fsp.GenerationPipelineSemantic(scheduler=sch, vae=vae, text_encoder=None, tokenizer=None,
                                          text_encoder_2=None, tokenizer_2=None, transformer=tr)
    pipe.register_transformer_blocks()
    pipe.vae.to(device)
    if offload == 'sequential':      # GPUs under ~24 GB: every layer's weights are moved in when it runs (slow)
        from accelerate import cpu_offload
        cpu_offload(pipe.transformer, execution_device=torch.device(device))
    elif offload == 'none':
        pipe.transformer.to(device)
    # 'swap': the transformer stays on the CPU here; main() moves it in for the transformer work of an entry and out
    # for the VAE work
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _timesteps(fsp, pipe, steps, size, device):
    """The community pipeline's schedule: FLUX's shifted sigmas for this size, then get_timesteps(strength=1)."""
    import numpy as np
    sigmas = np.linspace(1.0, 1 / steps, steps)
    image_seq_len = (int(size) // pipe.vae_scale_factor // 2) * (int(size) // pipe.vae_scale_factor // 2)
    cfg = pipe.scheduler.config
    mu = fsp.calculate_shift(image_seq_len, cfg.get('base_image_seq_len', 256), cfg.get('max_image_seq_len', 4096),
                             cfg.get('base_shift', 0.5), cfg.get('max_shift', 1.15))
    timesteps, steps = fsp.retrieve_timesteps(pipe.scheduler, steps, device, None, sigmas, mu=mu)
    # get_timesteps(num_inference_steps, strength=1.0): t_start = 0
    timesteps, sigmas = pipe.scheduler.timesteps[0:], pipe.scheduler.sigmas[0:]
    pipe.scheduler.set_begin_index(0)
    return timesteps, sigmas


def _plain_kwargs(i):
    return {'current_timestep_idx': i, 'start_timestep_idx': NO_EDIT, 'stop_timestep_idx': NO_EDIT}


def encode_source(pipe, image, size, dtype, device):
    """The community pipeline's encode_image + prepare_latents_inversion: packed image latents y_0 (one VAE sample
    from the global RNG, as there) and the latent image ids."""
    import torch
    with torch.no_grad():
        img = pipe.image_processor.preprocess(image=image, height=size, width=size, resize_mode='default',
                                              crops_coords=None)
        img = img.to(dtype)
        x0 = pipe.vae.encode(img.to(device)).latent_dist.sample()
        x0 = (x0 - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
        x0 = x0.to(dtype)
        h = int(size) // pipe.vae_scale_factor
        nc = pipe.transformer.config.in_channels // 4
        image_latents = pipe.pack_latents(x0, 1, nc, h, h)
        latent_image_ids = pipe.prepare_latent_image_ids(1, h // 2, h // 2, device, dtype)
    return image_latents, latent_image_ids


def invert(fsp, pipe, image_latents, latent_image_ids, emb_null, size, steps, gamma, device):
    """RF-Inversion Algorithm 1 (controlled forward ODE), as the community pipeline's invert() with source_prompt
    "" and source_guidance_scale 0 (the target noise y1 from the global RNG, as there). Returns the structured
    noise Y_1."""
    import torch
    with torch.no_grad():
        _, sigmas = _timesteps(fsp, pipe, steps, size, device)
        prompt_embeds, pooled_prompt_embeds, text_ids = emb_null
        guidance = torch.full([1], 0.0, device=device, dtype=torch.float32) \
            if pipe.transformer.config.guidance_embeds else None
        Y_t = image_latents
        y_1 = torch.randn_like(Y_t)
        N = len(sigmas)
        for i in range(N - 1):
            t_i = torch.tensor(i / (N), dtype=Y_t.dtype, device=device)
            timestep = t_i.detach().clone().repeat(1)
            u_t_i = pipe.transformer(hidden_states=Y_t, timestep=timestep, guidance=guidance,
                                     pooled_projections=pooled_prompt_embeds, encoder_hidden_states=prompt_embeds,
                                     txt_ids=text_ids, img_ids=latent_image_ids,
                                     joint_attention_kwargs=_plain_kwargs(i), return_dict=False)[0]
            u_t_i_cond = (y_1 - Y_t) / (1 - t_i)
            u_hat_t_i = u_t_i + gamma * (u_t_i_cond - u_t_i)
            Y_t = Y_t + u_hat_t_i * (sigmas[i] - sigmas[i + 1])
    return Y_t


def edit(fsp, pipe, inverted, image_latents, latent_image_ids, emb_base, size, steps, guidance_scale, eta_sched,
         device, emb_edit=None, emb_null=None, fine=0.0, coarse=0.0, tau_m=0.5, start=0, stop=None):
    """RF-Inversion Algorithm 2 (controlled reverse ODE, the community pipeline's do_rf_inversion branch) with the
    official FluxSpace edit: its coarse pooled-embedding mix and, every step, the inputs its blocks read, set as
    GenerationPipelineSemantic.__call__ sets them. emb_edit None = no edit (the blocks' plain FLUX forward).
    eta_sched = (s, tau, eta) in steps. Returns the final packed latents."""
    import torch
    with torch.no_grad():
        prompt_embeds, pooled_prompt_embeds, text_ids = emb_base
        latents = inverted
        timesteps, sigmas = _timesteps(fsp, pipe, steps, size, device)
        guidance = torch.full([1], guidance_scale, device=device, dtype=torch.float32).expand(latents.shape[0]) \
            if pipe.transformer.config.guidance_embeds else None
        s_eta, tau_eta, eta = eta_sched
        if emb_edit is not None:
            edit_prompt_embeds, edit_pooled_prompt_embeds, _ = emb_edit
            neg_prompt_embeds, _, _ = emb_null
            jak = {'start_timestep_idx': start, 'stop_timestep_idx': steps if stop is None else stop,
                   'edit_content_scale': fine, 'attention_threshold': tau_m}
            # coarse editing (official, once before the loop)
            emb_product = torch.sum(edit_pooled_prompt_embeds * pooled_prompt_embeds, dim=1, keepdim=True)
            emb_norm_squared = torch.sum(pooled_prompt_embeds * pooled_prompt_embeds, dim=1, keepdim=True)
            emb_projection = (emb_product / (emb_norm_squared + 1e-10)) * pooled_prompt_embeds
            ortho_emb = edit_pooled_prompt_embeds - emb_projection
            assert abs(coarse) >= 0 and abs(coarse) <= 1
            edit_pooled_prompt_embeds = (1 - coarse) * pooled_prompt_embeds + coarse * (ortho_emb)
        y_0 = image_latents.clone()
        for i, t in enumerate(timesteps):
            t_i = 1 - t / 1000
            if emb_edit is not None:     # official GenerationPipelineSemantic.__call__ loop body
                jak['edit_prompt_embeds'] = pipe.transformer.context_embedder(edit_prompt_embeds)
                jak['neg_prompt_embeds'] = pipe.transformer.context_embedder(neg_prompt_embeds)
                timestep = t.expand(latents.shape[0]).to(latents.dtype)
                jak['current_timestep_idx'] = i
                jak['temb_edit'] = pipe.get_temb_for_projections(timestep, pooled_projections=edit_pooled_prompt_embeds,
                                                                 guidance=guidance * 1000)
                kw = jak
            else:
                timestep = t.expand(latents.shape[0]).to(latents.dtype)
                kw = _plain_kwargs(i)
            noise_pred = pipe.transformer(hidden_states=latents, timestep=timestep / 1000, guidance=guidance,
                                          pooled_projections=pooled_prompt_embeds,
                                          encoder_hidden_states=prompt_embeds, txt_ids=text_ids,
                                          img_ids=latent_image_ids, joint_attention_kwargs=kw, return_dict=False)[0]
            # RF-Inversion controlled reverse ODE (community pipeline, do_rf_inversion branch)
            v_t = -noise_pred
            v_t_cond = (y_0 - latents) / (1 - t_i)
            eta_t = eta if s_eta <= i < tau_eta else 0.0
            v_hat_t = v_t + eta_t * (v_t_cond - v_t)
            latents = latents + v_hat_t * (sigmas[i] - sigmas[i + 1])
    return latents


def decode(pipe, latents, size):
    import torch
    with torch.no_grad():
        latents = pipe.unpack_latents(latents, size, size, pipe.vae_scale_factor)
        latents = (latents / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
        image = pipe.vae.decode(latents, return_dict=False)[0]
        return pipe.image_processor.postprocess(image, output_type='pil')[0]


def save(img, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + '.part.png'      # written whole, then renamed: a stopped run leaves no half image
    img.save(tmp)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--fluxspace_dir', required=True, help='the clone of github.com/gemlab-vt/FluxSpace')
    p.add_argument('--images_dir', default='./output/fluxspace', help='where editing_curves exported manifest.json')
    p.add_argument('--strengths', nargs='+', type=float, default=[1.0, 2.0, 3.0, 5.0, 8.0, 12.0],
                   help='|lambda_fine| values (the paper uses 5 for eyeglasses, 8 for smile)')
    p.add_argument('--steps', type=int, default=30)
    p.add_argument('--guidance', type=float, default=3.5, help='FLUX guidance of the edit pass')
    p.add_argument('--gamma', type=float, default=0.5, help='RF-Inversion forward controller')
    p.add_argument('--size', type=int, default=512, help='edit resolution (the exported sources are 512)')
    p.add_argument('--max_sequence_length', type=int, default=512)
    p.add_argument('--model_id', default='black-forest-labs/FLUX.1-dev')
    p.add_argument('--dtype', choices=['bf16', 'fp32'], default='bf16')
    p.add_argument('--edits_json', default=None, help='replace EDITS (same layout) for a variant')
    p.add_argument('--prompts_json', default=None, help='replace PROMPTS: {attr: {add|remove: [src, tar, blend]}} '
                                                        '(only the source caption is used)')
    p.add_argument('--remove_coarse', choices=['keep', 'flip', 'zero'], default='keep',
                   help='lambda_coarse of a negative-lambda_fine removal: keep (the official demo), flip, or zero')
    p.add_argument('--attributes', nargs='+', default=None, help='only these attributes (names)')
    p.add_argument('--directions', nargs='+', choices=['add', 'remove'], default=None, help='only these directions')
    p.add_argument('--limit', type=int, default=None, help='only the first N manifest entries')
    p.add_argument('--per_attr', type=int, default=None, help='only the first N entries of each attribute')
    p.add_argument('--per_dir', type=int, default=None,
                   help='only the first N entries of each attribute x direction (a trial that sees add and remove)')
    p.add_argument('--save_recon', action='store_true', help='also write the edit-free pipeline as strength 0')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--offload', choices=['none', 'swap', 'sequential'], default='none',
                   help='none: transformer + VAE on the GPU (FLUX.1-dev bf16 needs a 24 GB card; the text encoders '
                        'run once at start and are freed); swap: as none, but the transformer goes to the CPU while '
                        'the VAE works (a 24 GB card that runs out of memory in the VAE; two copies per face, a few '
                        'seconds); sequential: layer-by-layer offload for smaller cards (very slow). The images are '
                        'the same in every mode')
    args = p.parse_args()

    if any(s <= 0 for s in args.strengths):
        raise SystemExit('--strengths are |lambda_fine| > 0 (strength 0 is --save_recon)')
    man_path = os.path.join(args.images_dir, 'manifest.json')
    if not os.path.exists(man_path):
        raise SystemExit(f'no {man_path}: export the faces first (scripts/editing_curves.py --method images '
                         f'--images_export)')
    man = json.load(open(man_path))
    prompts = PROMPTS
    if args.prompts_json:
        prompts = {a: {k: tuple(v) for k, v in dv.items()} for a, dv in json.load(open(args.prompts_json)).items()}
    edits = json.load(open(args.edits_json)) if args.edits_json else EDITS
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
    bad = sorted({e['attribute'] for e in entries} - (set(prompts) & set(edits)))
    if bad:
        raise SystemExit(f'no prompts / edit settings for {bad}')
    if any('subject' not in e for e in entries):
        raise SystemExit(f'{man_path} has no subject per face (an older export): export the faces again')
    for a, st in edits.items():
        if not -1 <= st['coarse'] <= 1:
            raise SystemExit(f'{a}: lambda_coarse must be in [-1, 1] (the official pipeline asserts it)')
        if not 0 <= st['eta'][0] <= st['eta'][1] <= args.steps:
            raise SystemExit(f'{a}: the eta schedule (s, tau) must satisfy 0 <= s <= tau <= steps')

    fsp, commit = import_official(args.fluxspace_dir)
    cfg = {'method': 'FluxSpace edit inside RF-Inversion (FluxSpace Sec. 5.3)', 'fluxspace_commit': commit,
           'model_id': args.model_id, 'dtype': args.dtype, 'size': args.size, 'steps': args.steps,
           'guidance': args.guidance, 'gamma': args.gamma, 'inversion_prompt': '', 'inversion_guidance': 0.0,
           'max_sequence_length': args.max_sequence_length, 'remove_coarse': args.remove_coarse,
           'edits': edits, 'captions': {a: {k: v[0] for k, v in dv.items()} for a, dv in prompts.items()},
           'seed': args.seed, 'seeding': 'once per face x attribute, before the inversion (VAE sample, y1)'}
    cfg_path = os.path.join(args.images_dir, 'fluxspace_config.json')
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path))
        diff = [k for k in cfg if old.get(k) != cfg[k]]
        if diff:
            raise SystemExit(f'{cfg_path} was written with other settings ({diff}): use another --images_dir, '
                             f'or delete the folder\'s edits/ and fluxspace_config.json to start over')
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
          f'|lambda_fine| {[fmt(s) for s in args.strengths]}')
    if not todo:
        return

    import torch
    from PIL import Image
    dtype = torch.bfloat16 if args.dtype == 'bf16' else torch.float32
    device = args.device

    def caption(e):
        return prompts[e['attribute']][e['direction']][0].replace('{s}', e['subject'])

    need = {''} | {caption(e) for e, _ in todo} | {edits[e['attribute']][e['direction']][0] for e, _ in todo}
    t0 = time.time()
    emb = encode_prompts(fsp, args.model_id, need, dtype, device, args.max_sequence_length, args.offload)
    pipe = load_editor(fsp, args.model_id, dtype, device, args.offload)
    print(f'loaded in {time.time() - t0:.0f}s ({len(need)} prompts encoded)', flush=True)

    on_gpu = str(device).startswith('cuda')
    if on_gpu:
        free, total = torch.cuda.mem_get_info(torch.device(device))
        print(f'GPU memory after loading: {free / 2 ** 30:.1f} of {total / 2 ** 30:.1f} GiB free', flush=True)

    def transformer_to(dev):            # --offload swap only: the transformer leaves the GPU for the VAE work
        if args.offload == 'swap':
            pipe.transformer.to(dev)
            if on_gpu:
                torch.cuda.empty_cache()

    t_all, n_edits = time.time(), 0
    for k, (e, missing) in enumerate(todo):
        st = edits[e['attribute']]
        concept, sign = st[e['direction']]
        coarse = st['coarse']
        if sign < 0:
            coarse = {'keep': coarse, 'flip': -coarse, 'zero': 0.0}[args.remove_coarse]
        t0 = time.time()
        torch.manual_seed(entry_seed(args.seed, e['face'], e['attribute']))
        src = Image.open(os.path.join(args.images_dir, 'sources', f'{e["face"]}.png')).convert('RGB')
        y0, ids = encode_source(pipe, src, args.size, dtype, device)
        transformer_to(device)
        inv = invert(fsp, pipe, y0, ids, emb[''], args.size, args.steps, args.gamma, device)
        lats = {}
        for s in sorted(missing):
            if s == 0.0:
                lats[s] = edit(fsp, pipe, inv, y0, ids, emb[caption(e)], args.size, args.steps, args.guidance,
                               st['eta'], device)
            else:
                lats[s] = edit(fsp, pipe, inv, y0, ids, emb[caption(e)], args.size, args.steps, args.guidance,
                               st['eta'], device, emb_edit=emb[concept], emb_null=emb[''], fine=sign * s,
                               coarse=coarse, tau_m=st['tau_m'], start=st['start'])
                n_edits += 1
        transformer_to('cpu')
        for s, lat in lats.items():          # decoded together: one transformer swap per entry with --offload swap
            save(decode(pipe, lat, args.size), missing[s])
        el = time.time() - t_all
        print(f'[{k + 1}/{len(todo)}] face {e["face"]} {e["attribute"]} {e["direction"]}: {len(missing)} images in '
              f'{time.time() - t0:.0f}s; {el / max(n_edits, 1):.1f}s per edit, '
              f'about {(len(todo) - k - 1) * (time.time() - t0) / 3600:.1f} h left', flush=True)
    print(f'done: {n_edits} edits in {(time.time() - t_all) / 3600:.2f} h')


if __name__ == '__main__':
    main()
