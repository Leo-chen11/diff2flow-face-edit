"""MagicFace (Wei, Varanka, Jiang, Khor, Zhao, "MagicFace: High-Fidelity Facial Expression Editing with Action-Unit
Control", IEEE TMM 2026, arXiv 2501.02260; github.com/weimengting/MagicFace) as a baseline for Smiling only: it edits
facial action units (AUs), so of the five attributes it can only do the expression. Its row is compared on the
Smiling faces alone, with every other method scored on the same faces (accuracy_ladder.py --attribute Smiling).

The official code is run unchanged, as its README prescribes for one's own images:
  1. utils/preprocess.py crop_one_image: InsightFace (antelopev2) detection, a square crop 1.5 x the face box,
     warped to 512 x 512
  2. utils/retrieve_bg.py make_bg_for_one_image: the background condition (BiSeNet parsing with the face masked
     out, plus the 3D-face-model contour drawn on it)
  3. inference.py: Stable Diffusion 1.5 with the ID UNet and the AU-conditioned denoising UNet, loaded and called
     exactly as there (prompt "A close up of a person.", UniPC, 50 steps, the pipeline's default AU guidance 1.5)
The edit comes back in the crop's frame; it is warped back into the source's frame with the inverse of the crop's
own transform and laid over the source (outside the crop window the source is kept). That paste-back is ours: the
faces are scored in the frame every other method edits in. The crop transform is recomputed with the official
functions and checked to reproduce the official crop pixel for pixel before it is inverted.

It runs in MagicFace's OWN environment (its README: python 3.10, torch 2.1.1 + cu118, requirements.txt, plus
numpy<2 and onnxruntime, see docs/magicface_baseline.md) and imports nothing from this project but
scripts/hedit_run.py's helpers (plain python).

    1. faces: the export the other image editors use (512 sources), e.g. a copy of output/flowedit's
       manifest.json and sources/ into --images_dir
    2. edit (resumable, finished images are skipped):
       python scripts/magicface_run.py --magicface_dir ~/MagicFace --images_dir ./output/magicface --save_recon
    3. score (this project's environment): METHODS=magicface in scripts/run_heldout_curves.sh (Smiling only)

What is fixed, and why (every choice is written to <images_dir>/magicface_config.json; a second run with other
settings into the same folder is refused):
  * the edit     a smile is AU6 + AU12 (cheek raiser + lip corner puller; the paper, Sec. IV-B: "AU6+AU12 is for
                 happiness"). The condition is the relative AU variation from the source (paper Eq. 2), so adding a
                 smile is +k on both and removing one is -k on both (the paper: "we can assign any real negative
                 value to this AU" to suppress it)
  * strength     k, swept over --strengths. The README: integers, "in the range of [-10, 10]"
  * randomness   inference.py seeds one generator with 424; here a generator is seeded with 424 plus a hash of
                 face and attribute before each edit: every strength of a face starts from the same noise
  * s0           --save_recon writes the same pipeline with all AU variations 0 (MagicFace regenerating the
                 face with no change requested) as strength 0: the method's floor

Output: <images_dir>/edits/Smiling/s<k>/<face>.png in the source's frame and size; the crop-frame images in
<images_dir>/magicface_raw/, the official crops and backgrounds in <images_dir>/magicface_prep/.
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hedit_run import entry_seed, fmt   # noqa: E402  (plain python, no project imports)

AU_INDEX = {'AU1': 0, 'AU2': 1, 'AU4': 2, 'AU5': 3, 'AU6': 4, 'AU9': 5,
            'AU12': 6, 'AU15': 7, 'AU17': 8, 'AU20': 9, 'AU25': 10, 'AU26': 11}   # inference.py's ind_dict
EDITS = {'Smiling': ['AU6', 'AU12']}
PROMPT = 'A close up of a person.'
NEEDED = ['inference.py', 'mgface/pipelines_mgface/pipeline_mgface.py', 'utils/preprocess.py', 'utils/retrieve_bg.py',
          'utils/79999_iter.pth', 'utils/third_party', 'utils/third_party_files',
          'utils/checkpoints/third_party/d3dfr_res50_nofc.pth', 'utils/checkpoints/third_party/BFM_model_front.mat']


def check_official(mf):
    missing = [f for f in NEEDED if not os.path.exists(os.path.join(mf, f))]
    if missing:
        raise SystemExit(f'{mf}: missing {missing}. Clone github.com/weimengting/MagicFace and download '
                         f'mengtingwei/magicface into it (docs/magicface_baseline.md)')
    try:
        commit = subprocess.run(['git', '-C', mf, 'rev-parse', '--short', 'HEAD'], capture_output=True,
                                text=True).stdout.strip() or 'unknown'
    except OSError:
        commit = 'unknown'
    return commit


def import_prep(mf):
    """The official preprocess.py and retrieve_bg.py, imported from utils/ with utils/ as the working directory (their
    model paths are relative to it). Importing them loads InsightFace, BiSeNet and the 3D face model."""
    import importlib
    cwd = os.getcwd()
    os.chdir(os.path.join(mf, 'utils'))
    sys.path.insert(0, os.path.join(mf, 'utils'))
    try:
        pre = importlib.import_module('preprocess')
        bg = importlib.import_module('retrieve_bg')
    finally:
        os.chdir(cwd)
    return pre, bg


def crop_transform(pre, path):
    """crop_one_image's transform, by its own code: the largest face (its sort key), get_bbox(crop_ratio 0.75),
    transformation_from_points to mean_box_lm4p_512."""
    import cv2
    import numpy as np
    from PIL import Image
    im = Image.open(path).convert('RGB')
    info = pre.app.get(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR))
    if len(info) < 1:
        return None
    info = sorted(info, key=lambda x: (x['bbox'][2] - x['bbox'][0]) * x['bbox'][3] - x['bbox'][1])[-1]
    box = pre.get_bbox(info['bbox'], crop_ratio=0.75)
    return pre.datasets_faceswap.transformation_from_points(box, pre.datasets_faceswap.mean_box_lm4p_512)


def prepare(pre, bgm, mf, src, crop_path, bg_path):
    """The official crop and background of one source, and the crop's transform (checked against the crop)."""
    import argparse as ap
    import cv2
    import numpy as np
    from PIL import Image
    cwd = os.getcwd()
    os.chdir(os.path.join(mf, 'utils'))
    try:
        if not os.path.exists(crop_path):
            try:
                pre.crop_one_image(ap.Namespace(img_path=src, save_path=crop_path))
            except AssertionError:          # the official "The input image must contain a face" assertion
                return None
        if not os.path.exists(bg_path):
            bgm.make_bg_for_one_image(ap.Namespace(img_path=crop_path, save_path=bg_path))
        M = crop_transform(pre, src)
    finally:
        os.chdir(cwd)
    if M is None or not os.path.exists(bg_path):
        return None
    mine = cv2.warpAffine(np.array(Image.open(src).convert('RGB')), M, (512, 512), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    if not np.array_equal(mine, np.array(Image.open(crop_path).convert('RGB'))):
        raise SystemExit(f'the recomputed crop transform does not reproduce the official crop of {src}')
    return M


def paste_back(edit, src_path, M):
    """The crop-frame edit warped into the source frame (inverse of the crop transform, bilinear) and laid over the
    source with the warped crop window as the (anti-aliased) mask."""
    import cv2
    import numpy as np
    from PIL import Image
    src = np.array(Image.open(src_path).convert('RGB')).astype(np.float32)
    h, w = src.shape[:2]
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    back = cv2.warpAffine(np.array(edit.convert('RGB')).astype(np.float32), M, (w, h), flags=flags,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = cv2.warpAffine(np.ones((512, 512), np.float32), M, (w, h), flags=flags, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=0)[..., None]
    out = mask * back + (1 - mask) * src
    return Image.fromarray(np.clip(np.round(out), 0, 255).astype(np.uint8))


def load_pipeline(base, weights, device):
    """inference.py's main(), up to the scheduler, unchanged (cache_dir './' as there: the working directory is the
    MagicFace clone)."""
    import torch
    from diffusers import AutoencoderKL, UniPCMultistepScheduler
    from transformers import CLIPTextModel, CLIPTokenizer
    from mgface.pipelines_mgface.pipeline_mgface import MgPipeline as MgPipelineInference
    from mgface.pipelines_mgface.unet_ID_2d_condition import UNetID2DConditionModel
    from mgface.pipelines_mgface.unet_deno_2d_condition import UNetDeno2DConditionModel
    vae = AutoencoderKL.from_pretrained(base, subfolder="vae", cache_dir='./').to(device)
    text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder", cache_dir='./').to(device)
    tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer", cache_dir='./')
    unet_ID = UNetID2DConditionModel.from_pretrained(weights, subfolder='ID_enc', use_safetensors=True,
                                                     low_cpu_mem_usage=False, ignore_mismatched_sizes=True,
                                                     cache_dir='./')
    unet_deno = UNetDeno2DConditionModel.from_pretrained(weights, subfolder='denoising_unet', use_safetensors=True,
                                                         low_cpu_mem_usage=False, ignore_mismatched_sizes=True,
                                                         cache_dir='./')
    for m in (unet_deno, unet_ID, vae, text_encoder):
        m.requires_grad_(False)
    pipeline = MgPipelineInference.from_pretrained(base, vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
                                                   unet_ID=unet_ID, unet_deno=unet_deno, safety_checker=None,
                                                   revision=None, variant=None, torch_dtype=torch.float16).to(device)
    pipeline.scheduler = UniPCMultistepScheduler.from_config(pipeline.scheduler.config)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline, text_encoder, tokenizer


def edit_one(pipeline, prompt_embeds, crop_path, bg_path, au, steps, seed, device):
    """inference.py's make_data and pipeline call, for one AU variation vector."""
    import numpy as np
    import torch
    import torchvision.transforms as transforms
    from PIL import Image
    transform = transforms.ToTensor()
    source = transform(Image.open(crop_path)).unsqueeze(0)
    bg = transform(Image.open(bg_path)).unsqueeze(0)
    generator = torch.Generator(device=device).manual_seed(seed)
    tor_exp = torch.from_numpy(np.asarray(au, dtype=np.float64)).unsqueeze(0)
    return pipeline(prompt_embeds=prompt_embeds, source=source, bg=bg, au=tor_exp, num_inference_steps=steps,
                    generator=generator).images[0]


def save(img, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + '.part.png'      # written whole, then renamed: a stopped run leaves no half image
    img.save(tmp)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--magicface_dir', required=True, help='the clone of github.com/weimengting/MagicFace, with the '
                                                          'mengtingwei/magicface files downloaded into it')
    p.add_argument('--images_dir', default='./output/magicface', help='manifest.json + sources/ (512 x 512)')
    p.add_argument('--strengths', nargs='+', type=int, default=[1, 2, 3, 4, 5, 6, 8, 10],
                   help='AU variation k (+k adds the smile, -k removes it; README: integers within [-10, 10])')
    p.add_argument('--aus', nargs='+', default=EDITS['Smiling'], choices=list(AU_INDEX),
                   help='the AUs set to +-k (default AU6 AU12, the paper\'s happiness)')
    p.add_argument('--base_model', default='sd-legacy/stable-diffusion-v1-5', help='inference.py\'s default')
    p.add_argument('--weights', default='mengtingwei/magicface',
                   help='ID_enc/ and denoising_unet/: inference.py\'s default (the Hugging Face repo) or a local copy')
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--seed', type=int, default=424, help='inference.py\'s seed, plus a hash of face and attribute')
    p.add_argument('--directions', nargs='+', choices=['add', 'remove'], default=None, help='only these directions')
    p.add_argument('--limit', type=int, default=None, help='only the first N Smiling entries')
    p.add_argument('--per_dir', type=int, default=None, help='only the first N entries of each direction')
    p.add_argument('--save_recon', action='store_true', help='also write all-zero AU variation as strength 0')
    p.add_argument('--det_size', type=int, default=640,
                   help='InsightFace detection size of both preprocessing steps (official: 640). At 640 the detector '
                        'scores the large faces of FFHQ-aligned 512 images below its 0.5 threshold for most faces; a '
                        'smaller size shows it the face smaller. The boxes and landmarks it returns stay in image '
                        'coordinates, so nothing else changes')
    p.add_argument('--prep_only', action='store_true', help='only the official preprocessing of every face (a check)')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()

    if any(s <= 0 for s in args.strengths):
        raise SystemExit('--strengths are k > 0 (the sign comes from the direction; 0 is --save_recon)')
    for k in ('base_model', 'weights'):      # a local path stays valid after the move into the clone below
        v = os.path.expanduser(getattr(args, k))
        if os.path.exists(v):
            setattr(args, k, os.path.abspath(v))
    images_dir = os.path.abspath(args.images_dir)
    mf = os.path.abspath(os.path.expanduser(args.magicface_dir))
    man_path = os.path.join(images_dir, 'manifest.json')
    if not os.path.exists(man_path):
        raise SystemExit(f'no {man_path}: copy an export of the faces there (manifest.json and sources/)')
    man = json.load(open(man_path))
    entries = [e for e in man['entries'] if e['attribute'] in EDITS
               and (args.directions is None or e['direction'] in args.directions)]
    if args.per_dir:
        seen, keep = {}, []
        for e in entries:
            if seen.get(e['direction'], 0) < args.per_dir:
                seen[e['direction']] = seen.get(e['direction'], 0) + 1
                keep.append(e)
        entries = keep
    if args.limit:
        entries = entries[:args.limit]
    commit = check_official(mf)

    cfg = {'method': 'MagicFace (official inference.py, preprocess.py, retrieve_bg.py), pasted back into the '
                     'source frame', 'magicface_commit': commit, 'base_model': args.base_model,
           'weights': args.weights, 'steps': args.steps, 'prompt': PROMPT, 'au_guidance': 'pipeline default (1.5)',
           'det_size': args.det_size, 'aus': list(args.aus), 'sign': {'add': 1, 'remove': -1}, 'source_size': man.get('source_size', 512),
           'seed': args.seed, 'seeding': 'a generator seeded with seed + hash(face, attribute) per edit'}
    cfg_path = os.path.join(images_dir, 'magicface_config.json')
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path))
        diff = [k for k in cfg if old.get(k) != cfg[k]]
        if diff:
            raise SystemExit(f'{cfg_path} was written with other settings ({diff}): use another --images_dir, '
                             f'or delete the folder\'s edits/ and magicface_config.json to start over')
    else:
        json.dump(cfg, open(cfg_path, 'w'), indent=1)

    run = list(args.strengths) + ([0] if args.save_recon else [])
    todo = []
    for e in entries:
        out = {s: os.path.join(images_dir, 'edits', e['attribute'], f's{fmt(s)}', f'{e["face"]}.png') for s in run}
        missing = {s: f for s, f in out.items() if not os.path.exists(f)}
        if missing:
            todo.append((e, missing))
    print(f'{len(entries)} Smiling entries, {len(todo)} with images still to make, AUs {args.aus} at '
          f'k {[fmt(s) for s in args.strengths]}' + (' and s0' if args.save_recon else ''), flush=True)
    if not todo:
        return

    # 1. the official preprocessing of every face still to edit
    t0 = time.time()
    pre, bgm = import_prep(mf)
    if args.det_size != 640:
        # both modules' InsightFace were prepared at import with det_size (640, 640), and a second prepare() is
        # ignored by the detector ("det_size is already set"): set the size its detect() reads
        for m in (pre, bgm):
            m.app.det_model.input_size = (args.det_size, args.det_size)
            m.app.det_size = (args.det_size, args.det_size)
    prep = os.path.join(images_dir, 'magicface_prep')
    os.makedirs(prep, exist_ok=True)
    M, failed = {}, []
    for e, _ in todo:
        f = str(e['face'])
        if f in M:
            continue
        m = prepare(pre, bgm, mf, os.path.join(images_dir, 'sources', f'{f}.png'),
                    os.path.join(prep, f'{f}_crop.png'), os.path.join(prep, f'{f}_bg.png'))
        if m is None:
            failed.append(f)
            print(f'  no face found by the official preprocessing in {f}.png', flush=True)
        M[f] = m
    print(f'preprocessed {len(M)} faces in {time.time() - t0:.0f}s: {len(failed)} without a face', flush=True)
    if failed:
        json.dump(failed, open(os.path.join(images_dir, 'magicface_no_face.json'), 'w'))
        raise SystemExit(f'the official preprocessing found no face in {len(failed)} of {len(M)} sources '
                         f'({failed[:20]}{" ..." if len(failed) > 20 else ""}); listed in magicface_no_face.json. '
                         f'No face is silently dropped: see docs/magicface_baseline.md')
    if args.prep_only:
        return
    del pre, bgm

    # 2. the edits (the working directory is the clone, as for inference.py)
    sys.path.insert(0, mf)
    os.chdir(mf)
    import torch
    t0 = time.time()
    pipeline, text_encoder, tokenizer = load_pipeline(args.base_model, args.weights, args.device)
    ids = tokenizer([PROMPT], max_length=tokenizer.model_max_length, padding="max_length", truncation=True,
                    return_tensors="pt").input_ids
    prompt_embeds = text_encoder(ids.to(args.device))[0]
    print(f'loaded in {time.time() - t0:.0f}s', flush=True)

    t_all, n = time.time(), 0
    for k, (e, missing) in enumerate(todo):
        t0 = time.time()
        f = str(e['face'])
        crop, bg = os.path.join(prep, f'{f}_crop.png'), os.path.join(prep, f'{f}_bg.png')
        sign = 1 if e['direction'] == 'add' else -1
        for s in sorted(missing):
            au = [0.0] * 12
            for a in args.aus:
                au[AU_INDEX[a]] = float(sign * s)
            with torch.no_grad():
                raw = edit_one(pipeline, prompt_embeds, crop, bg, au, args.steps,
                               entry_seed(args.seed, e['face'], e['attribute']), args.device)
            save(raw, os.path.join(images_dir, 'magicface_raw', e['attribute'], f's{fmt(s)}', f'{f}.png'))
            save(paste_back(raw, os.path.join(images_dir, 'sources', f'{f}.png'), M[f]), missing[s])
            n += s != 0
        el = time.time() - t_all
        print(f'[{k + 1}/{len(todo)}] face {f} {e["direction"]}: {len(missing)} images in {time.time() - t0:.0f}s; '
              f'about {(len(todo) - k - 1) * el / (k + 1) / 60:.0f} min left', flush=True)
    print(f'done: {n} edits in {(time.time() - t_all) / 3600:.2f} h', flush=True)


if __name__ == '__main__':
    main()
