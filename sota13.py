"""Evaluate the 13-method FFHQ development panel from the repository root.

python sota13.py                  # file/manifest inventory, no GPU
python -u sota13.py --smoke       # eight candidates, selected Ours + SDFlow-5
python -u sota13.py --run         # all available methods, nonzero exit for partial results
SOTA13_OURS=legacy selects the original final256fix (130k). SOTA13_OUTPUT
locates the four image caches and the original run on a separate disk.
Use SOTA13_RUN to specify that run directly and SOTA13_BANK for relocated
bank metadata. Tables are always written under the local output directory.
For a separate test set use --offset N --calibration PATH_TO_DEV_RUN and
matching *_DIR manifests. The default off500 report is descriptive only.
"""

import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
P = Path
O = P("output")
B = O / "baselines"
EXTERNAL = P(os.getenv("SOTA13_OUTPUT", str(O))).expanduser()
PROFILE = os.getenv("SOTA13_OURS", "g1")
if PROFILE not in ("g1", "legacy"):
    raise SystemExit("SOTA13_OURS must be g1 or legacy")
LEGACY = PROFILE == "legacy"
OURS = "ours_nocr" if LEGACY else "g1"
OURS_STEP = 130000 if LEGACY else 100000
ORIGINAL = "multi_v1_min_2teach_seed1_bn_ctrl_wsd_from50k_long_abl_custom_s1_final256fix"


def selected_run():
    if not LEGACY:
        return P(os.getenv("G1", "output/SDFlow/g1_layer_gate")).expanduser()
    if os.getenv("SOTA13_RUN"):
        p = P(os.environ["SOTA13_RUN"]).expanduser()
        return p.parent if p.name == "save_models" else p
    candidates = [base / ORIGINAL for root in (EXTERNAL, O) for base in (root / "SDFlow", root)]
    for p in candidates:
        if (p / "config.json").is_file() and (p / "save_models" / "prior-0130000").is_file():
            return p
    return candidates[0]


RUN = selected_run()
SDF = P(os.getenv("SDF", "output/sdflow_original_5attr/save_models")).expanduser()
STEP = int(os.getenv("SDF_STEP", "17549"))
ATTR = {15: "Eyeglasses", 20: "Male", 39: "Young", 31: "Smiling", 5: "Bangs"}
ALL = list(ATTR)
LEVELS = [40, 50, 60, 70, 80, 90, 95]
SCALES = {
    OURS: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.95, 1, 1.25, 1.5, 2],
    "sdflow5": [-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 1, 1.5, 2, 3],
    "lt": [0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4],
    "gradctrl": [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 15, 18, 22, 26, 32],
    "idstyle_learnable": [0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4],
    "adatrans": [0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20],
    "deltaedit": [0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12],
    "plugen": [0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 6, 8],
    "styleflow": [0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5],
}
IMAGES = ["hedit", "flowedit", "latref", "magicface"]
MAIN = [
    "lt",
    "gradctrl",
    "idstyle_learnable",
    "adatrans",
    "deltaedit",
    "plugen",
    "styleflow",
    "sdflow5",
    OURS,
]
CROSS = ["sdflow5", OURS, "hedit", "flowedit"]
PANELS = {
    "A": (MAIN, ALL, 90),
    "B": (CROSS, ALL, 80),
    "S3": (CROSS + ["latref"], [20, 39, 31], 80),
    "S1": (CROSS + ["latref", "magicface"], [31], 80),
}
LABELS = dict(
    zip(
        MAIN + IMAGES,
        [
            "LT",
            "GradCtrl",
            "ID-Style",
            "AdaTrans",
            "DeltaEdit",
            "PluGeN",
            "StyleFlow",
            "SDFlow-5",
            "Ours (130k)" if LEGACY else "Ours (G1)",
            "h-Edit",
            "FlowEdit (Li)",
            "LatRef-Diff",
            "MagicFace",
        ],
    )
)
METRICS = ["Acc %", "ArcFace", "AP4 %", "RP %", "LPIPS", "BG-PSNR", "R18 %"]


def attrs(m):
    return {"latref": [20, 39, 31], "magicface": [31]}.get(m, ALL)


def folder(m):
    return P(os.getenv(m.upper() + "_DIR", str(EXTERNAL / m))).expanduser()


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def save(p, v):
    p.write_text(json.dumps(v, indent=2, allow_nan=False), encoding="utf-8")


def needed(files):
    missing = [str(p) for p in files if not p.is_file() or not p.stat().st_size]
    if missing:
        raise ValueError("missing " + ", ".join(missing))


def bank_path(config):
    if not LEGACY:
        return None
    raw = config.get("direction_bank_path")
    if not raw:
        raise ValueError("Expected a bank-trained final256fix run (missing direction_bank_path)")
    if os.getenv("SOTA13_BANK"):
        path = P(os.environ["SOTA13_BANK"]).expanduser()
    else:
        saved = P(raw.replace(chr(92), "/")).expanduser()
        paths = [saved, P("data") / saved.name, EXTERNAL.parent / "data" / saved.name]
        path = next((p for p in paths if p.is_file()), saved)
    needed([path])
    return str(path)


def shared():
    parts = ("prior", "conditioner", "direction_bank" if LEGACY else "attr_scales")
    needed(
        [
            RUN / "config.json",
            *[RUN / "save_models" / f"{k}-{OURS_STEP:07d}" for k in parts],
            *[
                P("data") / f
                for f in [
                    "r50_celebahq_eval.pth",
                    "r34_a40_age_256_classifier.pth",
                    "model_ir_se50.pth",
                    "celeba_attr_resnet18.pth",
                    "parsing_bisenet.pth",
                    "ffhq.txt",
                    "ffhq_e4e_latents.pth",
                    "ffhq_e4e_preds.pth",
                    "stylegan2-ffhq-config-f.pt",
                ]
            ],
        ]
    )
    c = read(RUN / "config.json")
    if c.get("attribute_index") != ALL:
        raise ValueError("Expected attribute order " + str(ALL))
    if LEGACY:
        if c.get("adaptive_layer_gate"):
            raise ValueError("Expected original final256fix without the G1 gate")
    elif not c.get("adaptive_layer_gate") or c.get("direction_bank_path"):
        raise ValueError("Expected G1 with gate and no bank")
    if not P("data/FFHQ").is_dir():
        raise ValueError("missing data/FFHQ")
    return bank_path(c)


def inventory(m, offset):
    if m in IMAGES:
        root = folder(m)
        man = read(root / "manifest.json")
        if (
            man.get("source") != "recon"
            or man.get("sample_offset") != offset
            or man.get("face_set") != "consensus"
            or man.get("direction_judge", "r50") != "r50"
        ):
            raise ValueError(f"{root}: need recon, consensus, R50, offset {offset}")
        requests = {}
        for g in attrs(m):
            ids = {}
            for e in man["entries"]:
                if e["attr_index"] == g and offset <= int(e["face"]) < offset + 500:
                    i = int(e["face"])
                    if i in ids or e["direction"] not in ("add", "remove"):
                        raise ValueError("bad manifest entry " + str(e))
                    ids[i] = e["direction"]
            a = ATTR[g]
            ids = dict(sorted(ids.items())[:100])
            if len(ids) != 100:
                raise ValueError(f"{root} {a}: {len(ids)}/100 requests")
            valid = []
            for p in (root / "edits" / a).glob("s*"):
                try:
                    s = float(p.name[1:])
                except ValueError:
                    continue
                if (
                    math.isfinite(s)
                    and p.name == f"s{s:g}"
                    and all((p / f"{i}.png").is_file() and (p / f"{i}.png").stat().st_size for i in ids)
                ):
                    valid.append(s)
            if not valid:
                raise ValueError(f"{root}/edits/{a}: no complete strength for 100 faces")
            requests[g] = (sorted(valid), ids)
        return requests
    if m == "sdflow5":
        needed([SDF / f"{k}-{STEP:07d}" for k in ["prior", "labeldist"]])
        config = SDF.parent / "config.json"
        order = read(config).get("attribute_index") if config.exists() else None
        if order is not None and order != ALL:
            raise ValueError(f"SDFlow-5 attribute order {order} != {ALL}")
        if order is None:
            print("NOTE SDFlow-5 order assumed from training recipe:", ALL)
    elif m in ("gradctrl", "idstyle_learnable", "plugen"):
        needed([B / m / "model.pth", B / m / "config.json"])
    elif m == "styleflow":
        needed([B / m / "styleflow.pth"])
    elif m == "deltaedit":
        needed([P("data/deltaedit") / f for f in ["net_face.pth", "fs3.npy"]])
    elif m in ("lt", "adatrans"):
        for g in ALL:
            opts = (
                [B / m / f"tnet_{g}.{s}" for s in ["pth", "pth.tar"]]
                if m == "lt"
                else [B / m / str(g) / s for s in ["model.pth", "save_models/model-latest"]]
            )
            if not any(p.is_file() and p.stat().st_size for p in opts):
                raise ValueError("missing " + str(opts[0]))
    return {g: (SCALES[m], {}) for g in ALL}


class TorchReplay:
    """Replay the sweep's actual Torch draws, including the CNF Hutchinson probes.

    The metrics pass skips most strengths. Seeding either the whole worker or
    each pass once therefore cannot reproduce the random stream. Record the
    small generator states without changing the sweep or storing images.
    """

    def __init__(self):
        self.states = {}

    def sync(self, final, device, key):
        import torch

        if not final:
            cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
            self.states[key] = (torch.get_rng_state(), cuda)
        else:
            cpu, cuda = self.states.pop(key)
            torch.set_rng_state(cpu)
            if cuda is not None:
                torch.cuda.set_rng_state(cuda, device)


def summarize_scores(rows, areas, requests):
    """Match editing_curves: region and background require >100 pixels each.

    Never drop a face from other metrics or convert numerical failures to missing data.
    """
    import numpy as np

    values = np.asarray(rows, dtype=np.float64)
    pixels = np.asarray(areas)
    n = len(requests)
    if not n or values.shape != (n, len(METRICS)) or pixels.shape != (n, 2):
        raise ValueError("incomplete score or mask data")
    if not np.isfinite(values).all() or not np.isfinite(pixels).all() or (pixels < 0).any():
        raise ValueError("non-finite scores or invalid mask area")
    means = values.mean(axis=0).tolist()
    skipped = []
    counts = [n] * len(METRICS)
    for col, area in zip((METRICS.index("RP %"), METRICS.index("BG-PSNR")), pixels.T):
        keep = area > 100
        counts[col] = int(keep.sum())
        if counts[col] < n:
            means[col] = float(values[keep, col].mean()) if keep.any() else None
            for j in np.flatnonzero(~keep):
                skipped.append([METRICS[col], requests[j][0], int(area[j])])
    return dict(metrics=means, valid_counts=counts, mask_exclusions=skipped)


def worker(opts, m, out):
    import lpips
    import numpy as np
    import torch
    import torchvision.transforms as T
    from common.face_parser import FaceParser
    from common.region_stat_loss import dilate_mask
    from scripts import editing_curves as D
    from scripts.comparison_table import build_inception, load_edit_images
    from scripts.editing_curves import (
        OfficialSDFlow,
        SDFlowDataset,
        apply_ode_args,
        edit_single_attribute,
        resize_for_judge,
    )
    from sota_tables import cross
    from tqdm import tqdm

    E = D.E
    random.seed(1)
    torch.manual_seed(1)
    np.random.seed(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    flags = [
        "--checkpoint_dir",
        str(RUN),
        "--step",
        str(OURS_STEP),
        "--eval_resize",
        "area",
        "--batch",
        str(opts.batch),
        "--independent_attr_weights",
        "data/r50_celebahq_eval.pth",
        "--independent_attr_backbone",
        "r50",
    ]
    if LEGACY:
        flags.extend(["--direction_bank_path", bank_path(read(RUN / "config.json"))])
    sys.argv = [sys.argv[0], *flags]
    args = E.apply_run_config(E.build_parser().parse_args(flags))
    E._RESIZE_MODE = "area"
    if args.attribute_index != ALL:
        raise ValueError("incorrect Ours attributes")
    args.sdflow_ckpt_dir, args.sdflow_step, args.sdflow_attrs = str(SDF), STEP, ALL
    args.sdflow_img_size, args.sdflow_backbone = 256, "auto"
    args.deltaedit_dir, args.deltaedit_threshold, args.deltaedit_removal, args.deltaedit_prompt = (
        "data/deltaedit",
        0.03,
        "auto",
        None,
    )
    args.plugen_mode = "set"
    args.plugen_dir, args.gradctrl_dir, args.lt_dir = map(str, (B / "plugen", B / "gradctrl", B / "lt"))
    args.adatrans_dir, args.idstyle_dir = str(B / "adatrans"), str(B / "idstyle_learnable")
    args.styleflow_ckpt = str(B / "styleflow/styleflow.pth")
    prior, conditioner, G, id_criterion, _, _, direction_bank = E.load_models(args)
    if LEGACY:
        if direction_bank is None or not (
            direction_bank.bank_mode == "prior"
            or (direction_bank.bank_mode == "anneal" and direction_bank.bank_mix == 0.0)
        ):
            raise ValueError("Expected final256fix with prior mode or zero annealed bank mix at 130k")
    elif direction_bank is not None:
        raise ValueError("unexpected direction bank")
    teacher = E.AttributeClassifier(backbone="r50")
    teacher.load_state_dict(E.load_network(args.independent_attr_weights))
    teacher.cuda().eval()
    judge = E.CelebAAttrClassifierJudge(args.celeba_attr_judge_weights, "cuda")
    arc = D.ArcFaceJudge("data/model_ir_se50.pth")
    parser = FaceParser(weights_path=args.face_parser_weights).cuda().eval()
    lp = lpips.LPIPS(net="alex").cuda().eval()
    inc = build_inception(True)
    if inc is None:
        raise RuntimeError("Need torchmetrics, torch-fidelity and Inception weights")
    kind = (
        "images"
        if m in IMAGES
        else {OURS: "model", "sdflow5": "sdflow", "idstyle_learnable": "idstyle"}.get(m, m)
    )
    inventory_data = inventory(m, opts.offset)
    attrs = list(inventory_data)
    sdf = (
        OfficialSDFlow(
            args.sdflow_ckpt_dir,
            args.sdflow_step,
            args.sdflow_attrs,
            img_size=args.sdflow_img_size,
            backbone=args.sdflow_backbone,
        )
        if kind == "sdflow"
        else None
    )
    if sdf is not None:
        apply_ode_args(sdf.flow, args, "SDFlow")
    # the retrained baselines, loaded as scripts/editing_curves.py does
    lt_nets, sflow, sflow_attrs = {}, None, []
    ada = None
    if kind == "adatrans":
        from scripts.editing_curves import load_adatrans

        ada = load_adatrans(args.adatrans_dir, attrs)
    ids, ids_attrs = None, []
    if kind == "idstyle":
        from models.idstyle import load_idstyle

        ids, ids_attrs = load_idstyle(args.idstyle_dir, attrs)
    de = None
    if kind == "deltaedit":
        from models.deltaedit import DeltaEdit, parse_prompt_overrides

        de = DeltaEdit(
            args.deltaedit_dir,
            attrs,
            threshold=args.deltaedit_threshold,
            removal=args.deltaedit_removal,
            prompts=parse_prompt_overrides(args.deltaedit_prompt),
        )
    pg, pg_attrs = None, []
    if kind == "plugen":
        from scripts.editing_curves import load_plugen

        pg, pg_attrs = load_plugen(args.plugen_dir, attrs)
    gc = None
    if kind == "gradctrl":
        from scripts.editing_curves import load_gradctrl

        gc = load_gradctrl(args.gradctrl_dir, attrs)
    if kind == "lt":
        from models.baselines import LatentTransformer

        for a in attrs:
            path = os.path.join(args.lt_dir, f"tnet_{a}.pth")
            if not os.path.exists(path) and os.path.exists(path + ".tar"):
                path += ".tar"  # the official release's name (same parameter names)
            if not os.path.exists(path):
                raise SystemExit(f"no {path}: run python -m scripts.train_baselines lt --out {args.lt_dir}")
            lt_nets[a] = LatentTransformer().cuda().eval()
            lt_nets[a].load_state_dict(torch.load(path, map_location="cpu"))
    if kind == "styleflow":
        from models.baselines import styleflow_cnf, styleflow_edit

        ck = torch.load(args.styleflow_ckpt, map_location="cpu")
        bad = [a for a in attrs if a not in ck["attrs"]]
        if bad:
            raise SystemExit(f"{args.styleflow_ckpt} was trained on {ck['attrs']}, not {bad}")
        sflow = styleflow_cnf(len(ck["attrs"])).cuda().eval()
        sflow.load_state_dict(ck["state_dict"])
        apply_ode_args(sflow, args, "StyleFlow")
        sflow_attrs = list(ck["attrs"])
        print(f"[StyleFlow] {args.styleflow_ckpt} step {ck['step']}, attributes {sflow_attrs}")

    def edit(
        kind,
        img,
        latent,
        src,
        attr_cond,
        id_cond,
        g,
        li,
        d,
        sc,
        sf_cond=None,
        pg_labels=None,
        de_feat=None,
        cr=None,
    ):
        if kind == "noedit":
            return src
        if kind == "sdflow":
            return sdf.edit(G, img, latent, g, d, sc, margin=cr)
        if kind == "adatrans":
            from models.adatrans import adatrans_edit

            new_lat = adatrans_edit(ada[g], latent, d, sc)  # fractional steps: a partial last step
            return G([new_lat], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        if kind == "idstyle":
            from models.idstyle import idstyle_edit

            new_lat = idstyle_edit(ids, latent, ids_attrs.index(g), d, sc)
            return G([new_lat], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        if kind == "deltaedit":
            return de.edit(G, latent, de_feat, g, d, sc)
        if kind == "plugen":
            from models.plugen import plugen_edit

            new_lat = plugen_edit(pg, latent, pg_attrs.index(g), d, sc, pg_labels, args.plugen_mode)
            return G([new_lat], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        if kind == "gradctrl":
            from models.gradctrl import gradctrl_edit

            new_lat = gradctrl_edit(latent=latent, direction=d, steps=sc, **gc[g])
            return G([new_lat], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        if kind == "lt":
            new_lat = lt_nets[g].edit(latent, d * sc)
            return G([new_lat], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        if kind == "styleflow":
            if cr is not None:
                from evaluation.evaluate_sdflow import consistent_source

                sf_cond = consistent_source(sf_cond, sflow_attrs.index(g), d, cr)
            new_lat = styleflow_edit(sflow, latent, sf_cond, sflow_attrs.index(g), d, sc, attr=g)
            return G([new_lat], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        sv = None
        if cr is not None:
            sv = torch.where(
                d > 0, attr_cond[:, li].clamp(max=0.5 - cr), attr_cond[:, li].clamp(min=0.5 + cr)
            )
        return edit_single_attribute(
            prior,
            conditioner,
            G,
            id_criterion,
            img,
            latent,
            attr_cond,
            id_cond,
            li,
            sc,
            direction_bank,
            attr_global_idx=g,
            bypass_glasses_direction_bank=args.bypass_glasses_direction_bank,
            composite=False,
            direction=d,
            src_value=sv,
            src_value_in_encoding=sv is not None,
        )

    tf = T.Compose([T.ToTensor(), T.Resize((args.img_size, args.img_size)), T.Normalize(mean=0.5, std=0.5)])
    ds = SDFlowDataset(
        index_file=args.index_file,
        image_root=args.image_root,
        latents_file=args.latent_file,
        preds_file=args.preds_file,
        train=False,
        transform=tf,
    )
    start = opts.offset
    size = (
        8
        if opts.smoke
        else (500 if kind != "images" else max(max(v[1]) for v in inventory_data.values()) - start + 1)
    )
    if len(ds) < start + size:
        raise ValueError("not enough held-out images")
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, range(start, start + size)),
        batch_size=opts.batch,
        shuffle=False,
        num_workers=0,
    )
    groups = ["B"] if kind == "images" else (["A", "B"] if m in CROSS else ["A"])
    records = defaultdict(list)
    seen_ids = defaultdict(list)
    replay = TorchReplay()

    def outside(s1, s2, classes, r):
        return 1 - dilate_mask(torch.maximum(D.class_mask(s1, classes), D.class_mask(s2, classes)), r)

    def ratio(mask, v):
        n = mask.sum((1, 2, 3))
        return (mask * v).sum((1, 2, 3)) / n.clamp(min=1), n

    @torch.no_grad()
    def sweep(final):
        seen = start
        counts = defaultdict(int)
        for img, latent, pred in tqdm(loader, desc=m + (" metrics" if final else " scales")):
            ids_batch = list(range(seen, seen + len(img)))
            seen += len(img)
            img, latent = img.cuda(), latent.cuda()
            batch_key = tuple(ids_batch)
            replay.sync(final, latent.device, batch_key)
            sf_cond = pg_labels = de_feat = id_cond = attr_cond = None
            if sflow is not None or pg is not None:
                p = pred.float().reshape(len(img), -1)[:, :40].cuda()
                if p.min() < 0 or p.max() > 1:
                    p = p.sigmoid()
                if pg is not None:
                    pg_labels = 2 * p[:, pg_attrs] - 1
                else:
                    sf_cond = p[:, sflow_attrs]
            if de is not None:
                de_feat = de.image_feature(img)
            if kind == "model":
                _, id_cond, attr_cond = conditioner.make_condition(img, latent, id_criterion)
            src = G([latent], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
            ref = resize_for_judge(src, (256, 256))
            sp = teacher(ref)[0].sigmoid()[:, :40]
            rp = judge.scores(ref)[:, :40]
            sid = arc.extract(ref)
            if final:
                seg = D.parse_seg(parser, ref)
                real = inc(
                    torch.cat(
                        [resize_for_judge(D.load_photo(ds, i, src.device), (256, 256)) for i in ids_batch]
                    )
                ).reshape(len(ref), 2048)
            for g in attrs:
                clear = lambda p: (p < D.CLEAR_LO) | (p > D.CLEAR_HI)
                valid = clear(sp[:, g]) & clear(rp[:, g]) & ((sp[:, g] > 0.5) == (rp[:, g] > 0.5))
                direction = torch.where(sp[:, g] > 0.5, -1.0, 1.0)
                batch = []
                for j in valid.nonzero().flatten().tolist():
                    rank = counts[g]
                    counts[g] += 1
                    if kind == "images" and rank >= 100:
                        continue
                    i = ids_batch[j]
                    sign = "add" if direction[j] > 0 else "remove"
                    if kind == "images" and inventory_data[g][1].get(i) != sign:
                        raise ValueError(f"wrong cached face or direction {m} {g} {i}")
                    batch.append((j, rank, i, sign))
                if not batch:
                    continue
                for group in groups:
                    subset = [v for v in batch if group == "A" or v[1] < 100]
                    if not subset:
                        continue
                    key = group + str(g)
                    requests = [[i, sign, str(ds.image_list[i])] for _, _, i, sign in subset]
                    if not final:
                        seen_ids[key].extend(requests)
                    else:
                        first = len(measured[key])
                        if requests != seen_ids[key][first : first + len(requests)]:
                            raise ValueError(f"{m} {key}: face IDs or directions changed near {ids_batch}")
                scales = inventory_data[g][0] if not opts.smoke else inventory_data[g][0][:2]
                if final:
                    scales = sorted(
                        {
                            result[group + str(g)]["scale"]
                            for group in groups
                            if group == "A" or batch[0][1] < 100
                        }
                    )
                for sc in scales:
                    replay.sync(final, latent.device, (batch_key, g, sc))
                    if kind == "images":
                        keep = torch.zeros_like(valid)
                        keep[[v[0] for v in batch]] = True
                        face, found = load_edit_images(
                            str(folder(m)), ATTR[g], sc, ids_batch, keep, resize_for_judge(src, (512, 512))
                        )
                        if not found[keep.cpu()].all():
                            raise ValueError(f"missing {m} {g} {sc} PNG")
                    else:
                        face = edit(
                            kind,
                            img,
                            latent,
                            src,
                            attr_cond,
                            id_cond,
                            g,
                            ALL.index(g),
                            direction,
                            sc,
                            sf_cond,
                            pg_labels,
                            de_feat,
                        )
                    e = resize_for_judge(face, (256, 256))
                    ep = teacher(e)[0].sigmoid()[:, :40]

                    def success(p):
                        return torch.where(direction < 0, p[:, g] < 0.5, p[:, g] > 0.5).float() * 100

                    scores = [success(ep), (sid * arc.extract(e)).sum(1)]
                    if final:
                        other = [a for a in ALL if a != g]
                        mask = clear(sp[:, other])
                        same = ((sp[:, other] > 0.5) == (ep[:, other] > 0.5)) & mask
                        ap = same.sum(1) / mask.sum(1).clamp(min=1)
                        es = D.parse_seg(parser, e)
                        diff = e - ref
                        reg, region_n = ratio(
                            outside(seg, es, *D.EDIT_REGIONS[g]),
                            (diff.abs().amax(1, keepdim=True) <= 10 / 127.5).float(),
                        )
                        bg, bg_n = ratio(outside(seg, es, D._HEAD, 4), diff.square().mean(1, keepdim=True))
                        areas = torch.stack((region_n, bg_n), 1).cpu().numpy()
                        scores.extend(
                            [
                                100 * ap,
                                100 * reg,
                                lp(ref, e).flatten(),
                                10 * torch.log10(4 / bg.clamp(min=1e-12)),
                                success(judge.scores(e)),
                            ]
                        )
                        features = inc(e).reshape(len(e), 2048)
                    vals = torch.stack(scores, 1).cpu().numpy()
                    for j, rank, i, sign in batch:
                        if not np.isfinite(vals[j]).all():
                            bad = [METRICS[t] for t in np.flatnonzero(~np.isfinite(vals[j]))]
                            raise ValueError(f"non-finite {bad} method={m} attr={g} scale={sc} face={i}")
                        for group in groups:
                            if group == "B" and rank >= 100:
                                continue
                            key = group + str(g)
                            if not final:
                                records[key, sc].append(vals[j])
                            elif sc == result[key]["scale"]:
                                expected = records[key, sc][len(measured[key])]
                                if not np.allclose(vals[j, :2], expected, atol=1e-4):
                                    raise ValueError(
                                        f"{m} {key} ({ATTR[g]}) face={i} {sign} scale={sc}: "
                                        f"R50/ArcFace sweep={expected.tolist()} replay={vals[j, :2].tolist()}"
                                    )
                                measured[key].append(vals[j])
                                mask_areas[key].append(areas[j])
                                store[key + "real"].append(real[j])
                                store[key + "edit"].append(features[j])

    sweep(False)
    result = {}
    prior_dev = read(opts.calibration / (m + ".json")) if opts.calibration else None
    for group in groups:
        for g in attrs:
            key = group + str(g)
            pairs = seen_ids[key]
            if not pairs or (not opts.smoke and group == "B" and len(pairs) != 100):
                raise ValueError(f"{m} {key} has {len(pairs)} eligible faces")
            points = sorted(
                [
                    [float(s), float(a / 100), float(v)]
                    for (k, s), rows in records.items()
                    if k == key
                    for a, v in [np.mean(rows, axis=0, dtype=np.float64)]
                ]
            )
            target = 0.9 if group == "A" else 0.8
            sc = (
                min(points, key=lambda t: (abs(t[1] - target), t[0]))[0]
                if prior_dev is None
                else prior_dev[key]["scale"]
            )
            if prior_dev and {r[2] for r in pairs}.intersection(r[2] for r in prior_dev[key]["requests"]):
                raise ValueError("calibration and evaluation share images")
            if sc not in [v[0] for v in points]:
                raise ValueError(f"{m} {key} calibrated strength {sc} unavailable")
            result[key] = dict(
                scale=sc, points=points, requests=pairs, tradeoff=[cross(points, t)[1] for t in LEVELS]
            )
    measured = defaultdict(list)
    mask_areas = defaultdict(list)
    store = defaultdict(list)
    sweep(True)
    for k, v in result.items():
        if len(measured[k]) != len(v["requests"]):
            raise ValueError("incomplete metrics " + k)
        v.update(summarize_scores(measured[k], mask_areas[k], v["requests"]))
        if v["mask_exclusions"]:
            print(m, k, "excluded mask measurements [metric, face, pixels]:", v["mask_exclusions"])
        for suffix in ("real", "edit"):
            if not np.isfinite(store[k + suffix]).all():
                raise ValueError(f"non-finite FID features: {m} {k} {suffix}")
        if not np.allclose(
            v["metrics"][:2], next([a * 100, i] for s, a, i in v["points"] if s == v["scale"]), atol=1e-4
        ):
            raise ValueError(f"{m} {k}: replayed strength {v['scale']} disagrees with sweep")
    np.savez(out / (m + ".npz"), **{k: np.asarray(v) for k, v in store.items()})
    save(out / (m + ".json"), result)


def report(out, done, mode):
    import matplotlib.pyplot as plt
    import numpy as np
    from sota_tables import fid, table, write

    details, curves, coverage, excluded = [], [], [], []
    for m in done:
        for k, r in done[m].items():
            index = [k[0], LABELS[m], ATTR[int(k[1:])], len(r["requests"])]
            details.append(index + [r["scale"], *r["metrics"], *r["tradeoff"]])
            # Earlier successful workers rejected every undefined measurement.
            counts = r.get("valid_counts", [len(r["requests"])] * len(METRICS))
            coverage.append(index + [r["scale"], *counts])
            excluded.extend(index + [r["scale"], *row] for row in r.get("mask_exclusions", []))
            curves.extend(index + [s, 100 * a, i] for s, a, i in r["points"])
    head = ["Sample", "Method", "Attribute", "N"]
    write(out / "attributes.csv", head + ["Strength"] + METRICS + [f"ID@{v}" for v in LEVELS], details)
    write(out / "curves.csv", head + ["Strength", "R50 %", "ArcFace"], curves)
    write(out / "metric_coverage.csv", head + ["Strength"] + ["N " + name for name in METRICS], coverage)
    write(out / "mask_exclusions.csv", head + ["Strength", "Metric", "Face", "Pixels"], excluded)
    for panel, (methods, aa, target) in PANELS.items():
        if mode == "smoke" and panel != "A":
            continue
        one, two = [], []
        fig, ax = plt.subplots(figsize=(9, 5))
        keys = [("A" if panel == "A" else "B") + str(a) for a in aa]
        for m in methods:
            if m not in done or not all(k in done[m] for k in keys):
                continue
            rr = [done[m][k] for k in keys]
            with np.load(out / (m + ".npz")) as f:
                x, y = (np.concatenate([f[k + tag] for k in keys]) for tag in ["edit", "real"])
            v = [None if None in col else float(np.mean(col)) for col in zip(*(r["metrics"] for r in rr))]
            dist = fid(x, y) if len(x) > 1 else None
            one.append([LABELS[m], *v[:5], dist, *v[5:]])
            scores = [
                None if None in col else float(np.mean(col)) for col in zip(*(r["tradeoff"] for r in rr))
            ]
            two.append([LABELS[m], *scores])
            ax.plot(LEVELS, [np.nan if a is None else a for a in scores], "o-", label=LABELS[m])
        if one:
            footer = f"{mode} | {len(aa)} attrs | area 256 | actual accuracy | pooled FID vs photos, N={len(x)} | small-sample FID is exploratory"
            table(
                out,
                "Table1_" + panel,
                f"{panel}   Editing performance (target {target}%, nearest measured scale)",
                ["Method", "Acc %", "ArcFace", "AP4 %", "RP %", "LPIPS", "FID", "BG dB", "R18 %"],
                one,
                footer,
                [".2f", ".4f", ".2f", ".2f", ".4f", ".2f", ".2f", ".2f"],
            )
            table(
                out,
                "Table2_" + panel,
                panel + "   Identity vs R50 accuracy",
                ["Method"] + [str(t) + "%" for t in LEVELS],
                two,
                f"{mode} | {len(aa)} attrs | first upward crossings; blank if any attribute unavailable",
                [".4f"] * 7,
            )
            ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
            ax.set(
                xticks=LEVELS,
                xlabel="R50 editing accuracy (%)",
                ylabel="ArcFace cosine",
                title=f"{mode} / {panel}",
            )
            ax.grid(alpha=0.25)
            fig.tight_layout()
            fig.savefig(out / ("Tradeoff_" + panel + ".png"), dpi=180)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--check", action="store_true")
    p.add_argument("--methods", nargs="+", choices=list(LABELS))
    p.add_argument("--batch", type=int, help="Batch size (default 2, or the saved size on resume)")
    p.add_argument("--offset", type=int, help="First candidate (default 500, or the saved offset on resume)")
    p.add_argument(
        "--calibration", type=P, help="A non-overlapping full development directory with method JSONs"
    )
    p.add_argument(
        "--resume", type=P, help="Reuse successful workers in a previous run with identical settings"
    )
    p.add_argument("--worker", choices=list(LABELS), help=argparse.SUPPRESS)
    p.add_argument("--dest", type=P, help=argparse.SUPPRESS)
    opts = p.parse_args()
    previous = read(opts.resume / "run.json") if opts.resume else {}
    if opts.batch is None:
        opts.batch = previous.get("batch", 2)
    if opts.offset is None:
        opts.offset = previous.get("offset", 500)
    if opts.batch < 1 or opts.offset < 0 or (opts.smoke and (opts.methods or opts.calibration)):
        p.error("use positive batch, nonnegative offset; smoke runs selected Ours and SDFlow-5 only")
    if opts.worker:
        worker(opts, opts.worker, opts.dest)
        return
    methods = [OURS, "sdflow5"] if opts.smoke else list(dict.fromkeys(opts.methods or list(SCALES) + IMAGES))
    if opts.calibration:
        c = read(opts.calibration / "run.json")
        if c["mode"] != "development" or abs(opts.offset - c["offset"]) < 500:
            p.error("calibration must use a disjoint development run")
    ready = []
    status = {}

    def log(m, msg):
        status[m] = msg
        print(m, msg, flush=True)

    try:
        bank = shared()
        log("Shared", f"OK {OURS} step={OURS_STEP} run={RUN} bank={bank}")
    except Exception as exc:
        log("Shared", "BLOCKED " + str(exc))
    for m in methods:
        if m == OURS and status["Shared"].startswith("BLOCKED"):
            log(m, "BLOCKED see Shared above")
            continue
        try:
            spec = inventory(m, opts.offset)
            log(m, "files present: " + ", ".join(f"{ATTR[g]}={len(z[0])} strengths" for g, z in spec.items()))
            ready.append(m)
        except Exception as exc:
            log(m, "MISSING " + str(exc))
    print("File check only. No inference yet.", flush=True)
    if status["Shared"].startswith("BLOCKED") or not ready:
        raise SystemExit("Fix shared paths / missing files before inference.")
    if not (opts.smoke or opts.run):
        sys.exit(int(len(ready) != len(methods)))
    mode = "smoke" if opts.smoke else ("held-out" if opts.calibration else "development")
    O.mkdir(exist_ok=True)
    out = opts.resume or P(tempfile.mkdtemp(prefix="sota13_" + mode + "_", dir=O))
    print("Output:", out, flush=True)
    settings = dict(
        mode=mode,
        offset=opts.offset,
        methods=methods,
        batch=opts.batch,
        seed=1,
        calibration=str(opts.calibration),
        **(
            dict(ours_nocr=str(RUN), ours_nocr_step=OURS_STEP, bank=bank)
            if LEGACY
            else dict(G1=str(RUN), G1_step=OURS_STEP)
        ),
        SDF=str(SDF),
        SDF_step=STEP,
        sdflow_assumed_order=ALL,
        resize="area",
        size=256,
        reference="recon",
        source="consensus",
        fid="paired FFHQ photos",
        images={m: str(folder(m)) for m in methods if m in IMAGES},
    )
    if opts.resume:
        if previous != settings:
            p.error("resume requires matching parameters, methods and model paths")
    else:
        save(out / "run.json", settings)
    done = {}
    requests = {}
    if opts.resume:
        for m in methods:
            if not all((out / (m + ext)).is_file() for ext in (".npz", ".json")):
                continue
            r = read(out / (m + ".json"))
            if any(k in requests and requests[k] != a["requests"] for k, a in r.items()):
                raise ValueError("inconsistent requests in saved workers")
            requests.update({k: a["requests"] for k, a in r.items()})
            done[m] = r
            log(m, "measured (reused)")
    save(out / "status.json", status)
    for m in ready:
        if m in done:
            continue
        path = out / (m + ".log")
        print("Measuring", m, "log", path, flush=True)
        with path.open("a" if opts.resume else "w") as f:
            if opts.resume:
                print(
                    "\n--- resume", m, "batch", opts.batch, "offset", opts.offset, "---", file=f, flush=True
                )
            rc = subprocess.call(
                [sys.executable, "-u", __file__, *sys.argv[1:], "--worker", m, "--dest", str(out)],
                stdout=f,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, PYTHONHASHSEED="1", CUBLAS_WORKSPACE_CONFIG=":4096:8"),
            )
        if rc:
            tail = path.read_text(errors="replace").rstrip()[-700:]
            log(m, f"FAILED {path} | {tail.splitlines()[-1][:300] if tail else f'exit {rc}'}")
            print(tail)
        else:
            r = read(out / (m + ".json"))
            if any(k in requests and requests[k] != a["requests"] for k, a in r.items()):
                log(m, "FAILED different face IDs/directions")
            else:
                requests.update({k: a["requests"] for k, a in r.items()})
                done[m] = r
                log(m, "measured")
        save(out / "status.json", status)
        if not done and m == OURS and not opts.methods:
            print(LABELS[OURS], "failed, stopping before expensive baselines.")
            break
    try:
        if done:
            report(out, done, mode)
    finally:
        zpath = out.with_suffix(".zip")
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.glob("*")):
                if f.suffix in (".csv", ".json", ".png", ".pdf"):
                    z.write(f, f.name)
        print(f"Measured {len(done)}/{len(methods)} methods ({mode}) | {zpath}", flush=True)
    if len(done) != len(methods):
        raise SystemExit("INCOMPLETE: see status.json; missing or failed methods do not enter the tables.")


if __name__ == "__main__":
    main()
