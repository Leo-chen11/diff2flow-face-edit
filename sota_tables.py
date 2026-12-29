"""Matched evaluation for the sdflow-cleanup-x46eez project. Run from the project root."""
import os,sys,csv,json,math,subprocess,zipfile
from pathlib import Path
from collections import defaultdict
os.environ.setdefault('MPLBACKEND','Agg')
sys.path.insert(0,str(Path.cwd()))
import numpy as np

def evaluate(argv):
    # Adapted from the project's scripts/comparison_table.py with AP4, RP and BG-PSNR.
    import torch
    import torch.nn.functional as F
    from scripts import comparison_table as C,editing_curves as D
    from common.face_parser import FaceParser
    from common.region_stat_loss import dilate_mask
    from scripts.comparison_table import (build_parser,apply_run_config,E,_latest_step,parse_specs,
        load_models,build_optional_judges,ArcFaceJudge,build_inception,OfficialSDFlow,apply_ode_args,
        T,SDFlowDataset,linear_directions,boundary_directions,data,strength_at,name,edit_single_attribute,
        tqdm,resize_for_judge,CLEAR_HI,CLEAR_LO,gaussian_ssim,measured_bracket,load_edit_images,kid_from_features)
    PER_FACE=C.PER_FACE+('rp','bg')
    fid_from_features=fid
    torch.manual_seed(1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    p = build_parser()
    p.add_argument('--method_spec', action='append', required=True, metavar='NAME:KIND[:CSV]',
                   help='A method: its name in the table, its kind (model, boundary, interfacegan, linear, sdflow, lt, styleflow, adatrans, gradctrl, plugen, deltaedit, idstyle, images, noedit) '
                        'and the curves CSV from scripts/editing_curves.py whose accuracy-vs-strength '
                        'curve picks its strength. Repeatable; order = row order. An image-space editor '
                        '(h-Edit, FlowEdit: scripts/hedit_run.py / flowedit_run.py) is NAME:images:CURVES.csv:IMAGES_DIR, '
                        'read from IMAGES_DIR/edits/<attribute>/s<strength>/<face>.png; between two measured strengths '
                        'its metrics are blended linearly (FID/KID approximately). Use with --max_faces_per_attr.')
    p.add_argument('--target_acc', nargs='+', type=float, default=[80.0],
                   help='Editing accuracy (%%) every method is read at; one table per value.')
    p.add_argument('--match_metric', default='target_success', choices=['target_success', 'celeb_success'],
                   help='Which curve column the target accuracy refers to (R50 or CelebA r18).')
    p.add_argument('--only_attrs', nargs='+', type=int, default=None)
    p.add_argument('--max_faces_per_attr', type=int, default=None,
                   help='Only the first N kept faces of each attribute, as scripts/editing_curves.py '
                        '--max_faces_per_attr: the subset an image-space editor (kind images: h-Edit, FlowEdit) '
                        'was run on. Every method is then scored on those faces; pick the strengths from '
                        'curves made with the same cap (output/curves_consensus_cap100).')
    p.add_argument('--arcface_weights', default='./data/model_ir_se50.pth')
    p.add_argument('--boundaries', default='./data/attr_boundaries_wplus.pth')
    p.add_argument('--sdflow_ckpt_dir', default='./data/ckpt')
    p.add_argument('--sdflow_step', type=int, default=10000)
    p.add_argument('--sdflow_attrs', nargs='+', type=int, default=[15, 20, 39])
    p.add_argument('--sdflow_backbone', default='auto',
                   choices=['auto', 'resnet18', 'resnet34', 'resnet50', 'resnet101'],
                   help='The SDFlow labeldist backbone; auto reads it off the checkpoint.')
    p.add_argument('--sdflow_img_size', type=int, default=256,
                   help='Resolution the released SDFlow estimator reads the face at (256, as its own '
                        'code; 0 = the loader image unchanged). Use the value its curves CSV was made with.')
    p.add_argument('--lt_dir', default='./output/baselines/lt',
                   help='kind lt: folder with tnet_<attr>.pth (scripts/train_baselines.py lt), or the official '
                        'release\'s tnet_<attr>.pth.tar (same parameter names).')
    p.add_argument('--adatrans_dir', default='./output/baselines/adatrans',
                   help='kind adatrans: <dir>/<attr>/model.pth or <dir>/<attr>/save_models/model-latest.')
    p.add_argument('--idstyle_dir', default='./output/baselines/idstyle',
                   help='kind idstyle: <dir>/model.pth + config.json (training/train_idstyle.py).')
    p.add_argument('--interfacegan_boundaries', default='./data/interfacegan_boundaries.pth',
                   help='kind interfacegan: scripts/fit_interfacegan.py output.')
    p.add_argument('--deltaedit_dir', default='./data/deltaedit',
                   help='kind deltaedit: folder with the official net_face.pth and fs3.npy.')
    p.add_argument('--deltaedit_threshold', type=float, default=0.03)
    p.add_argument('--deltaedit_prompt', action='append', default=None, metavar='ATTR=ADD[|REMOVE]',
                   help='--method deltaedit: replace an attribute\'s prompts, e.g. "39=young face|elderly face" '
                        '(no REMOVE: the negated add direction); repeat for several attributes.')
    p.add_argument('--deltaedit_removal', default='auto', choices=['auto', 'negate'],
                   help='kind deltaedit: as scripts/editing_curves.py (use what its curve was made with).')
    p.add_argument('--plugen_dir', default='./output/baselines/plugen',
                   help='kind plugen: <dir>/model.pth + config.json (training/train_plugen.py).')
    p.add_argument('--plugen_others', default='labels', choices=['labels', 'encoded'],
                   help='kind plugen: as scripts/editing_curves.py (use what its curve was made with).')
    p.add_argument('--plugen_mode', default='set', choices=['set', 'interp'],
                   help='kind plugen: as scripts/editing_curves.py (use what its curve was made with).')
    p.add_argument('--gradctrl_dir', default='./output/baselines/gradctrl',
                   help='kind gradctrl: <dir>/model.pth + config.json (training/train_gradctrl.py).')
    p.add_argument('--styleflow_ckpt', default='./output/baselines/styleflow/styleflow.pth',
                   help='kind styleflow: scripts/train_baselines.py styleflow output.')
    p.add_argument('--consistent_reading', type=float, default=None, metavar='MARGIN',
                   help='The direction-consistent source reading of scripts/editing_curves.py '
                        '--consistent_reading (a method\'s own reading on the wrong side of 0.5 for the '
                        'requested direction is moved to 0.5 -/+ MARGIN, in the encoding and the target). '
                        'Applies to every KIND+cr spec (model+cr, sdflow+cr, styleflow+cr; margin 0.1 when '
                        'this is not given), and to a plain kind model only when no spec says +cr (then '
                        'model+cr and model are the with / without columns). Give the value each curves CSV '
                        'was made with.')
    p.add_argument('--face_set', default='direction', choices=['direction', 'consensus'],
                   help='As scripts/editing_curves.py --face_set: direction (default) = the faces R50 reads '
                        'clearly; consensus = those both R50 and the CelebA r18 read clearly and the same '
                        'way (needs the r18 weights). Use the one the curves CSVs were made with.')
    p.add_argument('--no_fid', action='store_true', help='Skip FID / KID (needs torchmetrics + torch-fidelity).')
    p.add_argument('--out_dir', default='./output/comparison')
    p.set_defaults(eval_resize='area', num_samples=1000)
    args = p.parse_args(argv)
    sys.argv=[sys.argv[0]]+argv
    args = apply_run_config(args)
    E._RESIZE_MODE = args.eval_resize
    if args.step is None:
        args.step = _latest_step(args.checkpoint_dir)
    if not args.independent_attr_weights:
        raise SystemExit('--independent_attr_weights is required (R50 judge).')
    specs = parse_specs(args.method_spec)
    os.makedirs(args.out_dir, exist_ok=True)

    prior, conditioner, G, id_criterion, _, _, direction_bank = load_models(args)
    clip_judge, indep_id, lpips_fn, indep_teacher, _, celeb_judge = build_optional_judges(
        args, args.attribute_index, id_criterion)
    if indep_id is None or lpips_fn is None:
        raise SystemExit('facenet-pytorch and lpips are required')
    if args.face_set == 'consensus' and celeb_judge is None:
        raise SystemExit('--face_set consensus needs the CelebA r18 judge (--celeba_attr_judge_weights)')
    arc = ArcFaceJudge(args.arcface_weights) if os.path.exists(args.arcface_weights) else None

    if arc is None: raise SystemExit("ArcFace unavailable")
    inception = build_inception(True)
    if inception is None: raise SystemExit("FID unavailable")
    raw_net=inception
    inception=lambda x:raw_net(x).reshape(len(x),2048)
    parser = FaceParser(weights_path=args.face_parser_weights).cuda().eval()

    kinds = {s['kind'] for s in specs}
    attrs = list(args.only_attrs or (args.sdflow_attrs if 'sdflow' in kinds else args.attribute_index))
    missing = [a for a in attrs if a not in args.attribute_index]
    if missing:
        raise SystemExit(f'--only_attrs {missing} are not edited attributes of {args.checkpoint_dir}')
    sdf = OfficialSDFlow(args.sdflow_ckpt_dir, args.sdflow_step, args.sdflow_attrs,
                         img_size=args.sdflow_img_size, backbone=args.sdflow_backbone) if 'sdflow' in kinds else None
    if sdf is not None:
        apply_ode_args(sdf.flow, args, 'SDFlow')
    # the retrained baselines, loaded as scripts/editing_curves.py does
    lt_nets, sflow, sflow_attrs = {}, None, []
    ada = None
    if 'adatrans' in kinds:
        from scripts.editing_curves import load_adatrans
        ada = load_adatrans(args.adatrans_dir, attrs)
    ids, ids_attrs = None, []
    if 'idstyle' in kinds:
        from models.idstyle import load_idstyle
        ids, ids_attrs = load_idstyle(args.idstyle_dir, attrs)
    de = None
    if 'deltaedit' in kinds:
        from models.deltaedit import DeltaEdit, parse_prompt_overrides
        de = DeltaEdit(args.deltaedit_dir, attrs, threshold=args.deltaedit_threshold, removal=args.deltaedit_removal,
                       prompts=parse_prompt_overrides(args.deltaedit_prompt))
    pg, pg_attrs = None, []
    if 'plugen' in kinds:
        from scripts.editing_curves import load_plugen
        pg, pg_attrs = load_plugen(args.plugen_dir, attrs)
    gc = None
    if 'gradctrl' in kinds:
        from scripts.editing_curves import load_gradctrl
        gc = load_gradctrl(args.gradctrl_dir, attrs)
    if 'lt' in kinds:
        from models.baselines import LatentTransformer
        for a in attrs:
            path = os.path.join(args.lt_dir, f'tnet_{a}.pth')
            if not os.path.exists(path) and os.path.exists(path + '.tar'):
                path += '.tar'          # the official release's name (same parameter names)
            if not os.path.exists(path):
                raise SystemExit(f'no {path}: run python -m scripts.train_baselines lt --out {args.lt_dir}')
            lt_nets[a] = LatentTransformer().cuda().eval()
            lt_nets[a].load_state_dict(torch.load(path, map_location='cpu'))
    if 'styleflow' in kinds:
        from models.baselines import styleflow_cnf, styleflow_edit
        ck = torch.load(args.styleflow_ckpt, map_location='cpu')
        bad = [a for a in attrs if a not in ck['attrs']]
        if bad:
            raise SystemExit(f'{args.styleflow_ckpt} was trained on {ck["attrs"]}, not {bad}')
        sflow = styleflow_cnf(len(ck['attrs'])).cuda().eval()
        sflow.load_state_dict(ck['state_dict'])
        apply_ode_args(sflow, args, 'StyleFlow')
        sflow_attrs = list(ck['attrs'])
        print(f'[StyleFlow] {args.styleflow_ckpt} step {ck["step"]}, attributes {sflow_attrs}')

    tf = T.Compose([T.ToTensor(), T.Resize((args.img_size, args.img_size)), T.Normalize(mean=0.5, std=0.5)])
    ds = SDFlowDataset(index_file=args.index_file, image_root=args.image_root, latents_file=args.latent_file,
                       preds_file=args.preds_file, train=False, transform=tf)
    lin = linear_directions(args.direction_bank_path, attrs) if 'linear' in kinds else None
    bnd = boundary_directions(args.boundaries, attrs, ds) if 'boundary' in kinds else None
    if 'interfacegan' in kinds:
        from scripts.editing_curves import interfacegan_directions
        ifg = interfacegan_directions(args.interfacegan_boundaries, attrs)
    else:
        ifg = None
    # --sample_offset (evaluate_sdflow.py's flag): skip the development faces. The curves CSVs
    # that pick the strengths should come from the same faces (editing_curves.py --sample_offset).
    eval_ds = data.Subset(ds, range(args.sample_offset, len(ds))) if args.sample_offset else ds
    print(f'Test set: {len(eval_ds)} faces (offset {args.sample_offset})')
    loader = data.DataLoader(eval_ds, shuffle=False, batch_size=args.batch, num_workers=4)
    N = min(args.num_samples, len(eval_ds))

    # the operating point of every (target, method, attribute)
    strength = {}
    for t in args.target_acc:
        for s in specs:
            for g in attrs:
                strength[(t, s['name'], g)] = 0.0 if s['kind'] == 'noedit' else \
                    strength_at(s['csv'], name(g), t, args.match_metric)
    for t in args.target_acc:
        print(f'\nstrengths at {t:g}% editing accuracy ({args.match_metric}):')
        for s in specs:
            print(f'  {s["name"]:<16} ' + '  '.join(
                f'{name(g)} ' + ('--' if strength[(t, s["name"], g)] is None else f'{strength[(t, s["name"], g)]:.3f}')
                for g in attrs))

    # once any spec says +cr, the rule is per spec: a plain `model` then runs WITHOUT it (so
    # "Ours:model+cr" and "Ours (no CR):model" can share one table); otherwise a plain `model` takes
    # --consistent_reading, as before
    _explicit_cr = any(s['cr'] for s in specs)

    def cr_margin(spec):
        if spec['cr']:
            return args.consistent_reading if args.consistent_reading is not None else 0.1
        if spec['kind'] == 'model' and not _explicit_cr:
            return args.consistent_reading
        return None

    def edit(kind, img, latent, src, attr_cond, id_cond, g, li, d, sc, sf_cond=None, pg_labels=None, de_feat=None,
             cr=None):
        if kind == 'noedit':
            return src
        if kind == 'sdflow':
            return sdf.edit(G, img, latent, g, d, sc, margin=cr)
        if kind == 'adatrans':
            from models.adatrans import adatrans_edit
            new_lat = adatrans_edit(ada[g], latent, d, sc)       # fractional steps: a partial last step
            return G([new_lat], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        if kind == 'idstyle':
            from models.idstyle import idstyle_edit
            new_lat = idstyle_edit(ids, latent, ids_attrs.index(g), d, sc)
            return G([new_lat], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        if kind == 'deltaedit':
            return de.edit(G, latent, de_feat, g, d, sc)
        if kind == 'plugen':
            from models.plugen import plugen_edit
            new_lat = plugen_edit(pg, latent, pg_attrs.index(g), d, sc, pg_labels, args.plugen_mode)
            return G([new_lat], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        if kind == 'gradctrl':
            from models.gradctrl import gradctrl_edit
            new_lat = gradctrl_edit(latent=latent, direction=d, steps=sc, **gc[g])
            return G([new_lat], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        if kind == 'lt':
            new_lat = lt_nets[g].edit(latent, d * sc)
            return G([new_lat], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        if kind == 'styleflow':
            if cr is not None:
                from evaluation.evaluate_sdflow import consistent_source
                sf_cond = consistent_source(sf_cond, sflow_attrs.index(g), d, cr)
            new_lat = styleflow_edit(sflow, latent, sf_cond, sflow_attrs.index(g), d, sc, attr=g)
            return G([new_lat], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        if kind in ('linear', 'boundary', 'interfacegan'):
            dirs = {'linear': lin, 'boundary': bnd, 'interfacegan': ifg}[kind]
            new_lat = latent + (d * sc).view(-1, 1, 1) * dirs[g].to(latent)
            return G([new_lat], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
        # --consistent_reading: as scripts/editing_curves.py (the curves CSV that picked `sc`
        # must have been made with the same value)
        sv = None
        if cr is not None:
            sv = torch.where(d > 0, attr_cond[:, li].clamp(max=0.5 - cr), attr_cond[:, li].clamp(min=0.5 + cr))
        return edit_single_attribute(
            prior, conditioner, G, id_criterion, img, latent, attr_cond, id_cond, li, sc, direction_bank,
            attr_global_idx=g, bypass_glasses_direction_bank=args.bypass_glasses_direction_bank,
            composite=False, direction=d, src_value=sv, src_value_in_encoding=sv is not None)

    rec = {}                                    # (t, method, g) -> {metric: (N,) array, NaN where not measured}
    feats = defaultdict(list)                   # (t, method, g[, measured strength]) -> [(k, 2048)] edited features
    src_feats = defaultdict(list)               # g -> unedited features of the kept faces
    img_w = {}                                  # kind images: (t, method, g) -> {measured strength: weight}
    has_images = any(s['kind'] == 'images' for s in specs)
    taken = defaultdict(int)                    # --max_faces_per_attr: faces kept so far per attribute
    seen = 0
    with torch.no_grad():
        for img, latent, pred in tqdm(loader, desc='comparison'):
            if seen >= N:
                break
            take = min(img.size(0), N - seen)
            img, latent = img[:take].cuda(), latent[:take].cuda()
            sf_cond, pg_labels = None, None
            if sflow is not None or pg is not None:   # the r34 readings these baselines were trained on
                pred = pred[:take].float().reshape(take, -1)[:, :40].cuda()
                if pred.min() < 0 or pred.max() > 1:
                    pred = torch.sigmoid(pred)
                sf_cond = pred[:, sflow_attrs] if sflow is not None else None
                pg_labels = 2.0 * pred[:, pg_attrs] - 1.0 if pg is not None and args.plugen_others == 'labels' else None
            de_feat = de.image_feature(img) if de is not None else None
            _, id_cond, attr_cond = conditioner.make_condition(img, latent, id_criterion)
            src = G([latent], input_is_latent=True, randomize_noise=False)[0].clamp(-1, 1)
            src_256 = resize_for_judge(src, (256, 256))
            sp = torch.sigmoid(indep_teacher(src_256)[0])[:, :40]
            sc_src = celeb_judge.scores(src_256)[:, :40] if celeb_judge is not None else None
            src_id_fn = indep_id.extract(src_256)
            seg0 = D.parse_seg(parser,src_256)
            src_id_arc = arc.extract(src_256) if arc is not None else None
            src_f = inception(src_256) if inception is not None else None
            batch_ids = [args.sample_offset + seen + b for b in range(take)]
            base512 = resize_for_judge(src, (512, 512)) if has_images else None
            for g in attrs:
                li = args.attribute_index.index(g)
                d = torch.where(sp[:, g] > 0.5, -1.0, 1.0)
                keep = (sp[:, g] > CLEAR_HI) | (sp[:, g] < CLEAR_LO)
                if args.face_set == 'consensus':       # as scripts/editing_curves.py --face_set consensus
                    _cs = sc_src[:, g]
                    keep = keep & ((_cs > CLEAR_HI) | (_cs < CLEAR_LO)) & ((_cs > 0.5) == (sp[:, g] > 0.5))
                if args.max_faces_per_attr is not None:  # as scripts/editing_curves.py: the first N per attribute
                    for b in range(keep.numel()):
                        if keep[b]:
                            if taken[g] < args.max_faces_per_attr:
                                taken[g] += 1
                            else:
                                keep[b] = False
                if not keep.any():
                    continue
                kidx = keep.nonzero().view(-1).cpu().numpy()
                src_clip = clip_judge.target_similarity(src_256, li, d > 0) if clip_judge is not None else None
                if src_f is not None:
                    src_feats[g].append(src_f[kidx])
                others = [j for j in [15,20,39,31,5] if j != g]
                so = sp[:, others]
                clear_o = (so > CLEAR_HI) | (so < CLEAR_LO)
                def measure(face):
                    """Every per-face metric of one batch of edited faces (and their Inception
                    features of the kept faces, None without FID)."""
                    f256 = resize_for_judge(face, (256, 256))
                    ep = torch.sigmoid(indep_teacher(f256)[0])[:, :40]
                    vals = {
                        'acc': torch.where(sp[:, g] > 0.5, ep[:, g] < 0.5 - args.success_margin,
                                           ep[:, g] > 0.5 + args.success_margin).float(),
                        'ssim': gaussian_ssim((src_256 + 1) * 0.5, (f256 + 1) * 0.5),
                        'lpips': lpips_fn(src_256, f256).flatten(),
                        'pres': (((so > 0.5) == (ep[:, others] > 0.5)) & clear_o).float().sum(1)
                        / clear_o.float().sum(1).clamp(min=1),
                    }
                    seg1=D.parse_seg(parser,f256)
                    def outside(classes,dilation):
                        return 1-dilate_mask(torch.maximum(D.class_mask(seg0,classes),D.class_mask(seg1,classes)),dilation)
                    def weighted(mask,v):
                        count=mask.sum((1,2,3))
                        return ((mask*v).sum((1,2,3))/count.clamp(min=1)).masked_fill(count<=100,float('nan'))
                    diff=f256-src_256
                    vals['rp']=weighted(outside(*D.EDIT_REGIONS[g]),(diff.abs().amax(1,keepdim=True)<=10/127.5).float())
                    vals['bg']=10*torch.log10(4/weighted(outside(D._HEAD,4),diff.square().mean(1,keepdim=True)).clamp(min=1e-10))
                    idf = (src_id_fn * indep_id.extract(f256)).sum(1)
                    vals['id'] = (src_id_arc * arc.extract(f256)).sum(1) if arc is not None else idf
                    if sc_src is not None:
                        ce, cs = celeb_judge.scores(f256)[:, g], sc_src[:, g]
                        both = (cs > CLEAR_HI) | (cs < CLEAR_LO)
                        both = both & ((cs > 0.5) == (sp[:, g] > 0.5))
                        ok = torch.where(cs > 0.5, ce < 0.5 - args.success_margin,
                                         ce > 0.5 + args.success_margin).float()
                        vals['acc_celeb'] = torch.where(both, ok, torch.full_like(ok, float('nan')))
                    if clip_judge is not None:
                        vals['clip'] = clip_judge.target_similarity(f256, li, d > 0)
                        vals['clip_d'] = vals['clip'] - src_clip
                    return vals, (inception(f256)[kidx] if inception is not None else None)

                for t in args.target_acc:
                    for s in specs:
                        sc = strength[(t, s['name'], g)]
                        if sc is None:
                            continue
                        key = (t, s['name'], g)
                        if s['kind'] == 'images':
                            # only the measured strengths exist as images: the metrics of the one or two
                            # around sc, blended with the weights that interpolated the accuracy curve
                            bracket = measured_bracket(s['csv'], name(g), sc)
                            if not bracket:
                                continue
                            img_w[key] = dict(bracket)
                            vals, ok_all = None, keep.clone().cpu()
                            for ms, w in bracket:
                                face, found = load_edit_images(s['images_dir'], name(g), ms, batch_ids, keep, base512)
                                if not found[keep.cpu()].all(): raise SystemExit(f"Incomplete images {g} at {ms}")
                                v, fi = measure(face)
                                ok_all &= found
                                vals = {k: w * x for k, x in v.items()} if vals is None else \
                                    {k: vals[k] + w * v[k] for k in vals}
                                if fi is not None:
                                    fk = found[torch.as_tensor(kidx)].numpy()
                                    if fk.any():
                                        feats[key + (ms,)].append(fi[fk])
                            okd = ok_all.to(vals['acc'].device)
                            vals = {k: torch.where(okd, x, torch.full_like(x, float('nan'))) for k, x in vals.items()}
                        else:
                            vals, fi = measure(edit(s['kind'], img, latent, src, attr_cond, id_cond, g, li, d, sc,
                                                    sf_cond, pg_labels, de_feat, cr=cr_margin(s)))
                            if fi is not None:
                                feats[key].append(fi)
                        r = rec.setdefault(key, {k: np.full(N, np.nan) for k in PER_FACE})
                        for k, v in vals.items():
                            r[k][seen + kidx] = v.double().cpu().numpy()[kidx]
            seen += take

    fid_kid = {}
    if inception is not None:
        parts = defaultdict(list)       # (t, m, g) -> [(weight, fid, kid)]; kind images: one per measured strength
        for key, fl in feats.items():
            t, m, g = key[:3]
            fe, fs = np.concatenate(fl), np.concatenate(src_feats[g])
            if len(fe) > 2:
                w = 1.0 if len(key) == 3 else img_w[(t, m, g)].get(key[3], 0.0)
                parts[(t, m, g)].append((w, fid_from_features(fe, fs), kid_from_features(fe, fs)))
        for k, lst in parts.items():
            W = sum(w for w, _, _ in lst)
            if W > 0:                   # kind images between two strengths: FID / KID blended linearly (approximate)
                fid_kid[k] = {'fid': sum(w * f for w, f, _ in lst) / W, 'kid': sum(w * q for w, _, q in lst) / W}


    rows={}
    for key,r in rec.items():
        v={k:float(np.nanmean(r[k])) for k in ('acc','id','pres','rp','lpips','bg') if np.isfinite(r[k]).any()}
        v.update(fid_kid.get(key,{}))
        v['n']=int(np.isfinite(r['acc']).sum())
        rows[name(key[2])]=v
    Path(args.out_dir,'metrics.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
def write(path,head,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(head); w.writerows(rows)

def fid(x,y):
    # Trace of covariance geometric mean = nuclear norm of centered X @ Y.T
    # divided by n-1 for two equally sized feature sets.
    x,y=np.asarray(x,np.float64),np.asarray(y,np.float64)
    if x.shape!=y.shape or x.ndim!=2 or len(x)<2: raise ValueError("Invalid paired FID features")
    p,q=x.mean(0),y.mean(0)
    a,b=x-p,y-q
    s=np.linalg.svd(a@b.T,compute_uv=False).sum()
    return max(0.,float((p-q)@(p-q)+((a*a).sum()+(b*b).sum()-2*s)/(len(x)-1)))

def cross(points,target):
    pts=sorted(points)
    t=target/100.
    for j,(sc,acc,arc) in enumerate(pts):
        if abs(acc-t)<1e-12: return sc,arc
        if acc>t:
            if j==0: return None,None
            prev,x,y=pts[j-1]
            w=(t-x)/(acc-x)
            return prev+w*(sc-prev), y+w*(arc-y)
    return None,None

def table(out,name,title,header,rows,foot,formats):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans"})
    write(out/(name+".csv"),header,rows)
    cells=[[str(v) if j==0 else ("—" if v is None else format(v,formats[j-1]))
            for j,v in enumerate(row)] for row in rows]
    fig,ax=plt.subplots(figsize=(13,2.1+.39*len(rows)))
    ax.axis("off")
    fig.subplots_adjust(left=.02,right=.98,bottom=.02,top=.98)
    ax.text(.01,.92,title,fontsize=15,weight='bold',color='#183247',va='top')
    tab=ax.table(cellText=cells,colLabels=header,cellLoc='center',bbox=[.01,.16,.98,.65],
                 colWidths=[.165]+[.835/(len(header)-1)]*(len(header)-1))
    tab.auto_set_font_size(False);tab.set_fontsize(10.5)
    for (i,j),cell in tab.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#1d4059" if i==0 else ("#edf4f7" if i%2 else "#e0f2ef"))
        cell.set_text_props(color="white" if i==0 else "#162f40",weight="bold" if not i or not j else "normal")
    ax.text(.01,.087,foot,fontsize=9.5,color="#365364")
    for ext in ['pdf','png']: fig.savefig(out/(name+'.'+ext),dpi=280)
    plt.close(fig)
    print(name,cells,flush=True)

A=['Eyeglasses','Male','Young','Smiling','Bangs']
L=[40,50,60,70,80,90,95]
M=dict(sdflow5='SDFlow-5',styleflow='StyleFlow',lt='LT',gradctrl='GradCtrl',plugen='PluGeN',
       adatrans='AdaTrans',idstyle_learnable='ID-Style',interfacegan='InterFaceGAN',deltaedit='DeltaEdit',
       hedit='h-Edit',flowedit='FlowEdit',kflowedit='FlowEdit-SD3',fluxspace='FluxSpace',latref='LatRef-Diff',
       magicface='MagicFace',ours_nocr='Ours (archive)',g1='G1 (100k)')
O=Path('output')
def locate(path,step):
    if not path:return None
    p=Path(path)
    for q in (p,O/'SDFlow'/p.name,O/p.name):
        if (q/'config.json').is_file() and all((q/'save_models'/f'{k}-{step:07d}').is_file() for k in ['prior','conditioner']):
            return q,step

def main():
    import matplotlib.pyplot as plt
    from datetime import datetime
    preview='--preview' in sys.argv
    out=O/('tables_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True)
    print('Output',out,flush=True)
    notes=[];jobs=[];panels={};supp=[]
    def log(*args):
        msg=' '.join(map(str,args));notes.append(msg);print(msg,flush=True)
    g1=locate(os.getenv('G1','output/SDFlow/g1_layer_gate'),100000)
    if not g1:log('G1 missing. Archived Ours is NOT G1. Set G1 to the 100k run directory.')
    def pack():
        (out/'status.txt').write_text('\n'.join(notes)+'\n')
        with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.rglob('*')):
                if f.is_file() and f.suffix!='.log':z.write(f,f.relative_to(out))
    def draw(panel):
        rows=panels[panel]
        if rows:
            t=90 if panel=='a' else 80
            table(out,'Table1'+panel,f'Table 1{panel}.   Editing performance at target R50 {t}%',
                ['Method','Acc. (%) ↑','ArcFace ↑','AP (%) ↑','RP (%) ↑','LPIPS ↓','FID ↓','BG-PSNR ↑'],rows,
                ('Macro-5, 500 source faces.' if panel=='a' else 'Macro-4, 100 per attribute, no Bangs.')+
                '   Recon. reference. ~ curve estimates only. * saved-image interpolation, FID approximate. Dash = unavailable.',
                ['.2f','.4f','.2f','.2f','.4f','.2f','.2f'])
    for panel,folder,target,attrs in [('a','curves_consensus',90,A),('b','curves_consensus_cap100',80,A[:4])]:
        root=O/folder;rows=[];panels[panel]=[];counts={};fig,ax=plt.subplots(figsize=(10,5.5))
        base=['--num_samples','500','--sample_offset','500','--face_set','consensus','--batch',os.getenv('BATCH','2'),
              '--eval_resize','nearest','--independent_attr_weights','data/r50_celebahq_eval.pth','--independent_attr_backbone','r50']
        if panel=='b':base+=['--max_faces_per_attr','100']
        ref=None
        meta=root/'ours_nocr_off500.json'
        if meta.exists():
            c=json.loads(meta.read_text())['config']
            ref=locate(c.get('checkpoint_dir'),int(c.get('step') or 130000))
            log(panel,'archive source',c.get('checkpoint_dir'),c.get('step'))
        host=g1 or ref or locate(os.getenv('RUN'),int(os.getenv('STEP','130000')))
        if not host:log(panel,'No model host for Table 1 GPU pass. Set RUN and STEP to a local trained run.')
        for key,label in M.items():
            path=root/(key+'_off500.csv')
            if key=='g1':
                if not g1 or preview:continue
                path=out/('g1_'+panel+'.csv')
                cmd=[sys.executable,'-u','-m','scripts.editing_curves','--checkpoint_dir',str(g1[0]),'--step','100000',*base,
                     '--method','model','--out_csv',str(path),'--scales','0.1','0.2','0.3','0.4','0.5','0.6','0.8','0.95','1','1.25','1.5','2']
                log(panel,'Computing G1 curve')
                if subprocess.call(cmd):log(panel,'G1 curve failed');continue
            if not path.exists():
                log(panel,key,'no curve');continue
            try:
                side=path.with_suffix('.json')
                cfg=json.loads(side.read_text())['config'] if side.exists() else {}
                expected={'face_set':'consensus','sample_offset':500,'id_reference':'recon','preserve_set':'edited','eval_resize':'nearest',
                          'consistent_reading':None,'max_faces_per_attr':100 if panel=='b' else None,'direction_judge':'r50'}
                for k,v in expected.items():
                    if cfg.get(k,v)!=v:raise ValueError(f'{k}={cfg[k]}')
                if not cfg:log(panel,key,'missing metadata, verify manually')
                data=defaultdict(list);ns=defaultdict(set)
                with path.open(encoding='utf-8-sig') as f:
                    for r in csv.DictReader(f):
                        a=r['attribute']
                        if a not in A:continue
                        if 'id_arc_ceiling' in r:raise ValueError('photo reference')
                        ns[a].add(int(r['n']))
                        data[a].append(tuple(float(r.get(k) or 'nan') for k in ['strength','target_success','id_arc','preserve_acc','region_preserve','bg_psnr']))
                for a,z in data.items():
                    z.sort()
                    if len(ns[a])!=1 or len(set(p[0] for p in z))!=len(z):raise ValueError('duplicate scales or variable counts')
                    if any(not np.isfinite(p[:3]).all() for p in z):raise ValueError('missing accuracy or ArcFace')
                    n=next(iter(ns[a]))
                    if n<=0 or n!=counts.get(a,100 if panel=='b' else n):raise ValueError('different sample counts for '+a)
                for a,z in data.items():
                    counts[a]=next(iter(ns[a]))
                    supp.append([panel,label,a,counts[a],*[cross([p[:3] for p in z],t)[1] for t in L]])
                def metric(t,j):
                    v=[cross([(p[0],p[1],p[j]) for p in data[a]],t)[1] for a in attrs]
                    return float(np.mean(v)) if all(x is not None and math.isfinite(x) for x in v) else None
                values=[metric(t,2) for t in L]
                if not any(v is not None for v in values):log(panel,key,'per-attribute only');continue
                rows.append([label,*values])
                ax.plot(L,[np.nan if x is None else x for x in values],label=label,marker='os^DvPX*'[len(rows)%8],lw=2 if key in ('sdflow5','g1') else 1.3)
                if metric(target,2) is None:
                    log(panel,key,'cannot match',target)
                    panels[panel].append([label]+[None]*7);continue
                def pct(x):return None if x is None else 100*x
                row=[label+' ~',target,metric(target,2),pct(metric(target,3)),pct(metric(target,4)),None,None,metric(target,5)]
                panels[panel].append(row)
                run=ref if key=='ours_nocr' else host
                if not run:continue
                kind=dict(sdflow5='sdflow',idstyle_learnable='idstyle',ours_nocr='model',g1='model').get(key,key)
                extra=['--sdflow_ckpt_dir',os.getenv('SDF','output/sdflow_original_5attr/save_models'),'--sdflow_step',os.getenv('SDF_STEP','17549'),
                     '--sdflow_attrs','15','20','39','31','5','--idstyle_dir','output/baselines/idstyle_learnable','--plugen_others',cfg.get('plugen_others') or 'encoded']
                images=key in ('hedit','flowedit','kflowedit','fluxspace','latref','magicface')
                suffix=''
                if images:
                    kind='images';d=Path(cfg.get('images_dir') or O/key)
                    if not (d/'edits').is_dir():d=O/key
                    if not (d/'edits').is_dir():log(panel,key,'missing PNG directory');continue
                    suffix=':'+str(d)
                dst=out/(panel+'_'+key)
                cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker','--checkpoint_dir',str(run[0]),'--step',str(run[1]),*base,*extra,
                     '--target_acc',str(target),'--only_attrs',*map(str,[15,20,39,31,5][:len(attrs)]),'--method_spec',f'{key}:{kind}:{path}{suffix}','--out_dir',str(dst)]
                jobs.append((panel,cmd,dst,row,label,images,attrs,counts.copy()))
            except Exception as e:log(panel,key,'skipped',e)
        if rows:
            table(out,'Table2'+panel,f'Table 2{panel}.   Identity–Accuracy Trade-off',['Method']+[f'{t}%' for t in L],rows,
                'ArcFace, per-attribute interpolation then macro average. No extrapolation. '+', '.join(attrs),['.4f']*7)
            ax.set(xticks=L,xlabel='Editing accuracy (R50, %)',ylabel='ArcFace cosine similarity')
            ax.legend(loc='center left',bbox_to_anchor=(1,0.5),frameon=False);ax.grid(alpha=.2);fig.tight_layout()
            for ext in ['pdf','png']:fig.savefig(out/f'Tradeoff_{panel}.{ext}',dpi=260)
        plt.close(fig);draw(panel)
    write(out/'supplement.csv',['panel','method','attribute','n',*L],supp)
    pack()
    if not preview:
        for panel,cmd,dst,row,label,images,attrs,counts in jobs:
            log('Measuring',dst)
            try:
                with dst.with_suffix('.log').open('w') as f:
                    subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
                r=json.loads((dst/'metrics.json').read_text())
                if any(r[a]['n']!=counts[a] for a in attrs):raise ValueError('matched count mismatch')
                v=[float(np.mean([r[a][k] for a in attrs])) for k in ['acc','id','pres','rp','lpips','fid','bg']]
                row[:]=[label+(' *' if images else ''),100*v[0],v[1],100*v[2],100*v[3],*v[4:]]
                draw(panel)
            except Exception as e:
                log(dst,'incomplete:',e)
                if dst.with_suffix('.log').exists():log(dst.with_suffix('.log').read_text(errors='replace')[-450:])
            pack()
    log('Measured rows',sum(not r[0].endswith('~') and r[1]!=None for rows in panels.values() for r in rows),'See status and table markers.',out.with_suffix('.zip'))
    pack()
if __name__=='__main__':
    if sys.argv[1:2]==['--worker']:evaluate(sys.argv[2:])
    else:main()
