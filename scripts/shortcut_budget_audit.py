"""Male-only development diagnostic for SDFlow. No training or test-set selection.

    python -u -m scripts.shortcut_budget_audit --checkpoint_dir <run> --step 130000

Uses the same bank_edit, layer splices and CIELAB conversion as shortcut_guard, but matches R50 accuracy
in each edit direction separately (shortcut_guard merges add and remove before it matches).
The fixed-scale preview is NOT matched-accuracy evidence.

Skin colour is measured twice. skin DE uses every skin pixel, and BiSeNet counts a beard as skin, so
shaving a man changes it without any change of skin tone. upper DE only uses skin above the source's
nose tip (cheeks, forehead): read that one. nobeard DE is skin DE on sources both judges call beardless.

contrasts.csv: paired differences at matched R50 with 95% intervals. Whole faces are resampled and the
matching strength is found again each time. unreachable = share of resamples that never reach the target.
"""
import csv
import hashlib
import json
import os
import random
import warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

from scripts.shortcut_guard import by_layer, lab

VARIANTS = ('base', 'bank', 'cut8', 'swap8', 'cut10', 'swap10')
SCALES = (.2, .4, .6, .8, 1., 1.25, 1.5, 2.)
CONTRASTS = (('cut8', 'base'), ('cut10', 'base'), ('swap8', 'base'), ('swap10', 'base'),
             ('swap8', 'cut8'), ('swap10', 'cut10'), ('bank', 'base'))
COMPARED = ('r18', 'arc', 'vivid', 'skin_de', 'upper_de', 'nobeard_de', 'bg_de')
REGIONS = ('lip_de', 'skin_de', 'upper_de', 'nobeard_de', 'bg_de')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for buf in iter(lambda: f.read(1048576), b''):
            h.update(buf)
    return h.hexdigest()


def write(path, rows):
    if not rows:
        return
    with path.open('x', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: ('' if isinstance(v, (float, np.floating)) and not np.isfinite(v)
                            else v) for k, v in r.items()})


def mean(x):
    a = np.asarray(x, float)
    return float(a[np.isfinite(a)].mean()) if np.isfinite(a).any() else np.nan


def crossing(rows, t):
    pts = sorted(rows, key=lambda x: x['strength'])
    for i, b in enumerate(pts):
        if b['r50'] == t:
            return b, b, 0.
        if b['r50'] > t:
            if i == 0:
                return None
            a = pts[i-1]
            return a, b, (t-a['r50'])/(b['r50']-a['r50'])
    return None


def summarize(rows, q):
    sets = defaultdict(list)
    for x in rows:
        x['vivid'] = float(x['lip_a'] > q) if np.isfinite(x['lip_a']) else np.nan
        sets[x['direction'], x['strength'], x['face']].append(x)
    groups = defaultdict(list)
    for (direction, strength, face), obs in sorted(sets.items()):
        if sorted(x['variant'] for x in obs) != sorted(VARIANTS):
            raise ValueError('Variant coverage differs')
        for k in REGIONS:
            flag = all(np.isfinite(x[k]) for x in obs)
            for x in obs:
                x[k + '_common'] = int(flag)
        for x in obs:
            groups[direction, x['variant'], strength].append(x)
    out = []
    for (d, v, s), a in sorted(groups.items()):
        r = dict(direction=d, variant=v, strength=s, n=len(a))
        for k in ('r50', 'r18', 'arc', 'earring_change', 'beard_gone', 'edit_norm'):
            r[k] = mean([x[k] for x in a])
        r['n_beard'] = sum(np.isfinite(x['beard_gone']) for x in a)
        for key, metrics in [('lip_de', ['vivid','lip_de','lip_a','delta_a']),
                             ('skin_de', ['skin_de','skin_L','abs_L','skin_b','abs_b']),
                             ('upper_de', ['upper_de']), ('nobeard_de', ['nobeard_de']),
                             ('bg_de', ['bg_de','bg_fraction'])]:
            valid = [x for x in a if x[key + '_common']]
            r['n_'+key] = len(valid)
            r['own_'+key] = sum(np.isfinite(x[key]) for x in a)
            for k in metrics:
                r[k] = mean([x[k] for x in valid])
        out.append(r)
    return out


def report(curves, q):
    text = ['# Male development audit', '',
            'R50 matched separately by direction. Lip a* P95 = %.4f. Rates in %%, Arc vs recon.' % q,
            'Values are interpolated estimates. Counts are common valid counts at the two endpoints.',
            'No extrapolation. Images are at fixed scale 1.0. See curves.csv for measured rows.']
    for direction in ('remove', 'add'):
        text += ['', '## '+direction, '',
                 '|R50|variant|scale|r18 %|Arc|vivid %|skin DE|upper DE|nobeard DE|abs L|abs b|bg DE|lip n|skin n|upper n|N|',
                 '|'+'---|'*16]
        for target in (.90, .80):
            for variant in VARIANTS:
                p = crossing([x for x in curves if x['direction']==direction and
                              x['variant']==variant], target)
                cells = [f'{target:.0%}', variant]
                if p is None:
                    cells += ['NA']*14
                else:
                    a,b,w = p
                    for k in ('strength','r18','arc','vivid','skin_de','upper_de',
                              'nobeard_de','abs_L','abs_b','bg_de'):
                        val = ((1-w)*a[k]+w*b[k])*(100 if k in ('r18','vivid') else 1)
                        cells.append(f'{val:.4f}' if np.isfinite(val) else 'NA')
                    cells += [str(a[k])+'/'+str(b[k]) for k in ('n_lip_de','n_skin_de','n_upper_de')]+[str(a['n'])]
                text.append('| '+' | '.join(cells)+' |')
    return '\n'.join(text)+'\n'


def matched(r50, values, target):
    """crossing() on arrays: r50 (scales,), values (scales, metrics). None if the target is not covered."""
    hit = np.flatnonzero(r50 >= target)
    if not len(hit):
        return None
    i = hit[0]
    if r50[i] == target:
        return values[i]
    if i == 0:
        return None
    w = (target-r50[i-1])/(r50[i]-r50[i-1])
    return (1-w)*values[i-1]+w*values[i]


def contrasts(rows, n_boot=2000, seed=1, targets=(.90, .80)):
    """Paired differences with 95% intervals. Needs the columns summarize() adds."""
    out = []
    for direction in ('remove', 'add'):
        sub = [x for x in rows if x['direction']==direction]
        if not sub:
            continue
        faces = {f: i for i,f in enumerate(sorted({x['face'] for x in sub}))}
        scales = sorted({x['strength'] for x in sub})
        x = np.full((len(VARIANTS),len(scales),len(COMPARED)+1,len(faces)),np.nan)
        for r in sub:
            row = [r['r50']]
            for k in COMPARED:
                common = {'vivid':'lip_de'}.get(k,k)
                row.append(r[k] if r.get(common+'_common',1) else np.nan)
            x[VARIANTS.index(r['variant']),scales.index(r['strength']),:,faces[r['face']]] = row
        ok = np.isfinite(x)
        filled = np.where(ok,x,0.)
        rng = np.random.default_rng(seed)
        # row 0 is the sample itself; every other row counts how often each face was drawn
        W = np.vstack([np.ones(len(faces)),rng.multinomial(len(faces),np.full(len(faces),1/len(faces)),n_boot)])
        with np.errstate(invalid='ignore',divide='ignore'):
            avg = np.einsum('vsmf,bf->bvsm',filled,W,optimize=True)/np.einsum('vsmf,bf->bvsm',ok*1.,W,optimize=True)
        for t in targets:
            at = np.full((len(W),len(VARIANTS),len(COMPARED)),np.nan)
            for b in range(len(W)):
                for v in range(len(VARIANTS)):
                    m = matched(avg[b,v,:,0],avg[b,v,:,1:],t)
                    if m is not None:
                        at[b,v] = m
            for a,c in CONTRASTS:
                i,j = VARIANTS.index(a),VARIANTS.index(c)
                diff = at[:,i]-at[:,j]
                missed = float(np.isnan(at[1:,[i,j]]).all(2).any(1).mean())
                for k,name in enumerate(COMPARED):
                    boot = diff[1:,k][np.isfinite(diff[1:,k])]
                    ok_ci = np.isfinite(diff[0,k]) and len(boot)>=.5*n_boot
                    lo,hi = np.percentile(boot,[2.5,97.5]) if ok_ci else (np.nan,np.nan)
                    out.append(dict(direction=direction,r50=t,contrast=f'{a} - {c}',metric=name,
                                    difference=float(diff[0,k]),low=float(lo),high=float(hi),
                                    unreachable=missed,n_faces=len(faces)))
    return out


def contrast_table(result, target=.90):
    """The remove / add tables of contrasts() at one target. * = the interval excludes 0."""
    text = ['', '# Paired differences at R50 %.0f%%, 95%% interval' % (100*target), '',
            'r18 and vivid in points. DE: smaller is better. * = the interval excludes 0.']
    for direction in ('remove', 'add'):
        rows = [x for x in result if x['direction']==direction and x['r50']==target]
        if not rows:
            continue
        text += ['', '## %s (%d faces)' % (direction,rows[0]['n_faces']), '',
                 '|contrast|'+'|'.join(COMPARED)+'|unreachable %|', '|'+'---|'*(len(COMPARED)+2)]
        for a,c in CONTRASTS:
            group = {x['metric']:x for x in rows if x['contrast']==f'{a} - {c}'}
            cells = []
            for k in COMPARED:
                x,scale,nd = group[k],100 if k in ('r18','vivid') else 1,3 if k=='arc' else 1
                if not np.isfinite(x['difference']):
                    cells.append('NA')
                    continue
                cell = f"{x['difference']*scale:+.{nd}f}"
                if np.isfinite(x['low']):
                    cell += f" [{x['low']*scale:+.{nd}f}, {x['high']*scale:+.{nd}f}]"
                    cell += '*' if x['low']*x['high']>0 else ''
                cells.append(cell)
            text.append(f'| {a} - {c} | '+' | '.join(cells)+f" | {100*group['arc']['unreachable']:.0f} |")
    return '\n'.join(text)+'\n'


def budget_check(rows, tau=3.):
    """Find a constant with the SAME mean hinge. Diagnostic only, no training."""
    pairs = defaultdict(dict)
    for x in rows:
        if x['direction']=='remove' and x['strength']==1.:
            pairs[x['face']][x['variant']] = x
    result = []
    for k in ('lip_de', 'skin_de', 'upper_de'):
        data = [(p['base'][k],p['bank'][k]) for p in pairs.values()
                if np.isfinite(p['base'][k]) and np.isfinite(p['bank'][k])]
        if not data:
            continue
        f,b = np.array(data).T
        h = np.maximum(0.,f-b-tau)
        lo,hi = 0.,float(f.max())
        for _ in range(60):
            mid = .5*(lo+hi)
            if np.maximum(0.,f-mid).mean() > h.mean():
                lo = mid
            else:
                hi = mid
        c = np.maximum(0.,f-hi)
        result.append(dict(region=k, n=len(f), tau=tau, mean_hinge=h.mean(),
            constant_same_hinge=hi, constant_mean_hinge=c.mean(),
            bank_activation=(h>1e-7).mean(), constant_activation=(c>1e-7).mean(),
            unequal_activation=((h>1e-7)!=(c>1e-7)).mean(),
            mean_abs_penalty_difference=np.abs(h-c).mean(), bank_over_flow=(b>f).mean()))
    return result


def region(c, mask):
    n = mask.sum((1,2))
    avg = (c*mask[:,None]).sum((2,3))/n.clamp_min(1)[:,None]
    return avg.masked_fill((n<30)[:,None], float('nan')), n


def above_nose_tip(seg):
    """Rows above the lowest nose pixel, (B, H, W). Nothing where no nose is visible."""
    nose = (seg==10).any(2)
    rows = torch.arange(seg.shape[1],device=seg.device)
    tip = torch.where(nose,rows,torch.full_like(rows,-1)).amax(1)
    return (rows[None]<tip[:,None])[:,:,None].expand_as(seg)


def replay_error(a, b):
    """Largest difference of two edits over the faces, relative to the size of the edit."""
    return float(((a-b).flatten(1).norm(dim=1)/a.flatten(1).norm(dim=1).clamp_min(1e-8)).max())


REPLAY_TOLERANCE = 1e-3


def main():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    torch.backends.cudnn.benchmark = False
    # warn_only: older torch versions lack a deterministic CUDA version of some operators and would stop
    # the run there. They are printed and listed in run.json (not_deterministic) instead.
    torch.use_deterministic_algorithms(True,warn_only=True)
    import torchvision.transforms as T
    from torch.utils.data import DataLoader, Subset
    import evaluation.evaluate_sdflow as E
    from models.arcface import ArcFaceJudge
    from models.dataset import SDFlowDataset
    from common.face_parser import FaceParser
    from scripts.editing_curves import parse_seg
    from scripts.phase1_5 import reserve_output, sheet
    p = E.build_parser()
    p.add_argument('--arcface_weights', default='./data/model_ir_se50.pth')
    p.set_defaults(step=130000, independent_attr_weights='./data/r50_celebahq_eval.pth',
                   independent_attr_backbone='r50')
    args = E.apply_run_config(p.parse_args())
    if args.sample_offset != 0 or args.num_samples != 500 or args.step != 130000:
        p.error('This audit is fixed to development rows 0:500 and step 130000')
    if args.preserve_boundaries or args.id_project_gamma > 0:
        p.error('Disable other projections for this comparison')
    root = Path(args.checkpoint_dir)
    E._RESIZE_MODE = args.eval_resize
    prior, cond, G, idnet, _, _, bank = E.load_models(args)
    if bank is None:
        raise RuntimeError('Use the bank-trained final256fix checkpoint, not B0')
    weights = [Path(E._ckpt_path(str(root), key, args.step))
               for key in ('prior','conditioner','direction_bank')]
    hashes = {str(path):digest(path) for path in [root/'config.json', *weights, Path(__file__),
              Path(args.index_file), Path(args.direction_bank_path)]}
    _, _, _, r50, _, r18 = E.build_optional_judges(args,args.attribute_index,idnet)
    if r50 is None or r18 is None:
        raise RuntimeError('R50 and r18 weights required')
    arc = ArcFaceJudge(args.arcface_weights)
    parser = FaceParser(weights_path=args.face_parser_weights).cuda().eval()
    li = args.attribute_index.index(20)
    out = reserve_output(root/'appearance_budget_dev')
    print('Output:',out,flush=True)
    tf = T.Compose([T.ToTensor(),T.Resize((args.img_size,args.img_size)),T.Normalize(mean=.5,std=.5)])
    ds = SDFlowDataset(index_file=args.index_file,image_root=args.image_root,latents_file=args.latent_file,
                       preds_file=args.preds_file,train=False,transform=tf)
    if len(ds)<500:
        raise ValueError('Development split too small')
    loader = DataLoader(Subset(ds,range(500)),batch_size=args.batch,num_workers=0,shuffle=False)

    def render(w):
        y = G([w],input_is_latent=True,randomize_noise=False)[0].clamp(-1,1)
        return E.resize_for_judge(y,(256,256))

    def read(x,upper=None):
        s = parse_seg(parser,x)[:,0]
        c = lab(x)
        lip,nl = region(c,(s==12)|(s==13))
        skin,ns = region(c,s==1)
        upper = above_nose_tip(s) if upper is None else upper    # the source's line for its edits too
        up,_ = region(c,(s==1)&upper)
        return (torch.sigmoid(r50(x)[0])[:,:40],r18.scores(x)[:,:40],arc.extract(x),
                s,c,lip,skin,nl,ns,up,upper)

    def proposal(w,a,sc,d):
        target = a.clone()
        target[:,li] = E.edited_attr_value(a[:,li],sc,20,direction=d)
        old_mode, old_mix = bank.bank_mode, bank.bank_mix
        try:
            bank.set_mode('replace')
            z = bank(torch.zeros_like(w),target-a,attr_idx=torch.full((len(w),),li,device=w.device,
                     dtype=torch.long),latent=w,route_scores=a)
        finally:
            bank.set_mode(old_mode)
            bank.set_mix(old_mix)
        return E.cap_delta_norm(z[0] if isinstance(z,tuple) else z,E._FINAL_DELTA_MAX_NORM)

    def flow_edit(w,a,h,sc,d):
        # Each ODE solve draws a random probe for log p, which also enters the solver's step size. The same
        # seed for every call gives the same probe, so an edit can be repeated.
        torch.manual_seed(1)
        return E.bank_edit(prior,bank,w,a,h,li,sc,20,d)[0]

    rows, ref, preview, offset = [], [], [], 0
    replay = None
    with torch.no_grad(), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for img,w,_ in loader:
            w = w.cuda()
            _,h,a = cond.make_condition(img.cuda(),w,idnet)
            src = render(w)
            f,r,ident,seg,c,lip,skin,nl,ns,up,upper = read(src)
            add = (f[:,20]<.35)&(r[:,20]<.35)
            remove = (f[:,20]>.65)&(r[:,20]>.65)
            ref.extend(lip[add,1].cpu().tolist())
            d = torch.where(f[:,20]>.5,-1.,1.)
            ids = torch.where(add|remove)[0].tolist()
            if not ids:
                offset += len(w)
                continue
            for sc in SCALES:
                delta = flow_edit(w,a,h,sc,d)
                b = proposal(w,a,sc,d)
                if replay is None and sc==1.:
                    replay = dict(flow=replay_error(delta,flow_edit(w,a,h,sc,d)),
                                  bank=replay_error(b,proposal(w,a,sc,d)))
                    print('Repeating the first edits, relative difference:',replay,flush=True)
                    if not max(replay.values())<=REPLAY_TOLERANCE:
                        raise RuntimeError(f'First paired replay differs by more than {REPLAY_TOLERANCE}: {replay}')
                pictures = {'recon':src}
                for v in VARIANTS:
                    dz = delta if v=='base' else by_layer(v,delta,b)
                    x = render(w+dz)
                    if sc==1.:
                        pictures[v] = x
                    ff,rr,ii,ss,cc,ll,sk,nn,mm,uu,_ = read(x,upper)
                    bg = (seg==0)&(ss==0)
                    bg_n = bg.sum((1,2))
                    bg_de = ((cc-c).norm(dim=1)*bg).sum((1,2))/bg_n.clamp_min(1)
                    bg_de = bg_de.masked_fill(bg_n<30,float('nan'))
                    beard = (f[:,24]<.35)&(r[:,24]<.35)
                    shaven = (f[:,24]>.65)&(r[:,24]>.65)
                    gone = ((ff[:,24]>.5)&(rr[:,24]>.5)).float().masked_fill(~beard,float('nan'))
                    metrics = dict(r50=(d*(ff[:,20]-.5)>0).float(),r18=(d*(rr[:,20]-.5)>0).float(),
                        arc=(ident*ii).sum(1),earring_change=((ff-f+rr-r)*.5)[:,34],beard_gone=gone,
                        edit_norm=dz.flatten(1).norm(dim=1),lip_a=ll[:,1],delta_a=(ll-lip)[:,1],
                        lip_de=(ll-lip).norm(dim=1),skin_de=(sk-skin).norm(dim=1),
                        upper_de=(uu-up).norm(dim=1),
                        nobeard_de=(sk-skin).norm(dim=1).masked_fill(~shaven,float('nan')),
                        skin_L=(sk-skin)[:,0],abs_L=(sk-skin)[:,0].abs(),
                        skin_b=(sk-skin)[:,2],abs_b=(sk-skin)[:,2].abs(),
                        bg_de=bg_de,bg_fraction=bg.float().mean((1,2)),
                        src_lip_px=nl,lip_px=nn,src_skin_px=ns,skin_px=mm)
                    packed = torch.stack(list(metrics.values()),1).cpu().tolist()
                    for j in ids:
                        rows.append(dict(face=offset+j,direction='remove' if bool(remove[j]) else 'add',
                                   strength=sc,variant=v,**dict(zip(metrics,packed[j]))))
                if sc==1.:
                    for j in ids:
                        if len(preview)<8 and bool(remove[j]):
                            preview.append((offset+j,{k:z[j].cpu().clone() for k,z in pictures.items()}))
            offset += len(w)
            print(offset,'/ 500',flush=True)
    unstable = sorted({str(x.message).splitlines()[0][:300] for x in caught if 'determinis' in str(x.message)})
    for x in unstable:
        print('[WARN] not deterministic on this torch version:',x)
    ref = np.asarray(ref)
    ref = ref[np.isfinite(ref)]
    if not len(ref) or not preview:
        raise RuntimeError('Missing reference or Male-remove group')
    q = float(np.percentile(ref,95))
    curves = summarize(rows,q)
    write(out/'cases.csv',rows)
    write(out/'curves.csv',curves)
    write(out/'budget_check.csv',budget_check(rows))
    paired = contrasts(rows)
    write(out/'contrasts.csv',paired)
    text = report(curves,q)+contrast_table(paired)
    (out/'report.md').write_text(text,encoding='utf8')
    sheet({k:[a[k] for _,a in preview] for k in preview[0][1]},
          [i for i,_ in preview],'Male remove / scale 1.0 / fixed strength').save(out/'Male.png')
    import subprocess
    try:
        revision = subprocess.check_output(['git','rev-parse','HEAD'],stderr=subprocess.DEVNULL,text=True).strip()
    except (OSError,subprocess.SubprocessError):
        revision = None
    info = dict(seed=1, args=vars(args),revision=revision, data='heldout[0:500] development only', step=args.step,
        bank_mode=bank.bank_mode,bank_mix=bank.bank_mix,ref_n=len(ref),vivid_q95=q,
        scales=SCALES, torch=str(torch.__version__),hashes=hashes,first_pair_replay_error=replay,not_deterministic=unstable,
        cases_sha256=digest(out/'cases.csv'), files=list(ds.image_list[:500]))
    (out/'run.json').write_text(json.dumps(info,indent=2,default=str),encoding='utf8')
    print(text)
    print('Finished:',out)


if __name__ == '__main__':
    main()
