"""Male-only development diagnostic for SDFlow. No training or test-set selection.

    python -u -m scripts.softcut10_wsl --checkpoint_dir <run> --step 130000

Adapted from scripts/shortcut_budget_audit.py and scripts/shortcut_guard.py.
Only attenuate delta[:,10:] at inference, after the original edit. No norm rescaling.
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

import zipfile

def lab(img):
    """CIELAB (D65) of [-1, 1] sRGB images, (B, 3, H, W)."""
    c = ((img.float() + 1) / 2).clamp(0, 1)
    c = torch.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    m = c.new_tensor([[.4124564, .3575761, .1804375], [.2126729, .7151522, .0721750], [.0193339, .1191920, .9503041]])
    x = torch.einsum('ij,bjhw->bihw', m, c) / c.new_tensor([.95047, 1., 1.08883])[None, :, None, None]
    f = torch.where(x > .008856, x.clamp_min(1e-9) ** (1 / 3), 7.787 * x + 16 / 116)
    return torch.stack((116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])), 1)


ALPHAS = {'base':1., 'soft75':.75, 'soft50':.50, 'soft25':.25, 'cut10':0.}
VARIANTS = tuple(ALPHAS)
SCALES = (.2, .4, .6, .8, 1., 1.25, 1.5, 2.)
CONTRASTS = tuple((v,'base') for v in VARIANTS[1:]) + tuple((v,'cut10') for v in VARIANTS[1:-1])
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
    text = ['# SoftCut10 / Male development audit', '',
            'R50 matched separately by direction. Fixed Phase 1 lip a* threshold = %.4f. Rates in %%, Arc vs recon.' % q,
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


def attenuate(delta, alpha):
    if delta.ndim != 3 or delta.shape[1] != 18 or not 0 <= alpha <= 1:
        raise ValueError("Expected [B,18,D] and alpha in [0,1]")
    if alpha == 1:
        return delta
    late = delta[:,10:]
    tail = late * alpha if alpha else torch.zeros_like(late)
    return torch.cat((delta[:,:10],tail),dim=1)


def check_endpoints(path, rows, q, n):
    """Compare raw cases, independent of changes to the common colour masks."""
    if not path.is_file():
        return 'UNVERIFIED: no Phase 1 cases.csv. Compare the two endpoints manually.'
    fields = ('r50','r18','arc','lip_a','skin_de','upper_de','bg_de','edit_norm')
    def key(row):
        return (row['direction'],int(row['face']),float(row['strength']),row['variant'])
    def number(v):
        return float(v) if v not in ('',None) else np.nan
    def index(rs):
        data = {}
        for r in rs:
            if r['variant'] not in ('base','cut10'):
                continue
            k = key(r)
            if k in data:
                raise ValueError('duplicate key %s' % (k,))
            data[k] = [number(r[f]) for f in fields]
        return data
    try:
        with path.open(newline='',encoding='utf-8-sig') as f:
            past = index(csv.DictReader(f))
        now = index(rows)
        past = {k:v for k,v in past.items() if k[1] < n}
        if not now or past.keys()!=now.keys():
            return f'CHECK: {len(past.keys() ^ now.keys())} unmatched endpoint keys.'
        old = np.array([past[k] for k in sorted(now)])
        new = np.array([now[k] for k in sorted(now)])
        same = (old == new) | (np.isnan(old) & np.isnan(new))
        bad = (~same).sum(axis=0)
        notes = []
        for col, count in enumerate(bad):
            if count:
                delta = np.abs(old[:,col]-new[:,col])
                valid = delta[np.isfinite(delta)]
                peak = float(valid.max()) if len(valid) else np.nan
                notes.append(f'{fields[col]}={count} (max finite gap {peak:.6g})')
        manifest = path.with_name('run.json')
        if manifest.is_file():
            prev = json.loads(manifest.read_text(encoding='utf8'))
            if 'vivid_q95' in prev and round(float(prev['vivid_q95']),4) != q:
                notes.append('vivid threshold changed')
            if 'cases_sha256' in prev and digest(path) != prev['cases_sha256']:
                notes.append('previous CSV hash mismatch')
        if notes:
            return 'CHECK: mismatched values in '+str(len(now))+' endpoint rows: '+', '.join(notes)
        return f'MATCH: {len(now)} paired endpoint rows agree exactly on '+', '.join(fields)+'.'
    except (ValueError, TypeError, OSError, KeyError, csv.Error) as exc:
        return f'UNVERIFIED: could not compare prior cases ({exc}).'


def pack(out):
    # Stable archive order, timestamps and permissions. Keep paths and file names in run.json local.
    with zipfile.ZipFile(out/'softcut10_wsl_results.zip','x') as z:
        for name in ('report.md','curves.csv','contrasts.csv','cases.csv','Male.png','checks.json'):
            item = zipfile.ZipInfo(name)
            item.compress_type = zipfile.ZIP_DEFLATED
            item.external_attr = 0o600 << 16
            z.writestr(item,(out/name).read_bytes())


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
    p.add_argument('--phase1_cases', help='Optional explicit path to the original Phase 1 cases.csv')
    if '--arcface_weights' not in p._option_string_actions:
        p.add_argument('--arcface_weights', default='./data/model_ir_se50.pth')
    p.set_defaults(batch=1,num_samples=64,step=130000, independent_attr_weights='./data/r50_celebahq_eval.pth',
                   independent_attr_backbone='r50')
    args = E.apply_run_config(p.parse_args())
    n = args.num_samples
    if args.sample_offset != 0 or not 1 <= n <= 500 or args.step != 130000 or args.batch < 1:
        p.error('Use --batch >= 1, --num_samples 1..500, offset 0, step 130000')
    if args.preserve_boundaries or args.id_project_gamma > 0:
        p.error('Disable other projections for this comparison')
    root = Path(args.checkpoint_dir)
    phase1 = Path(args.phase1_cases) if args.phase1_cases else root/'appearance_budget_dev'/'cases.csv'
    if args.phase1_cases and not phase1.is_file():
        p.error(f'No Phase 1 file at {phase1}')
    if not (root/'config.json').is_file():
        p.error('Pass the run directory containing config.json, one level above save_models')
    E._RESIZE_MODE = args.eval_resize
    if torch.cuda.is_available():
        free,total=torch.cuda.mem_get_info()
        print(f'{torch.cuda.get_device_name()} | free {free/2**30:.2f} / {total/2**30:.2f} GiB',flush=True)
        torch.cuda.reset_peak_memory_stats()
    prior, cond, G, idnet, teacher, attr_idx, bank = E.load_models(args)
    del teacher, attr_idx
    if bank is None:
        raise RuntimeError('Use the bank-trained final256fix checkpoint, not B0')
    if not (bank.bank_mode=='prior' or (bank.bank_mode=='anneal' and bank.bank_mix==0.)):
        raise RuntimeError(f'Expected pure Flow baseline. Check Phase 1 run.json: mode={bank.bank_mode}, mix={bank.bank_mix}')
    weights = [Path(E._ckpt_path(str(root), key, args.step))
               for key in ('prior','conditioner','direction_bank')]
    hashes = {str(path):digest(path) for path in [root/'config.json', *weights, Path(__file__),
              Path(args.index_file), Path(args.direction_bank_path)]}
    # Same two judges as upstream, without eagerly constructing unused evaluators.
    r50 = E.AttributeClassifier(backbone=args.independent_attr_backbone)
    r50.load_state_dict(E.load_network(args.independent_attr_weights))
    r50.to('cuda').eval().requires_grad_(False)
    r18 = E.CelebAAttrClassifierJudge(args.celeba_attr_judge_weights,'cuda')
    arc = ArcFaceJudge(args.arcface_weights)
    parser = FaceParser(weights_path=args.face_parser_weights).cuda().eval()
    li = args.attribute_index.index(20)
    out = reserve_output(root/'softcut10_wsl_dev')
    print('Output:',out,flush=True)
    tf = T.Compose([T.ToTensor(),T.Resize((args.img_size,args.img_size)),T.Normalize(mean=.5,std=.5)])
    ds = SDFlowDataset(index_file=args.index_file,image_root=args.image_root,latents_file=args.latent_file,
                       preds_file=args.preds_file,train=False,transform=tf)
    if len(ds)<n:
        raise ValueError('Development split too small')
    loader = DataLoader(Subset(ds,range(n)),batch_size=args.batch,num_workers=0,shuffle=False)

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
                if not torch.isfinite(delta).all():
                    raise RuntimeError(f'Non-finite delta at offset {offset}, strength {sc}')
                if replay is None and sc==1.:
                    again = flow_edit(w,a,h,sc,d)
                    replay = torch.equal(delta,again) and torch.equal(render(w+delta),render(w+again))
                    if not replay:
                        raise RuntimeError('First edit or rendered image changed on exact seeded replay. Check CUDA warnings and environment.')
                    print('First batch Flow and rendered image at scale 1.0 repeat exactly.',flush=True)
                pictures = {'recon':src}
                for v in VARIANTS:
                    dz = attenuate(delta, ALPHAS[v])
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
                                   strength=sc,variant=v,alpha=ALPHAS[v],**dict(zip(metrics,packed[j]))))
                if sc==1.:
                    for j in ids:
                        if len(preview)<8 and bool(remove[j]):
                            preview.append((offset+j,{k:z[j].cpu().clone() for k,z in pictures.items()}))
            offset += len(w)
            if torch.cuda.is_available() and (offset==len(w) or offset%8==0 or offset==n):
                print(f'Peak torch allocated/reserved: {torch.cuda.max_memory_allocated()/2**30:.2f}/{torch.cuda.max_memory_reserved()/2**30:.2f} GiB',flush=True)
            print(offset,'/',n,flush=True)
    unstable = sorted({str(x.message).splitlines()[0][:300] for x in caught if 'determinis' in str(x.message)})
    for x in unstable:
        print('[WARN] not deterministic on this torch version:',x)
    ref = np.asarray(ref)
    ref = ref[np.isfinite(ref)]
    if not preview:
        raise RuntimeError('No Male-remove cases in prefix. Try increasing --num_samples.')
    q = 41.9138  # fixed rounded Phase 1 threshold from the original report
    curves = summarize(rows,q)
    write(out/'cases.csv',rows)
    write(out/'curves.csv',curves)
    verification = check_endpoints(phase1,rows,q,n)
    print(verification,flush=True)
    paired = contrasts(rows)
    write(out/'contrasts.csv',paired)
    text = (f'# WSL pilot only | first {n} candidates | batch {args.batch} | compare within this run only\n\n'
            +report(curves,q)+contrast_table(paired)+contrast_table(paired,.80)
            +'\n## Reproduction\n\n'+verification+'\n\n'
            +'Alpha for W+ indices 10 to 17: '+str(ALPHAS)+'\n\n'
            +'First replay exact: '+str(replay)+'. Determinism warnings: '+str(len(unstable))+'\n'
            +'Colour metrics use the common valid masks in this run. Counts may differ from Phase 1.\n')
    (out/'report.md').write_text(text,encoding='utf8')
    sheet({k:[a[k] for _,a in preview] for k in preview[0][1]},
          [i for i,_ in preview],'Male remove / scale 1.0 / fixed strength').save(out/'Male.png')
    import subprocess
    try:
        revision = subprocess.check_output(['git','rev-parse','HEAD'],stderr=subprocess.DEVNULL,text=True).strip()
    except (OSError,subprocess.SubprocessError):
        revision = None
    info = dict(seed=1, args=vars(args),revision=revision, data=f'heldout[0:{n}] WSL pilot only', step=args.step,
        bank_mode=bank.bank_mode,bank_mix=bank.bank_mix,ref_n=len(ref),vivid_q95=q,
        scales=SCALES, torch=str(torch.__version__),hashes=hashes,alphas=ALPHAS,phase1=verification,first_replay_exact=replay,not_deterministic=unstable,
        cases_sha256=digest(out/'cases.csv'), files=list(ds.image_list[:n]))
    (out/'run.json').write_text(json.dumps(info,indent=2,default=str),encoding='utf8')
    checks = {k:info[k] for k in ('seed','step','bank_mode','bank_mix','ref_n','vivid_q95','scales','torch',
               'alphas','phase1','first_replay_exact','not_deterministic','cases_sha256','revision')}
    checks.update(num_candidates=n,batch=args.batch,pilot=True)
    checks['script_sha256'] = digest(Path(__file__))
    (out/'checks.json').write_text(json.dumps(checks,indent=2,default=str),encoding='utf8')
    pack(out)
    print(text)
    print('Results:',out/'softcut10_wsl_results.zip')
    print('Finished:',out)


if __name__ == '__main__':
    main()

