"""Run from d2f root. No training, no changes to the repo or checkpoints.
Python 3.10+. See --help. Matched operating points, not blind test-time tuning.
"""
import os, sys, argparse, math, csv, json, random, hashlib
from pathlib import Path
from collections import defaultdict
os.environ.setdefault("MPLBACKEND","Agg")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.path.insert(0,str(Path.cwd()))
import numpy as np

ATTR={15:"Eyeglasses",20:"Male",39:"Young",31:"Smiling",5:"Bangs"}
LEVELS=[40,50,60,70,80,90,95]
KEYS=["accuracy_pct","arcface","ap_pct","rp_pct","lpips","fid","bg_psnr_db"]
GRID=[[-1,-.75,-.5,-.25,0,.25,.5,1,1.5,2,3],
      [.1,.2,.3,.4,.5,.6,.8,.95,1,1.25,1.5,2]]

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
    fig,ax=plt.subplots(figsize=(13,2.65))
    ax.axis("off")
    fig.subplots_adjust(left=.02,right=.98,bottom=.02,top=.98)
    ax.text(.01,.92,title,fontsize=15,weight='bold',color='#183247',va='top')
    tab=ax.table(cellText=cells,colLabels=header,cellLoc='center',bbox=[.01,.225,.98,.55],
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

def ladder(out,curves,methods,note):
    import matplotlib.pyplot as plt
    rows=[]; details=[]
    for m in methods:
        r=[m]
        for t in LEVELS:
            pairs=[cross(curves[m,g],t) for g in ATTR]
            for g,(s,v) in zip(ATTR,pairs): details.append([m,ATTR[g],t,s,v])
            r.append(None if any(v is None for s,v in pairs) else float(np.mean([v for s,v in pairs])))
        rows.append(r)
    write(out/'table2_by_attr.csv',['method','attribute','R50_pct','strength','arcface'],details)
    table(out,'Table2','Table 2.   Identity–Accuracy Trade-off',
          ['Method']+[f'{t}%' for t in LEVELS],rows,
          note+'   /   ArcFace at matched R50 accuracy. Dash = incomplete five-attribute coverage.', ['.4f']*7)
    fig,ax=plt.subplots(figsize=(7.6,4.5))
    for row,c,marker in zip(rows,['#a65320','#00776e'],['s','o']):
        ax.plot(LEVELS,[np.nan if v is None else v for v in row[1:]],color=c,lw=2,marker=marker,label=row[0])
    ax.set(xticks=LEVELS,xlabel="Editing accuracy (R50, %)",ylabel="ArcFace cosine similarity")
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.22);ax.legend(frameon=False)
    fig.tight_layout()
    for fmt in ('pdf','png'):fig.savefig(out/('Tradeoff.'+fmt),dpi=300)
    plt.close(fig)

def from_csv(o,methods):
    curves=defaultdict(list); counts=defaultdict(set)
    for m,path in zip(methods,o.table2_only):
        with open(path,encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r['attribute'] not in ATTR.values():continue
                g=next(k for k,v in ATTR.items() if v==r['attribute'])
                pt=tuple(float(r[k]) for k in ['strength','target_success','id_arc'])
                if not all(map(math.isfinite,pt)):raise ValueError("Missing R50 or ArcFace")
                if any(p[0]==pt[0] for p in curves[m,g]):raise ValueError("Duplicate strength")
                curves[m,g].append(pt);counts[g].add(int(r['n']))
    for g in ATTR:
        if len(counts[g])!=1 or not all(curves[m,g] for m in methods):raise ValueError(f"Check faces/attributes for {ATTR[g]}")
    ladder(o.out,curves,methods,"CSV preview only, verify reference and sample IDs")

def run(o,methods):
    import torch
    from tqdm import tqdm
    import scripts.comparison_table as C
    import scripts.editing_curves as D
    from common.face_parser import FaceParser
    from common.region_stat_loss import dilate_mask
    E=C.E
    if not torch.cuda.is_available():raise SystemExit("CUDA required for evaluation")
    args=E.build_parser().parse_args(['--checkpoint_dir',str(o.run),'--step',str(o.step),
        '--independent_attr_weights','./data/r50_celebahq_eval.pth','--independent_attr_backbone','r50',
        '--eval_resize','nearest','--sample_offset',str(o.offset),'--num_samples',str(o.n),'--batch',str(o.batch)])
    args=E.apply_run_config(args);E._RESIZE_MODE=args.eval_resize
    arcfile='data/model_ir_se50.pth'
    files=[arcfile,args.face_parser_weights,args.celeba_attr_judge_weights,args.independent_attr_weights,
           str(o.run/'config.json'),*[str(o.sdf/f'{k}-{o.sdf_step:07d}') for k in ('labeldist','prior')]]
    missing=[str(x) for x in files if not x or not Path(x).is_file()]
    if missing:raise SystemExit('Missing files (check --run, --sdf, --sdf-step): '+str(missing))
    if list(args.attribute_index)!=list(ATTR):raise SystemExit(f"Expected attribute order {list(ATTR)}, got {args.attribute_index}")
    def seed(k):
        random.seed(k);np.random.seed(k);torch.manual_seed(k)
    seed(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    prior,cond,G,idnet,_,_,bank=E.load_models(args)
    _,_,lp,judge,_,r18=E.build_optional_judges(args,args.attribute_index,idnet)
    if any(x is None for x in (judge,r18,lp)):raise SystemExit('Need R50, R18 and AlexNet LPIPS')
    arc=C.ArcFaceJudge(arcfile)
    parser=FaceParser(weights_path=args.face_parser_weights).cuda().eval()
    inception=C.build_inception(True)
    if inception is None:raise SystemExit('FID unavailable. Check torchmetrics, torch-fidelity and Inception weights.')
    sdf=D.OfficialSDFlow(str(o.sdf),o.sdf_step,list(ATTR),img_size=256,backbone='auto')
    E.apply_ode_args(sdf.flow,args,'SDFlow')
    tf=C.T.Compose([C.T.ToTensor(),C.T.Resize((args.img_size,args.img_size)),C.T.Normalize(mean=.5,std=.5)])
    ds=C.SDFlowDataset(index_file=args.index_file,image_root=args.image_root,latents_file=args.latent_file,
         preds_file=args.preds_file,train=False,transform=tf)
    if len(ds)<o.n+o.offset:raise SystemExit('Not enough held-out faces')
    ids=range(o.offset,o.offset+o.n)
    loader=torch.utils.data.DataLoader(torch.utils.data.Subset(ds,ids),batch_size=o.batch,shuffle=False,num_workers=0)
    cfg={k:str(v) for k,v in vars(o).items()}
    cfg.update(attrs=ATTR,faces_sha256=hashlib.sha256(json.dumps([str(ds.image_list[i]) for i in ids]).encode()).hexdigest(),
        reference="recon",face_set="consensus",scales=GRID,seed=1,resize=args.eval_resize,
        ap="other 4 clear R50",region_tol=10,background="PSNR outside head",torch=torch.__version__)
    (o.out/'run.json').write_text(json.dumps(cfg,indent=2))
    def clear(z):return (z>D.CLEAR_HI)|(z<D.CLEAR_LO)
    def resize(x):return E.resize_for_judge(x,(256,256))
    def feat(x):return inception(x).reshape(len(x),2048)
    def segment(seg,other,classes,dil):
        return 1.-dilate_mask(torch.maximum(D.class_mask(seg,classes),D.class_mask(other,classes)),dil)
    def ratio(mask,x):
        n=mask.sum((1,2,3))
        return ((mask*x).sum((1,2,3))/n.clamp(min=1)).masked_fill(n<=100,float('nan'))
    rec=defaultdict(list); srcfeat=defaultdict(list);edfeat=defaultdict(list)
    scales={}; masks={}
    @torch.no_grad()
    def sweep(final):
        for bi,(img,w,_) in enumerate(tqdm(loader,desc='Table 1' if final else 'Table 2')):
            img,w=img.cuda(),w.cuda()
            _,identity,a=cond.make_condition(img,w,idnet)
            src=resize(G([w],input_is_latent=True,randomize_noise=False)[0].clamp(-1,1))
            p=torch.sigmoid(judge(src)[0])[:,:40]; q=r18.scores(src)[:,:40]
            sid=arc.extract(src)
            if final:
                seg=D.parse_seg(parser,src);fs=feat(src)
            for li,g in enumerate(ATTR):
                d=torch.where(p[:,g]>.5,-1.,1.)
                keep=clear(p[:,g])&clear(q[:,g])&((q[:,g]>.5)==(p[:,g]>.5))
                signature=(keep.tolist(),d.tolist())
                if not final:masks[bi,g]=signature
                elif masks[bi,g]!=signature:raise RuntimeError("Source mask or direction changed")
                if not keep.any():continue
                idx=keep.cpu().numpy()
                if final:srcfeat[g].append(fs[idx])
                other=[j for j in ATTR if j!=g]
                for mi,m in enumerate(methods):
                    for sc in ([scales[m,g]] if final else GRID[mi]):
                        seed(1+bi*20+li*2+mi)
                        if mi==0:
                            y=sdf.edit(G,img,w,g,d,sc)
                        else:
                            y=E.edit_single_attribute(prior,cond,G,idnet,img,w,a,identity,li,sc,bank,
                                attr_global_idx=g,bypass_glasses_direction_bank=args.bypass_glasses_direction_bank,
                                composite=False,direction=d)
                        e=resize(y);del y
                        ep=torch.sigmoid(judge(e)[0])[:,:40]
                        acc=torch.where(d<0,ep[:,g]<.5-args.success_margin,ep[:,g]>.5+args.success_margin)
                        values=[acc.float(),(sid*arc.extract(e)).sum(1)]
                        if final:
                            valid=clear(p[:,other])
                            same=((p[:,other]>.5)==(ep[:,other]>.5))&valid
                            ap=same.sum(1)/valid.sum(1).clamp(min=1)
                            es=D.parse_seg(parser,e)
                            region=segment(seg,es,*D.EDIT_REGIONS[g])
                            bg=segment(seg,es,D._HEAD,4)
                            rp=ratio(region,((src-e).abs().amax(1,keepdim=True)<=10/127.5).float())
                            psnr=10*torch.log10(4/ratio(bg,(src-e).square().mean(1,keepdim=True)).clamp(min=1e-10))
                            values.extend([ap,rp,lp(src,e).flatten(),psnr])
                            edfeat[m,g].append(feat(e)[idx])
                        rec[m,g,sc,final].append(torch.stack(values,1)[keep].cpu().numpy())
    sweep(False)
    curves=defaultdict(list);rows=[]
    for (m,g,sc,_),chunks in rec.items():
        vals=np.concatenate(chunks);acc,arcval=vals.mean(0,dtype=np.float64)
        if not np.isfinite([acc,arcval]).all():raise ValueError("Invalid curve")
        rows.append([m,ATTR[g],sc,len(vals),acc,arcval]);curves[m,g].append((sc,acc,arcval))
    write(o.out/'curves.csv',['method','attribute','strength','n','target_success','id_arc'],rows)
    if not o.smoke:ladder(o.out,curves,methods,f'{o.n} faces, offset {o.offset}, macro-5')
    for m in methods:
        for g in ATTR:
            scales[m,g]=cross(curves[m,g],o.target)[0]
    if o.smoke:
        for mi,m in enumerate(methods):
            for g in ATTR:scales[m,g]=[0.,1.][mi]
    missing=[(m,ATTR[g]) for (m,g),v in scales.items() if v is None]
    if missing:raise SystemExit(f'Table 2 saved. R50 {o.target}% unavailable for {missing}. See curves.csv. No extrapolation.')
    sweep(True)
    details=[];macro=[]
    for m in methods:
        group=[]
        for g in ATTR:
            sc=scales[m,g]; chunks=rec[m,g,sc,True]
            if not chunks or sum(map(len,chunks))<2:
                if o.smoke:continue
                raise ValueError(f"Not enough cases for FID: {ATTR[g]}")
            a=np.concatenate(chunks)
            if not np.isfinite(a[:,[0,1,2,4]]).all():raise ValueError("Non-finite scores")
            acc,ar,ap,rp,lpval,bg=np.nanmean(a,axis=0,dtype=np.float64)
            f=fid(np.concatenate(srcfeat[g]),np.concatenate(edfeat[m,g]))
            result=[100*acc,ar,100*ap,100*rp,lpval,f,bg]
            if not np.isfinite(result).all():raise ValueError(f"No valid masks or scores for {ATTR[g]}")
            details.append([m,ATTR[g],sc,len(a),np.isfinite(a[:,3]).sum(),np.isfinite(a[:,5]).sum(),*result])
            group.append(result)
        if len(group)==5:macro.append([m,*np.mean(group,axis=0)])
    write(o.out/'table1_by_attr.csv',['method','attribute','strength','n','n_rp','n_bg',*KEYS],details)
    if o.smoke:
        if not details:raise SystemExit("Smoke test needs more faces")
        print("Smoke OK. Ignore pilot scores.");return
    table(o.out,'Table1','Table 1.   Five-attribute face editing',
          ['Method','Acc. (%) ↑','ArcFace ↑','AP (%) ↑','RP (%) ↑','LPIPS ↓','FID ↓','BG-PSNR ↑'],macro,
          f'R50 target {o.target}%, measured accuracy shown. Macro-5, {o.n} faces. Reference: reconstruction. Background PSNR in dB.',
          ['.2f','.4f','.2f','.2f','.4f','.2f','.2f'])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=Path('output/SDFlow/g1_layer_gate'))
    p.add_argument('--step',type=int,default=100000)
    p.add_argument('--label',default='G1')
    p.add_argument('--sdf',type=Path,default=Path('output/sdflow_original_5attr/save_models'))
    p.add_argument('--sdf-step',type=int,default=17549)
    p.add_argument('--offset',type=int,default=500);p.add_argument('--n',type=int,default=500)
    p.add_argument('--batch',type=int,default=2);p.add_argument('--target',type=int,default=90)
    p.add_argument('--out',type=Path,default=Path('output/paper_g1_100k'))
    p.add_argument('--table2-only',nargs=2,metavar=('SD5_CSV','OURS_CSV'),help='Preview from two editing_curves CSVs. Set --label explicitly.')
    p.add_argument('--smoke',action='store_true',help='Eight-face GPU pipeline test only, separate folder')
    o=p.parse_args()
    if o.n<2 or o.batch<1 or o.offset<0 or not 0<o.target<100 or o.label=='SDFlow-5':p.error("Invalid options")
    if o.smoke:
        o.n=8;o.out=o.out/'smoke';GRID[:]=[[0.],[1.]]
    o.out.mkdir(parents=True,exist_ok=True)
    if not o.smoke and any(o.out.glob('Table*.csv')):
        raise SystemExit('This folder already contains results. Use a fresh --out directory.')
    methods=['SDFlow-5',o.label]
    if o.table2_only:from_csv(o,methods)
    else:run(o,methods)
    print('Results:',o.out.resolve())
if __name__=='__main__': main()

