"""Run from the repo root. Read-only, no inference. Only use with your own trusted checkpoints."""
from pathlib import Path as P
import json, csv, math, os, re
os.environ['CUDA_VISIBLE_DEVICES']=''
A={15:'Eyeglasses',20:'Male',39:'Young',31:'Smiling',5:'Bangs'}
O=P('output');B=O/'baselines'
def ok(p):
    return p.is_file() and p.stat().st_size>0
def load(p):
    import torch
    return torch.load(p,map_location='cpu',weights_only=True)
def show(tag,attrs,note):
    if attrs is None:print(f'{tag:25} ?/5  {note}');return
    s=set(map(int,attrs))
    print(f'{tag:25} {len(s.intersection(A))}/5  '+', '.join(A[k] for k in A if k in s)+'  | '+note)
def report(tag,fn):
    try:show(tag,*fn())
    except Exception as e:show(tag,None,f'{type(e).__name__}: {str(e)[:140]}')
def cfg(d):
    c=json.loads((d/'config.json').read_text())
    return c.get('attrs',c.get('attribute_index'))
def multi(d):
    a=cfg(d)
    return a,f'config={a}, model.pth='+('present' if ok(d/'model.pth') else 'MISSING')
def ck(p):
    if not ok(p):return None,'missing '+str(p)
    return load(p)['attrs'],str(p)
def single(d,key,comp):
    pairs=[p for p in d.glob('prior-*') if re.fullmatch('prior-[0-9]+',p.name) and ok(p) and ok(d/(comp+p.name[5:]))]
    if not pairs:return None,'no paired checkpoints in '+str(d)
    steps={int(p.name[6:]):p.name[6:] for p in pairs}
    st=steps.get(key,steps[max(steps)])
    path=d/(comp+'-'+st)
    note=f'{d} step={int(st)}'+('' if key in steps else f' (requested {key} missing)')
    a=cfg(d.parent) if d.name=='save_models' and ok(d.parent/'config.json') else None
    if comp=='labeldist':
        state=load(path)
        n=next((v.shape[0] for k,v in state.items() if k.endswith(('backbone.fc.weight','backbone.classifier.6.weight'))),None)
        note+=f', output_dim={n}'
        if n is not None and a is not None and n!=len(a): return None,note+' CONFIG MISMATCH'
    return a,note+(' (no attribute list, verify training order)' if a is None else f', config={a}')
print('Target IDs:',A)
print('Counts below are metadata or files present, not proof of convergence.')
for n in ('gradctrl','gradctrl_released','plugen','idstyle_learnable','idstyle'):
    report(n,lambda:multi(B/n))
report('StyleFlow',lambda:ck(B/'styleflow/styleflow.pth'))
report('InterFaceGAN',lambda:ck(P('data/interfacegan_boundaries.pth')))
for n in ('adatrans','lt'):
    def files(k):
        return [B/n/str(k)/p for p in ('model.pth','save_models/model-latest')] if n=='adatrans' else [B/n/f'tnet_{k}.{s}' for s in ('pth','pth.tar')]
    a=[k for k in A if any(ok(p) for p in files(k))]
    show(n,a or None,'per-attribute files under '+str(B/n))
for d in sorted({O/'sdflow_original_5attr',*O.glob('*sdflow*orig*'),*(O/'SDFlow').glob('*orig*')}):
    report('SDFlow retrained',lambda:single(d/'save_models',17549,'labeldist'))
report('SDFlow release',lambda:single(P('data/ckpt'),10000,'labeldist'))
report('G1',lambda:single(O/'SDFlow/g1_layer_gate/save_models',100000,'conditioner'))
print('DeltaEdit prompt assets:',{k:ok(P('data/deltaedit')/k) for k in ['net_face.pth','fs3.npy']})
print('\nMeasured curves only. Each entry = number of strength points and maximum R50 success %.')
def curve(p):
    data={v:[] for v in A.values()}
    with p.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            k=r.get('attribute')
            if k not in data:continue
            v=float(r['target_success'])
            if math.isfinite(v) and int(float(r['n']))>0:data[k].append(v)
    print(str(p),' '.join(k+'='+str(len(z))+'/'+format(100*max(z),'.1f')+'%' if z else k+'=NA' for k,z in data.items()))
paths=sorted(O.glob('curves*/*_off500.csv'))
if not paths:print('No output/curves*/*_off500.csv found.')
for p in paths:
    try:curve(p)
    except Exception as e:print(p,str(e)[:120])
