import json,numpy as np,warnings; warnings.filterwarnings('ignore')
exec(open('analyze_voi.py').read().split("GAM=")[0])
TC={(r['game'],r['ply']):r['T'] for r in map(json.loads,open('truthcol.jsonl'))}
def unclamp(M,big): return np.where(M>=3000,big,np.where(M<=-3000,-big,M))
res={}
for r in R:
    k=(r['game'],r['ply'])
    if k not in TC: continue
    M,w=prep(r); t=np.array([np.nan if v is None else v for v in TC[k]],float); t=np.where(np.isnan(t),np.nanmean(M,axis=1),t)
    for tw in (0,0.25):
        Ms,ws=(np.column_stack([M,t]),np.append(0.75*w,0.25)) if tw else (M,w)
        for cap in (3000,10000,100000):
            Mc=unclamp(Ms,cap)
            for mode in ('mean','0.8mean+0.2min'):
                v=Mc@ws if mode=='mean' else 0.8*(Mc@ws)+0.2*Mc.min(axis=1)
                res.setdefault((tw,cap,mode),{})[k]=r['moves'][int(np.argmax(v))]
K=[k for k in res[(0,3000,'mean')] if all(sreg(k,d[k]) is not None for d in res.values())]
print(f'n={len(K)}  (king capture / mate scored at +-cap)')
for key,d in res.items():
    x=np.array([sreg(k,d[k]) for k in K],float); print(f'  real-board weight {key[0]:4}  cap {key[1]:6d}  {key[2]:15s} piece {np.mean(x>=300):5.1%}  regret {x.mean():4.0f}')
# how often is a +-3000 value present in a non-true world for the chosen move?
