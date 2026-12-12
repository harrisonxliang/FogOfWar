import json,numpy as np,warnings; warnings.filterwarnings('ignore')
exec(open('analyze_voi.py').read().split("GAM=")[0])
TC={(r['game'],r['ply']):r['T'] for r in map(json.loads,open('truthcol.jsonl'))}
rng0=np.random.default_rng(1)
def agg(M,w,mode):
    m=M@w
    return m if mode=='mean' else 0.8*m+0.2*M.min(axis=1)
variants={}
for tw in (0.0,0.175,0.25):
    for K in (48,8):
        for mode in ('mean','0.8mean+0.2min'):
            variants[(tw,K,mode)]={}
for r in R:
    k=(r['game'],r['ply'])
    if k not in TC: continue
    M,w=prep(r); t=np.array([np.nan if v is None else v for v in TC[k]],float); t=np.where(np.isnan(t),np.nanmean(M,axis=1),t)
    for (tw,K,mode),d in variants.items():
        n=M.shape[1]
        if K<n:
            idx=rng0.choice(n,K-1 if tw>0 else K,replace=False,p=w/w.sum()); Ms=M[:,idx]; ws=w[idx]/w[idx].sum()
        else: Ms,ws=M,w
        if tw>0: Ms=np.column_stack([Ms,t]); ws=np.append((1-tw)*ws,tw)
        d[k]=r['moves'][int(np.argmax(agg(Ms,ws,mode)))]
K_=[k for k in variants[(0.0,48,'mean')] if all(sreg(k,d[k]) is not None for d in variants.values())]
print(f'n={len(K_)}  piece-blunder rate (Stockfish judge)')
print(f'{"real-board weight":>18s} {"worlds":>7s} {"aggregation":>16s}   piece   regret')
for (tw,K,mode),d in variants.items():
    x=np.array([sreg(k,d[k]) for k in K_],float)
    print(f'{tw:18.3f} {K:7d} {mode:>16s}   {np.mean(x>=300):5.1%}   {x.mean():4.0f}')
