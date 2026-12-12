import json,numpy as np,warnings; warnings.filterwarnings('ignore')
exec(open('analyze_voi.py').read().split("GAM=")[0])
TC={(r['game'],r['ply']):r['T'] for r in map(json.loads,open('truthcol.jsonl'))}
def wp(M,w,s,lam=0.2):
    u=1/(1+np.exp(-np.clip(M/s,-30,30))); u=np.where(M<=-3000,0,np.where(M>=3000,1,u))
    a=np.clip((1-lam)*(u@w)+lam*u.min(axis=1),1e-6,1-1e-6); return np.log(a/(1-a))
def cp(M,w,lam=0.2,big=100000):
    Mc=np.where(M>=3000,big,np.where(M<=-3000,-big,M)); return (1-lam)*(Mc@w)+lam*Mc.min(axis=1)
res={}
for r in R:
    k=(r['game'],r['ply'])
    if k not in TC: continue
    M,w=prep(r); t=np.array([np.nan if v is None else v for v in TC[k]],float); t=np.where(np.isnan(t),np.nanmean(M,axis=1),t)
    for tw in (0,0.25):
        Ms,ws=(np.column_stack([M,t]),np.append(0.75*w,0.25)) if tw else (M,w)
        for name,f in (('cp mean, king=+-100000 (v11 today)',lambda: cp(Ms,ws)),('win-prob, scale 300',lambda: wp(Ms,ws,300)),('win-prob, scale 600',lambda: wp(Ms,ws,600)),('win-prob, scale 1200',lambda: wp(Ms,ws,1200)),('cp mean, king=+-3000',lambda: cp(Ms,ws,big=3000))):
            res.setdefault((tw,name),{})[k]=r['moves'][int(np.argmax(f()))]
K=[k for k in res[(0,'win-prob, scale 600')] if all(sreg(k,d[k]) is not None for d in res.values())]
rng=np.random.default_rng(0)
def ci(x):
    x=np.asarray(x,float); bs=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(3000)]; return f'{x.mean():+5.1%} [{np.percentile(bs,2.5):+.1%},{np.percentile(bs,97.5):+.1%}]'
for tw in (0,0.25):
    base=np.array([sreg(k,res[(tw,'cp mean, king=+-100000 (v11 today)')][k]) for k in K],float)
    print(f'real-board weight {tw}:')
    for (t2,name),d in res.items():
        if t2!=tw: continue
        x=np.array([sreg(k,d[k]) for k in K],float); print(f'   {name:36s} piece {np.mean(x>=300):5.1%}  regret {x.mean():4.0f}  vs v11-style {ci((x>=300).astype(float)-(base>=300))}')
