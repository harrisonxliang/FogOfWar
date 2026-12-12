import json,numpy as np,warnings; warnings.filterwarnings('ignore')
exec(open('analyze_voi.py').read().split("GAM=")[0])   # E,SJ,sreg,R,prep
TC={(r['game'],r['ply']):r['T'] for r in map(json.loads,open('truthcol.jsonl'))}
V={(r['game'],r['ply']):r for r in map(json.loads,open('sweep_v11code.jsonl'))}
def risk(M,w):
    best=M.max(axis=0); return ((best[None,:]-M)>=300).astype(float)@w
def pick(M,w,lam): return int(np.argmax(M@w-lam*300*risk(M,w)))
rules={}
for lam in (0,1,2,4):
    rules[f'beliefs, risk x{lam}']=('b',lam)
    rules[f'beliefs + truth>=25%, risk x{lam}']=('o',lam)
for lam in (1,2,4):
    rules[f'uniform over 48 worlds, risk x{lam}']=('u',lam)
    rules[f'beliefs mean, uniform-risk x{lam}']=('bu',lam)
ch={n:{} for n in rules}; K=[]
for r in R:
    k=(r['game'],r['ply'])
    if k not in TC or k not in V: continue
    M,w=prep(r); t=np.array([np.nan if v is None else v for v in TC[k]],float); t=np.where(np.isnan(t),np.nanmean(M,axis=1),t)
    Mo=np.column_stack([M,t]); wo=np.append(0.75*w,0.25); n=M.shape[1]; wu=np.full(n,1/n)
    for name,(kind,lam) in rules.items():
        if kind=='b': a=pick(M,w,lam)
        elif kind=='o': a=pick(Mo,wo,lam)
        elif kind=='u': a=pick(M,wu,lam)
        else: a=int(np.argmax(M@w-lam*300*risk(M,wu)))
        ch[name][k]=r['moves'][a]
    K.append(k)
K=[k for k in K if all(sreg(k,ch[n][k]) is not None for n in rules) and sreg(k,V[k]['x1']) is not None]
rng=np.random.default_rng(0)
def ci(x):
    x=np.asarray(x,float); bs=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(3000)]; return f'{x.mean():+5.1%} [{np.percentile(bs,2.5):+.1%},{np.percentile(bs,97.5):+.1%}]'
v11=np.array([sreg(k,V[k]['x1']) for k in K],float); base=np.array([sreg(k,ch['beliefs, risk x0'][k]) for k in K],float)
print(f'n={len(K)} (Stockfish judge; values = kernel d3 on 48 belief-sampled worlds)')
print(f'{"v11 code (x1)":40s} piece {np.mean(v11>=300):5.1%}  regret {v11.mean():4.0f}')
late=np.array([k[1]>=40 for k in K])
for n in rules:
    x=np.array([sreg(k,ch[n][k]) for k in K],float)
    print(f'{n:40s} piece {np.mean(x>=300):5.1%}  regret {x.mean():4.0f}  vs plain {ci((x>=300).astype(float)-(base>=300))}  | moves 20+: {np.mean(x[late]>=300):5.1%}')
