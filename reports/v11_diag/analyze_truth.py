import json,numpy as np
E={(r['game'],r['ply']):r for r in map(json.loads,open('evalpos_v11_sub.jsonl'))}
SJ={(r['game'],r['ply']):r['SJ'] for r in map(json.loads,open('sfjudge_v11.jsonl'))}
V={(r['game'],r['ply']):r for r in map(json.loads,open('sweep_v11code.jsonl'))}
T={(r['game'],r['ply']):r for r in map(json.loads,open('sweep_truthonly.jsonl'))}
def sreg(k,u):
    J=[x for x in SJ[k] if x is not None]
    if u not in E[k]['legal']: return None
    v=SJ[k][E[k]['legal'].index(u)]; return None if v is None or not J else min(max(J)-v,3000)
kbest=lambda k:E[k]['legal'][int(np.argmax(E[k]['J']))]
arms={'v11 under fog (x1)':lambda k:V[k]['x1'],'v11 given the TRUE board':lambda k:T[k]['truth_only'],'kernel d5 given the TRUE board':kbest}
K=[k for k in T if k in V and k in SJ and all(sreg(k,f(k)) is not None for f in arms.values())]
rng=np.random.default_rng(0)
def ci(x):
    x=np.asarray(x,float); bs=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(3000)]; return f'{x.mean():+5.1%} [{np.percentile(bs,2.5):+.1%},{np.percentile(bs,97.5):+.1%}]'
for lo,hi,lab in ((16,40,'moves 8-20'),(40,70,'moves 20-35'),(70,101,'moves 35-50'),(0,999,'all')):
    ks=[k for k in K if lo<=k[1]<hi]; base=np.array([sreg(k,V[k]['x1'])>=300 for k in ks],float); print(f'\n{lab} n={len(ks)}')
    for n,f in arms.items():
        x=np.array([sreg(k,f(k)) for k in ks],float); print(f'  {n:32s} piece {np.mean(x>=300):5.1%}  regret {x.mean():4.0f}  vs fog {ci((x>=300)-base)}')
# of fog blunders, how many does perfect info fix?
fb=[k for k in K if sreg(k,V[k]['x1'])>=300]
print(f'\nv11 fog blunders n={len(fb)}: perfect-info v11 also blunders in {np.mean([sreg(k,T[k]["truth_only"])>=300 for k in fb]):.0%}')
