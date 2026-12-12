import json,numpy as np
E={(r['game'],r['ply']):r for r in map(json.loads,open('evalpos_v11_sub.jsonl'))}
V={(r['game'],r['ply']):r for r in map(json.loads,open('sweep_v11code.jsonl'))}
S2={(r['game'],r['ply']):r for r in map(json.loads,open('sweep2_v11.jsonl'))}
def reg(r,u):
    J=np.array(r['J']); return min(J.max()-J[r['legal'].index(u)],3000)
K=[k for k in V if k in E]; rng=np.random.default_rng(0)
def ci(x):
    x=np.asarray(x,float); bs=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(3000)]
    return f'{x.mean():+6.1%} [{np.percentile(bs,2.5):+.1%},{np.percentile(bs,97.5):+.1%}]'
pb=lambda name: np.array([reg(E[k],E[k]['played'] if name=='arena' else V[k][name])>=300 for k in K],float)
print(f'n={len(K)} positions (v11 code, Stockfish hybrid, offline)')
A=pb('arena')
for name,lab in (('arena','arena (as played)'),('third','v11 offline, arena time/3 (~arena compute)'),('x1','v11 offline, arena time (~3x arena compute)'),('x1s2','  same, other seed')):
    x=pb(name); rr=np.mean([V[k]['r_'+name] for k in K]) if name!='arena' else float('nan')
    print(f'  {lab:46s} piece {x.mean():5.1%}   rounds {rr:4.2f}   minus arena {ci(x-A) if name!="arena" else ""}')
print('  x1 minus third (compute effect):',ci(pb('x1')-pb('third')))
print(f"  agreement: x1 vs other seed {np.mean([V[k]['x1']==V[k]['x1s2'] for k in K]):.0%};  arena vs third {np.mean([V[k]['third']==E[k]['played'] for k in K]):.0%};  arena vs x1 {np.mean([V[k]['x1']==E[k]['played'] for k in K]):.0%}")
# by clock phase
for lo,hi in ((0,4),(4,6.5),(6.5,99)):
    ks=[i for i,k in enumerate(K) if lo<=V[k]['spent']<hi]
    print(f'  arena spent {lo}-{hi}s n={len(ks):4d}: arena {A[ks].mean():5.1%}  third {pb("third")[ks].mean():5.1%}  x1 {pb("x1")[ks].mean():5.1%}')
