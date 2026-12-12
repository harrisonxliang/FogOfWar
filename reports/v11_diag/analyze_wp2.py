import json,numpy as np
E={(r['game'],r['ply']):r for r in map(json.loads,open('evalpos_v11_sub.jsonl'))}
SJ={(r['game'],r['ply']):r['SJ'] for r in map(json.loads,open('sfjudge_v11.jsonl'))}
V={(r['game'],r['ply']):r for r in map(json.loads,open('sweep_v11code.jsonl'))}
O2={(r['game'],r['ply']):r for r in map(json.loads,open('sweep_oracle.jsonl'))}
O3={(r['game'],r['ply']):r for r in map(json.loads,open('sweep_wp.jsonl'))}
O={(r['game'],r['ply']):r for r in map(json.loads,open('sweep_wp2.jsonl'))}
def sreg(k,u):
    J=[x for x in SJ[k] if x is not None]
    if u not in E[k]['legal']: return None
    v=SJ[k][E[k]['legal'].index(u)]
    return None if v is None or not J else min(max(J)-v,3000)
arms={'arena':lambda k:E[k]['played'],'v11 x1':lambda k:V[k]['x1'],'v11 x1 seed2':lambda k:V[k]['x1s2'],
      'wp600 (earlier)':lambda k:O3[k]['wp600'],'wp600 + truth>=25% (earlier)':lambda k:O3[k]['wp600_oracle25'],'wp600 + truth present':lambda k:O[k]['wp600_cover'],'wp600 + temp 1.5':lambda k:O[k]['wp600_t15'],'cp + temp 1.5':lambda k:O[k]['cp_t15']}
K=[k for k in O if k in O2 and k in O3 and k in V and k in SJ and all(sreg(k,f(k)) is not None for f in arms.values())]
rng=np.random.default_rng(0)
def ci(x):
    x=np.asarray(x,float); bs=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(3000)]; return f'{x.mean():+5.1%} [{np.percentile(bs,2.5):+.1%},{np.percentile(bs,97.5):+.1%}]'
print(f'n={len(K)};  true board absent from scored set in {1-np.mean([O[k]["truth_present"] for k in K]):.0%}; median true-board weight {np.median([O[k]["truth_w"] for k in K]):.3f}')
for lo,hi,lab in ((16,40,'moves 8-20'),(40,70,'moves 20-35'),(70,101,'moves 35-50'),(40,101,'moves 20-50'),(0,999,'all')):
    ks=[k for k in K if lo<=k[1]<hi]; print(f'\n{lab}  n={len(ks)}')
    base=np.array([sreg(k,V[k]['x1'])>=300 for k in ks],float)
    for name,f in arms.items():
        x=np.array([sreg(k,f(k)) for k in ks],float)
        print(f'  {name:26s} piece {np.mean(x>=300):5.1%}  regret {x.mean():4.0f}   vs v11 x1 {ci((x>=300)-base)}')
