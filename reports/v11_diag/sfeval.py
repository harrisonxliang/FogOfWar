import json,numpy as np
E={(r['game'],r['ply']):r for r in map(json.loads,open('evalpos_v11_sub.jsonl'))}
SJ={(r['game'],r['ply']):r['SJ'] for r in map(json.loads,open('sfjudge_v11.jsonl'))}
C={(r['game'],r['ply']):r for r in map(json.loads,open('calib_v11.jsonl'))}
V={(r['game'],r['ply']):r for r in map(json.loads,open('sweep_v11code.jsonl'))}
S2={(r['game'],r['ply']):r for r in map(json.loads,open('sweep2_v11.jsonl'))}
P={(r['game'],r['ply']):r for r in map(json.loads,open('pimc_v11.jsonl'))}
none=sum(x is None for r in SJ.values() for x in r); tot=sum(len(r) for r in SJ.values()); print(f'SF verdict missing for {none/tot:.1%} of moves')
def sreg(k,u):
    J=[x for x in SJ[k] if x is not None]
    if not J: return None
    v=SJ[k][E[k]['legal'].index(u)]
    return None if v is None else min(max(J)-v,3000)
def kreg(k,u):
    J=np.array(E[k]['J']); return min(J.max()-J[E[k]['legal'].index(u)],3000)
K=[k for k in E if k in SJ and k in C and k in V and k in S2 and k in P and E[k]['played'] in C[k]['mv']]
def pick(k,lam): mv=C[k]['mv']; return max(mv,key=lambda u:mv[u][0]-lam*300*mv[u][1])
def ps(k):
    r=E[k];p=P[k]; s=[(0.8*p['V'][u][0]+0.2*p['V'][u][1]-20000*p['risk'].get(u,0)) if u in p['V'] else -1e9 for u in r['legal']]; return r['legal'][int(np.argmax(s))]
rules={'arena (v11 as played)':lambda k:E[k]['played'],'v11 code offline (x1)':lambda k:V[k]['x1'],'v11 code offline (other seed)':lambda k:V[k]['x1s2'],
 'v11 code offline (arena time/3)':lambda k:V[k]['third'],
 'pre-v11 planner 6s':lambda k:S2[k]['b6.0'],'pre-v11 planner 0.75s':lambda k:S2[k]['b0.75'],'simple PIMC (pre-v11 weights,16w)':ps,
 '48w mean (v11 weights)':lambda k:pick(k,0),'48w mean - 1*300*risk':lambda k:pick(k,1),'48w mean - 2*300*risk':lambda k:pick(k,2),'48w mean - 4*300*risk':lambda k:pick(k,4)}
rng=np.random.default_rng(0)
def ci(x):
    x=np.asarray(x,float); bs=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(3000)]; return f'{x.mean():+5.1%} [{np.percentile(bs,2.5):+.1%},{np.percentile(bs,97.5):+.1%}]'
ok=[k for k in K if all(sreg(k,f(k)) is not None for f in rules.values())]
print(f'n={len(ok)} positions with a Stockfish verdict for every rule\n')
print(f'{"rule":36s} {"SF piece>=300":>14s} {"SF regret":>10s} {"kernel piece":>13s}   SF piece diff vs v11 offline (x1)')
base=np.array([sreg(k,V[k]['x1'])>=300 for k in ok],float)
for name,f in rules.items():
    s=np.array([sreg(k,f(k)) for k in ok],float); kk=np.array([kreg(k,f(k)) for k in ok])
    print(f'{name:36s} {np.mean(s>=300):14.1%} {s.mean():10.0f} {np.mean(kk>=300):13.1%}   {ci((s>=300)-base)}')
