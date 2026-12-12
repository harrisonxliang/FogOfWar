import json,sys,numpy as np,chess,chess.engine
sys.path.insert(0,'/home/mrpotato/classes/6.7980/FogOfWar')
from referee import FowBoard, observation
SF='/home/mrpotato/classes/6.7980/fow-v11/third_party/stockfish/linux/stockfish'
E={(r['game'],r['ply']):r for r in map(json.loads,open('evalpos_v11_sub.jsonl'))}
SJ={(r['game'],r['ply']):r['SJ'] for r in map(json.loads,open('sfjudge_v11.jsonl'))}
V={(r['game'],r['ply']):r for r in map(json.loads,open('sweep_v11code.jsonl'))}
S2={(r['game'],r['ply']):r for r in map(json.loads,open('sweep2_v11.jsonl'))}
def sreg(k,u):
    J=[x for x in SJ[k] if x is not None]; v=SJ[k][E[k]['legal'].index(u)]
    return None if v is None or not J else min(max(J)-v,3000)
K=[k for k in E if k in SJ and k in V and k in S2 and sreg(k,E[k]['played']) is not None and sreg(k,V[k]['x1']) is not None and sreg(k,V[k]['third']) is not None]
rng=np.random.default_rng(0)
def ci(x):
    x=np.asarray(x,float); bs=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(3000)]; return f'{x.mean():+5.1%} [{np.percentile(bs,2.5):+.1%},{np.percentile(bs,97.5):+.1%}]'
print(f'n={len(K)}')
print('\n1) Compute effect (Stockfish judge): v11 code at arena-time (x1) vs arena-time/3 (third), by phase')
for lo,hi in ((16,40),(40,70),(70,101),(0,999)):
    ks=[k for k in K if lo<=k[1]<hi]
    a=np.array([sreg(k,E[k]['played'])>=300 for k in ks]); t=np.array([sreg(k,V[k]['third'])>=300 for k in ks]); x=np.array([sreg(k,V[k]['x1'])>=300 for k in ks])
    print(f'  ply {lo:3d}-{hi:3d} n={len(ks):4d}: arena {a.mean():5.1%}  third {t.mean():5.1%}  x1 {x.mean():5.1%}   x1-third {ci(x.astype(float)-t)}')
print('\n2) Belief coverage: is the true board in the scored set?  (arena move, SF judge)')
for name,f in (('truth in scored set',lambda k:S2[k]['truth_in_scored']),('truth NOT in scored set',lambda k:not S2[k]['truth_in_scored'])):
    ks=[k for k in K if f(k)]; a=np.array([sreg(k,E[k]['played'])>=300 for k in ks])
    print(f'  {name:26s} n={len(ks):4d}  piece blunder {a.mean():5.1%}   mean ply {np.mean([k[1] for k in ks]):.0f}')
for lo,hi in ((16,40),(40,70),(70,101)):
    ks=[k for k in K if lo<=k[1]<hi]; print(f'  ply {lo}-{hi}: truth in scored {np.mean([S2[k]["truth_in_scored"] for k in ks]):.0%}, median |S| {np.median([S2[k]["S"] for k in ks]):.0f}, share of the true board when present {np.median([S2[k]["truth_share"] for k in ks if S2[k]["truth_in_scored"]]):.3f}')
print('\n3) The punishing reply: was its piece visible to us when we moved? (arena blunders, SF judge)')
eng=chess.engine.SimpleEngine.popen_uci(SF); eng.configure({'Threads':4,'Hash':64})
cnt={'visible':0,'hidden':0,'king-capture/none':0}; types={}; byphase={}
for k in K:
    if sreg(k,E[k]['played'])<300: continue
    b=FowBoard(E[k]['fen']); me=b.turn; obs=observation(b,me)
    x=b.copy(stack=False); x.push(chess.Move.from_uci(E[k]['played'])); x.castling_rights=x.clean_castling_rights()
    if x.king(me) and x.is_attacked_by(not me,x.king(me)): cnt['king-capture/none']+=1; continue
    try: rep=eng.play(x,chess.engine.Limit(nodes=200000)).move
    except Exception: rep=None
    if rep is None: cnt['king-capture/none']+=1; continue
    vis=obs[rep.from_square]!='?'; key='visible' if vis else 'hidden'; cnt[key]+=1
    ph='16-40' if k[1]<40 else ('40-70' if k[1]<70 else '70+'); byphase.setdefault(ph,[]).append(vis)
    p=x.piece_at(rep.from_square); types.setdefault(key,{}); types[key][p.symbol().upper()]=types[key].get(p.symbol().upper(),0)+1
eng.quit()
print(' ',cnt); print('  punisher piece types:',types)
print('  visible share by phase:',{p:f'{np.mean(v):.0%} of {len(v)}' for p,v in byphase.items()})
