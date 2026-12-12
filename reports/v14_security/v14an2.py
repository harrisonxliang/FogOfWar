import json,gzip,glob,sys,collections,numpy as np,chess
sys.path.insert(0,'/home/mrpotato/classes/6.7980/FogOfWar')
from referee import FowBoard
T="baby there's no plane"; V={1:1,2:3,3:3,4:5,5:9,6:0}
LB={p['name']:p['rating'] for p in json.load(open('lb_now.json'))['players'] if p.get('rating')}
G=[]
for f in sorted(glob.glob('v14/*.json.gz')):
    d=json.load(gzip.open(f)); me=d['white']==T; opp=d['black'] if me else d['white']
    res=d['result']; s=0.5 if res=='1/2-1/2' else (1.0 if (res=='1-0')==me else 0.0)
    b=FowBoard(); mats=[0]
    for x in d['frames'][1:]:
        b.push(chess.Move.from_uci(x['move'])); mats.append(sum((V[p.piece_type] if p.color==me else -V[p.piece_type]) for p in b.piece_map().values()))
    mats=np.array(mats); first=None
    for t in range(len(mats)-4):
        w=mats[t:t+5]
        if (w<=-3).all(): first=('behind',t); break
        if (w>=3).all(): first=('ahead',t); break
    # biggest drop: the ply where our material lead fell most over 4 plies (stable)
    G.append(dict(s=s,r=LB.get(opp),first=first,mats=mats,me=me,opp=opp,plies=len(mats)-1))
print('first STABLE 3-point lead (held 4+ plies):')
for k in ('ahead','behind'):
    H=[g for g in G if g['first'] and g['first'][0]==k]
    print(f'  we went {k} first: {len(H):2d} games, score {np.mean([g["s"] for g in H]):.2f}, median ply {np.median([g["first"][1] for g in H]):.0f}')
H=[g for g in G if not g['first']]; print(f'  never: {len(H)} games, score {np.mean([g["s"] for g in H]) if H else float("nan"):.2f}')
for lo,hi in ((0,1500),(1500,1900),(1900,3000)):
    H=[g for g in G if g['r'] and lo<=g['r']<hi and g['first']]
    print(f'  vs {lo}-{hi}: we went behind first in {np.mean([g["first"][0]=="behind" for g in H]):.0%} of {len(H)}; score when ahead first {np.mean([g["s"] for g in H if g["first"][0]=="ahead"]) if any(g["first"][0]=="ahead" for g in H) else float("nan"):.2f}, when behind first {np.mean([g["s"] for g in H if g["first"][0]=="behind"]) if any(g["first"][0]=="behind" for g in H) else float("nan"):.2f}')
# losses: material at end, and phase where the deficit appeared
L=[g for g in G if g['s']==0]
print(f'\nlosses n={len(L)}: final material (us-them) median {np.median([g["mats"][-1] for g in L]):+.0f}; game length median {np.median([g["plies"] for g in L]):.0f} plies')
W=[g for g in G if g['s']==1]
print(f'wins   n={len(W)}: final material median {np.median([g["mats"][-1] for g in W]):+.0f}; game length median {np.median([g["plies"] for g in W]):.0f} plies')
# where do we lose material: sum of stable material drops by phase (drop measured over 4-ply windows, non-overlapping)
def phase_flow(g):
    m=g['mats']; out=collections.Counter()
    for t in range(0,len(m)-4,4):
        dlt=m[t+4]-m[t]; ph='moves 1-20' if t<40 else ('moves 20-40' if t<80 else 'moves 40+')
        out[(ph,'lost' if dlt<0 else 'won')]+=abs(dlt)
    return out
for lab,H in (('losses',L),('wins',W)):
    c=collections.Counter()
    for g in H: c.update(phase_flow(g))
    print(f'  material flow in {lab} (pawns per game):',{f'{k[0]} {k[1]}':round(v/len(H),1) for k,v in sorted(c.items())})
