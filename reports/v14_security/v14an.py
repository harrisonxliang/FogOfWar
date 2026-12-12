import json,gzip,glob,sys,collections,numpy as np,chess
sys.path.insert(0,'/home/mrpotato/classes/6.7980/FogOfWar')
from referee import FowBoard
T="baby there's no plane"; V={1:1,2:3,3:3,4:5,5:9,6:0}
LB={p['name']:p['rating'] for p in json.load(open('lb_now.json'))['players'] if p.get('rating')}
games=[]
for f in sorted(glob.glob('v14/*.json.gz')):
    d=json.load(gzip.open(f)); me=d['white']==T; opp=d['black'] if me else d['white']
    res=d['result']; s=0.5 if res=='1/2-1/2' else (1.0 if (res=='1-0')==me else 0.0)
    fr=d['frames']; b=FowBoard(); key='white' if me else 'black'; okey='black' if me else 'white'
    first=None; mats=[]; ev={'us':collections.Counter(),'them':collections.Counter()}; moves={'us':0,'them':0}
    for t in range(1,len(fr)):
        m=chess.Move.from_uci(fr[t]['move']); mover_us=(b.turn==me); who='us' if mover_us else 'them'
        obs=fr[t-1][key if mover_us else okey]       # mover's view before moving
        moved=b.piece_at(m.from_square); cap=b.piece_at(m.to_square)
        b.push(m)
        mat=sum((V[p.piece_type] if p.color==me else -V[p.piece_type]) for p in b.piece_map().values()); mats.append(mat)
        if first is None and abs(mat)>=3: first=('us behind' if mat<0 else 'us ahead',t)
        # did the moved piece get taken next ply with no recapture available?
        if t+1<len(fr) and moved and moved.piece_type!=chess.KING:
            moves[who]+=1
            n=chess.Move.from_uci(fr[t+1]['move'])
            if n.to_square==m.to_square:
                net=V[moved.piece_type]-(V[cap.piece_type] if cap else 0)
                bb=b.copy(stack=False); bb.push(n)
                retake=bool(bb.attackers(b.turn==False if False else (not b.turn)^True, n.to_square)) if False else bool(bb.attackers(moved.color,n.to_square))
                if net>0 and not retake:
                    hidden=obs[n.from_square]=='?'
                    kind=('capture recaptured' if cap else 'quiet move into capture')
                    ph='early' if t<40 else ('mid' if t<80 else 'late')
                    ev[who][(kind,ph,hidden)]+=net
    games.append(dict(id=d['id'],me=me,opp=opp,r=LB.get(opp),s=s,res=d['reason'],plies=len(fr)-1,first=first,ev=ev,moves=moves,
                      clock_end=fr[-1]['clocks'][0 if me else 1],final_mat=mats[-1] if mats else 0))
json.dump([{**g,'ev':{k:[[list(kk),vv] for kk,vv in c.items()] for k,c in g['ev'].items()}} for g in games],open('v14_games.json','w'))
G=games; s=np.array([g['s'] for g in G])
def perf(G):
    sc=np.mean([g['s'] for g in G]); ra=np.mean([g['r'] for g in G if g['r']])
    sc=min(max(sc,0.02),0.98); return ra+400*np.log10(sc/(1-sc))
print(f'v14: {len(G)} games  score {s.mean():.3f}  W/D/L {int((s==1).sum())}/{int((s==.5).sum())}/{int((s==0).sum())}  perf rating ~{perf(G):.0f}  (current Elo {LB.get(T):.0f})')
for lab,f in (('as White',lambda g:g['me']),('as Black',lambda g:not g['me'])):
    H=[g for g in G if f(g)]; print(f'  {lab}: n={len(H)} score {np.mean([g["s"] for g in H]):.2f}')
print('by opponent rating:')
for lo,hi in ((0,1300),(1300,1500),(1500,1700),(1700,1900),(1900,3000)):
    H=[g for g in G if g['r'] and lo<=g['r']<hi]
    if H: print(f'  {lo}-{hi}: n={len(H):2d} score {np.mean([g["s"] for g in H]):.2f}   opponents: {", ".join(sorted(set(g["opp"] for g in H)))[:110]}')
print('reasons:',collections.Counter(g['res'] for g in G))
print('first 3-point material swing:')
for k in ('us ahead','us behind'):
    H=[g for g in G if g['first'] and g['first'][0]==k]
    print(f'  {k} first: {len(H)} games, score {np.mean([g["s"] for g in H]) if H else float("nan"):.2f}, median ply {np.median([g["first"][1] for g in H]) if H else 0:.0f}')
H=[g for g in G if not g['first']]; print(f'  no 3-point swing: {len(H)} games')
print('clock left at end (s): median', np.median([g['clock_end'] for g in G]))
