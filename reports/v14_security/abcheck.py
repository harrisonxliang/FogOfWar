import json,glob,sys,collections,numpy as np,chess
sys.path.insert(0,'/home/mrpotato/classes/6.7980/FogOfWar')
from referee import FowBoard
V={1:1,2:3,3:3,4:5,5:9,6:0}
d=sys.argv[1]; st={'A':[0,0,0],'B':[0,0,0]}; first=collections.defaultdict(list)
for f in sorted(glob.glob(f'{d}/ab*.json')):
    r=json.load(open(f)); i=int(f.split('/')[-1][2:6]); aw=i%2==0; fr=r['frames']
    res=r['result']; sA=0.5 if res=='1/2-1/2' else (1.0 if (res=='1-0')==aw else 0.0)
    b=FowBoard(); mats=[0]; mv=[chess.Move.from_uci(x['move']) for x in fr[1:]]
    for t,m in enumerate(mv):
        who='A' if (b.turn==aw) else 'B'; moved=b.piece_at(m.from_square); cap=b.piece_at(m.to_square); b.push(m)
        mats.append(sum((V[p.piece_type] if p.color==aw else -V[p.piece_type]) for p in b.piece_map().values()))
        if t+1>=16 and moved and moved.piece_type!=chess.KING and t+1<len(mv):
            st[who][0]+=1; n=mv[t+1]
            if n.to_square==m.to_square:
                net=V[moved.piece_type]-(V[cap.piece_type] if cap else 0); bb=b.copy(stack=False); bb.push(n)
                if net>0 and not bb.attackers(moved.color,n.to_square): st[who][1]+=1; st[who][2]+=net
    mats=np.array(mats); fl=None
    for t in range(len(mats)-4):
        w=mats[t:t+5]
        if (w<=-3).all(): fl='A behind first'; break
        if (w>=3).all(): fl='A ahead first'; break
    first[fl or 'never'].append(sA)
n=len(glob.glob(f'{d}/ab*.json')); print(f'{n} games')
for w,(k,c,l) in st.items(): print(f'  {"A (security)" if w=="A" else "B (plain v14)"}: walked into capture {c/k:.1%} of moves after ply 16, material lost that way {100*l/k:.1f} pawns/100 moves')
for k,v in first.items(): print(f'  {k:15s} n={len(v):2d}  A score {np.mean(v):.2f}')
