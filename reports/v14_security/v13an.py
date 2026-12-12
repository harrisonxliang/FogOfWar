import json,gzip,glob,sys,numpy as np,chess
sys.path.insert(0,'/home/mrpotato/classes/6.7980/FogOfWar')
from referee import FowBoard
T="baby there's no plane"; V={1:1,2:3,3:3,4:5,5:9,6:0}
for ver in ('v13','v14'):
    print(f'\n{ver}:')
    rows=[]
    for f in sorted(glob.glob(f'{ver}/*.json.gz')):
        d=json.load(gzip.open(f)); me=d['white']==T; fr=d['frames']; opp=d['black'] if me else d['white']
        r=d['result']; s=0.5 if r=='1/2-1/2' else (1.0 if (r=='1-0')==me else 0.0)
        b=FowBoard(); mats=[0]
        for x in fr[1:]:
            b.push(chess.Move.from_uci(x['move'])); mats.append(sum((V[p.piece_type] if p.color==me else -V[p.piece_type]) for p in b.piece_map().values()))
        mats=np.array(mats); first=None
        for t in range(len(mats)-4):
            w=mats[t:t+5]
            if (w<=-3).all(): first=('behind',t); break
            if (w>=3).all(): first=('ahead',t); break
        m40=mats[min(40,len(mats)-1)]
        ci=0 if me else 1
        clk={k:fr[min(k,len(fr)-1)]['clocks'][ci] for k in (40,60,80)}
        # time spent per own move after ply 40
        sp=[fr[t-1]['clocks'][ci]-fr[t]['clocks'][ci]+2 for t in range(41,len(fr)) if (t%2==1)==me]
        rows.append((s,first,m40,len(mats)-1,clk,np.mean(sp) if sp else np.nan,opp))
        if ver=='v13': print(f"  {'W' if me else 'B'} vs {opp[:22]:22s} {'win ' if s==1 else ('draw' if s==.5 else 'loss')} plies {len(mats)-1:3d} | material at ply 40: {m40:+3d} | first lasting 3-pt lead: {(first[0]+' @ply '+str(first[1])) if first else 'none':18s} | clock@ply60 {clk[60]:5.0f}s, avg s/move after ply40 {np.mean(sp) if sp else 0:.1f}")
    L=[r for r in rows if r[0]==0]
    print(f'  {ver} losses n={len(L)}: already behind at ply 40 (<=-2): {sum(r[2]<=-2 for r in L)}; fell behind first before ply 40: {sum(1 for r in L if r[1] and r[1][0]=="behind" and r[1][1]<40)}; after ply 40: {sum(1 for r in L if r[1] and r[1][0]=="behind" and r[1][1]>=40)}')
    print(f'  {ver} avg seconds per move after ply 40: {np.nanmean([r[5] for r in rows]):.1f}')
