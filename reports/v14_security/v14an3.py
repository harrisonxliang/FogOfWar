import json,gzip,glob,sys,collections,numpy as np,chess
sys.path.insert(0,'/home/mrpotato/classes/6.7980/FogOfWar')
from referee import FowBoard
T="baby there's no plane"; V={1:1,2:3,3:3,4:5,5:9,6:0}
LB={p['name']:p['rating'] for p in json.load(open('lb_now.json'))['players'] if p.get('rating')}
EV={'us':collections.Counter(),'them':collections.Counter()}; NM={'us':collections.Counter(),'them':collections.Counter()}
EVL={'us':collections.Counter()}   # in lost games only
for f in sorted(glob.glob('v14/*.json.gz')):
    d=json.load(gzip.open(f)); me=d['white']==T; fr=d['frames']
    res=d['result']; lost=(res=='1-0')!=me and res!='1/2-1/2'
    boards=[FowBoard()]
    for x in fr[1:]:
        b=boards[-1].copy(stack=False); b.push(chess.Move.from_uci(x['move'])); boards.append(b)
    def mat(b,col): return sum((V[p.piece_type] if p.color==col else -V[p.piece_type]) for p in b.piece_map().values())
    for t in range(1,len(fr)-1):
        b0=boards[t-1]; col=b0.turn; who='us' if col==me else 'them'
        ph='moves 1-20' if t<40 else ('moves 20-40' if t<80 else 'moves 40+')
        NM[who][ph]+=1
        m=chess.Move.from_uci(fr[t]['move']); n=chess.Move.from_uci(fr[t+1]['move'])
        if not boards[t].piece_at(n.to_square) or boards[t].piece_at(n.to_square).color!=col: continue  # their reply doesn't capture our piece
        end=min(t+2,len(boards)-1)                     # after our possible recapture
        net=mat(boards[end],col)-mat(b0,col)
        if net>-2: continue
        obs=fr[t-1]['white' if col else 'black']
        hidden=obs[n.from_square]=='?'
        if n.to_square==m.to_square: kind='capture recaptured' if b0.piece_at(m.to_square) else 'moved piece walked into capture'
        else: kind='another piece taken'
        key=(ph,kind,'hidden attacker' if hidden else 'visible attacker')
        EV[who][key]+=-net
        if who=='us' and lost: EVL['us'][key]+=-net
for who in ('us','them'):
    print(f'\n{"v14" if who=="us" else "opponents"}: material lost (pawns per 100 own moves), net after our recapture')
    for ph in ('moves 1-20','moves 20-40','moves 40+'):
        tot=sum(v for k,v in EV[who].items() if k[0]==ph)
        parts=sorted(((v,k) for k,v in EV[who].items() if k[0]==ph),reverse=True)
        print(f'  {ph}: total {100*tot/NM[who][ph]:5.1f}  | '+'; '.join(f'{k[1]} ({k[2][:3]}) {100*v/NM[who][ph]:.1f}' for v,k in parts[:5]))
tot=sum(EVL['us'].values()); print(f'\nv14 LOST games: where the material went ({tot} pawns):')
for k,v in EVL['us'].most_common(8): print(f'  {v/tot:4.0%}  {k[0]:11s} {k[1]:32s} {k[2]}')
