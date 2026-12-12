import json,gzip,glob,sys,collections,numpy as np,chess
sys.path.insert(0,'/home/mrpotato/classes/6.7980/FogOfWar')
from referee import FowBoard
from multiprocessing import Pool
import teams as TM
VC=TM.VC
def scan(args):
    path,team=args
    d=json.load(gzip.open(path)); me=d['white']==team; fr=d['frames']; key='white' if me else 'black'
    b=FowBoard(); o=collections.Counter()
    for t in range(1,len(fr)):
        m=chess.Move.from_uci(fr[t]['move']); mover=b.turn; b.push(m)
        if mover!=me or t<16: continue
        obs=fr[t][key]
        o['n']+=1
        pcs=[(sq,p) for sq,p in b.piece_map().items() if p.color==me and p.piece_type not in (chess.KING,chess.PAWN)]
        o['pieces']+=len(pcs); o['undef']+=sum(1 for sq,p in pcs if not b.attackers(me,sq))
        o['attacked']+=sum(1 for sq,p in pcs if b.attackers(not me,sq))
        # hanging piece split by whether ANY attacker is visible to us
        best=None
        for sq,p in b.piece_map().items():
            if p.color!=me or p.piece_type==chess.KING: continue
            att=b.attackers(not me,sq)
            if not att: continue
            v=VC[p.piece_type]; amin=min(VC[b.piece_at(a).piece_type] or 10**9 for a in att)
            loss=v if not b.attackers(me,sq) else (v-amin if amin<v else 0)
            if loss>0 and (best is None or loss>best[0]):
                best=(loss,any(obs[a] not in '?' for a in att), sq==m.to_square)
        if best:
            o['hang']+=1; o['hang_vis' if best[1] else 'hang_hid']+=1; o['hang_moved' if best[2] else 'hang_other']+=1
    return team,dict(o)
if __name__=='__main__':
    jobs=[j for j in TM.jobs if j[1] in ('Greek Gift','duck','Next','Farsight','Knight Vision','Strongly Invisible','Instructors',TM.US)] if hasattr(TM,'jobs') else None
    SEL=('Greek Gift','duck','Next','Farsight','Knight Vision','Strongly Invisible','Instructors',TM.US)
    jobs=[j for j in TM.build_jobs() if j[1] in SEL]
    with Pool(14) as p: R=p.map(scan,jobs,chunksize=8)
    A=collections.defaultdict(collections.Counter)
    for team,o in R: A[team].update(o)
    print(f"{'team':20s} {'undefended pieces':>17s} {'pieces under attack':>19s} {'hang%':>6s} {'hang: attacker visible':>22s} {'hang: just-moved piece':>22s}")
    for t in SEL:
        a=A[t]
        print(f"{t[:20]:20s} {a['undef']/a['pieces']:17.0%} {a['attacked']/a['pieces']:19.0%} {a['hang']/a['n']:6.1%} {a['hang_vis']/max(1,a['hang']):22.0%} {a['hang_moved']/max(1,a['hang']):22.0%}")
