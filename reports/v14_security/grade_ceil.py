import json,sys,numpy as np,chess,chess.engine
sys.path.insert(0,'/home/mrpotato/classes/6.7980/FogOfWar')
from bot.security import _net_loss, VALUE_CP
from multiprocessing import Pool
SF='/home/mrpotato/classes/6.7980/FogOfWar/third_party/stockfish/linux/stockfish'; WIN=100_000
ARMS=('played','base','base_rerun','time30','boards256')
eng=None
def kc(b,c):
    k=b.king(c); return k is None or b.is_attacked_by(not c,k)
def sfval(b,me):
    global eng
    b=b.copy(stack=False); b.castling_rights=b.clean_castling_rights()
    if not b.is_valid(): return None
    for _ in range(2):
        try:
            if eng is None:
                eng=chess.engine.SimpleEngine.popen_uci(SF); eng.configure({'Threads':1,'Hash':32})
            s=eng.analyse(b,chess.engine.Limit(nodes=150000))['score'].pov(me).score(mate_score=WIN//2)
            return float(max(-3000,min(3000,s)))
        except Exception:
            try: eng.quit()
            except Exception: pass
            eng=None
    return None
def job(r):
    b=chess.Board(r['fen']); me=b.turn; best=sfval(b,me); out={'game':r['game'],'ply':r['ply']}
    for a in ARMS:
        u=r[a]; m=chess.Move.from_uci(u); p=b.piece_at(m.from_square)
        val=VALUE_CP[m.promotion] if m.promotion else (VALUE_CP[p.piece_type] if p else 0)
        walk=_net_loss(b,m,me,val) if p and p.piece_type!=chess.KING else 0.0
        x=b.copy(stack=False); x.push(m)
        if x.king(not me) is None: v=WIN
        elif kc(x,me): v=-WIN
        else: v=sfval(x,me)
        reg=None if (best is None or v is None) else min(3000,max(0,best-v)) if abs(v)<WIN else (0 if v==WIN else 3000)
        out[a]={'walk':walk,'reg':reg,'quiet':b.piece_at(m.to_square) is None}
    return out
if __name__=='__main__':
    B={(r['game'],r['ply']):r for r in map(json.loads,open('sweep_v14.jsonl'))}
    rows=[]
    for l in open('sweep_ceil.jsonl'):
        r=json.loads(l); k=(r['game'],r['ply']); r['base']=B[k]['base']; rows.append(r)
    with Pool(14) as p, open('grade_ceil.jsonl','w') as fh:
        for o in p.imap_unordered(job,rows,chunksize=2): fh.write(json.dumps(o)+'\n')
    G={(o['game'],o['ply']):o for o in map(json.loads,open('grade_ceil.jsonl'))}
    W={(r['game'],r['ply']):r for r in rows}
    for a in ('base_rerun','time30','boards256'):
        print(f"{a:11s} boards in final decision: median {np.median([r[a+'_k'] for r in rows]):.0f}, max {max(r[a+'_k'] for r in rows)}; time median {np.median([r[a+'_s'] for r in rows]):.1f}s")
    for lab,sel in (('46 walk-in positions (base walked in by selection)',True),('74 random positions',False)):
        K=[k for k in G if W[k]['walk_pos']==sel and all(G[k][a]['reg'] is not None for a in ARMS)]
        print(f'\n{lab}: n={len(K)}')
        for a in ARMS:
            w=np.mean([G[k][a]['walk']>0 for k in K]); bl=np.mean([G[k][a]['reg']>=300 for k in K]); rg=np.mean([G[k][a]['reg'] for k in K])
            print(f'  {a:11s} walks into capture {w:5.1%}  piece blunder (SF) {bl:5.1%}  mean loss {rg:4.0f}cp')
