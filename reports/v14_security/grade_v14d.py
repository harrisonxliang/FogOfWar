import json,sys,numpy as np,chess,chess.engine
sys.path.insert(0,'/home/mrpotato/classes/6.7980/FogOfWar')
from bot.security import _net_loss, VALUE_CP
from multiprocessing import Pool
SF='/home/mrpotato/classes/6.7980/FogOfWar/third_party/stockfish/linux/stockfish'; WIN=100_000
ARMS=('played','base','sec_all','wide','cap','wide_cap')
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
    for l in open('sweep_v14d.jsonl'):
        r=json.loads(l); k=(r['game'],r['ply'])
        if k in B: r['base']=B[k]['base']; r['sec_all']=B[k]['sec_all']; rows.append(r)
    with Pool(14) as p, open('grade_v14d.jsonl','w') as fh:
        for o in p.imap_unordered(job,rows,chunksize=4): fh.write(json.dumps(o)+'\n')
    G={(o['game'],o['ply']):o for o in map(json.loads,open('grade_v14d.jsonl'))}
    rng=np.random.default_rng(0)
    def ci(x):
        x=np.asarray(x,float); bs=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(3000)]; return f'{x.mean():+.1%} [{np.percentile(bs,2.5):+.1%},{np.percentile(bs,97.5):+.1%}]'
    for lab,lo,hi in (('plies 16-39',16,40),('plies 40+',40,999),('all',0,999)):
        K=[k for k in G if lo<=k[1]<hi and all(G[k][a]['reg'] is not None for a in ARMS)]
        print(f'\n{lab}: n={len(K)}')
        base_w=np.array([G[k]['base']['walk']>0 for k in K],float); base_b=np.array([G[k]['base']['reg']>=300 for k in K],float)
        for a in ARMS:
            w=np.array([G[k][a]['walk']>0 for k in K],float); bl=np.array([G[k][a]['reg']>=300 for k in K],float); rg=np.array([G[k][a]['reg'] for k in K])
            extra='' if a in ('played','base') else f'  walk-in vs base {ci(w-base_w)}  blunder vs base {ci(bl-base_b)}'
            print(f'  {a:10s} walks into capture {w.mean():5.1%}  piece blunder (SF) {bl.mean():5.1%}  mean loss {rg.mean():4.0f}cp{extra}')
