import json,sys
sys.path.insert(0,'/home/mrpotato/classes/6.7980/fow-v11')
import chess
from bot.cpp_search import cpp_search
from referee import FowBoard
WIN=100_000
def kc(b,c):
    k=b.king(c); return k is None or b.is_attacked_by(not c,k)
def job(r):
    b=FowBoard(r['fen']); me=b.turn; out=[]
    for u in r['moves']:
        m=chess.Move.from_uci(u)
        if not b.is_pseudo_legal(m): out.append(None); continue
        x=b.copy(stack=False); x.push(m)
        v=WIN if x.king(not me) is None else (-WIN if kc(x,me) else cpp_search(x,me,3))
        out.append(max(-3000,min(3000,v)))
    return {'game':r['game'],'ply':r['ply'],'T':out}
if __name__=='__main__':
    from multiprocessing import Pool
    E={(r['game'],r['ply']):r for r in map(json.loads,open('evalpos_v11_sub.jsonl'))}
    rows=[]
    for l in open('voi_data.jsonl'):
        r=json.loads(l); k=(r['game'],r['ply']); rows.append({'game':k[0],'ply':k[1],'fen':E[k]['fen'],'moves':r['moves']})
    with Pool(14) as p, open('truthcol.jsonl','w') as fh:
        for o in p.imap_unordered(job,rows,chunksize=8): fh.write(json.dumps(o)+'\n')
