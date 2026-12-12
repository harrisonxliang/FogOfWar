"""Re-judge every legal move of each judged position with Stockfish 19 on the TRUE board (FoW terminal checks first)."""
import json,sys,chess,chess.engine
SF='/home/mrpotato/classes/6.7980/fow-v11/third_party/stockfish/linux/stockfish'
WIN=100_000; NODES=int(sys.argv[3]) if len(sys.argv)>3 else 150_000
def kc(b,c):
    k=b.king(c); return k is None or b.is_attacked_by(not c,k)
eng=None
def judge_row(r):
    global eng
    if eng is None:
        eng=chess.engine.SimpleEngine.popen_uci(SF); eng.configure({'Threads':1,'Hash':32})
    b0=chess.Board(r['fen']); me=b0.turn; out=[]
    for u in r['legal']:
        x=b0.copy(stack=False); m=chess.Move.from_uci(u)
        x.push(m)
        if x.king(not me) is None: out.append(WIN); continue
        if kc(x,me): out.append(-WIN); continue
        try:
            x.castling_rights = x.clean_castling_rights()
            if not x.is_valid(): raise ValueError
            info=eng.analyse(x,chess.engine.Limit(nodes=NODES))
            s=info['score'].pov(me).score(mate_score=WIN//2)
            out.append(float(max(-3000,min(3000,s))))
        except Exception as e:
            out.append(None)
            if not isinstance(e,ValueError):
                print('engine error',type(e).__name__,x.fen(),file=sys.stderr,flush=True)
                try: eng.quit()
                except Exception: pass
                eng=chess.engine.SimpleEngine.popen_uci(SF); eng.configure({'Threads':1,'Hash':32})
    return {'game':r['game'],'ply':r['ply'],'SJ':out}
if __name__=='__main__':
    from multiprocessing import Pool
    rows=[json.loads(l) for l in open(sys.argv[1])]
    with Pool(14) as pool, open(sys.argv[2],'w') as fh:
        for i,o in enumerate(pool.imap_unordered(judge_row,rows,chunksize=4)):
            fh.write(json.dumps(o)+'\n')
            if i%100==0: print(i,file=sys.stderr,flush=True)
