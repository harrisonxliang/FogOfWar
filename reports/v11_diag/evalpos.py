"""Judged position set: for each sampled decision of player P, every legal move's true-board value
(C++ kernel depth 5 after the move; king capture = +-WIN) + the viewer features at that moment."""
import json,gzip,glob,sys,random
sys.path.insert(0,'.'); sys.path.insert(0,'/home/mrpotato/classes/6.7980/FogOfWar')
import numpy as np, chess
from ref import WIN, king_capturable
from referee import FowBoard
from bot.cpp_search import cpp_search
from belief.features import ViewTracker
from policy.bc_dataset import canon_move
def judge(b,m,side):
    x=b.copy(stack=False); x.push(m)
    if x.king(not side) is None: return WIN
    if king_capturable(x,side): return -WIN
    return cpp_search(x,side,5)
def run(job):
    f,who,lo,hi,every=job
    d=json.load(gzip.open(f)); fr=d['frames']; side=d['white']==who; key='white' if side else 'black'
    res=d['result']; out=[]
    tr=ViewTracker(side,capture_marks=True); b=FowBoard(); k=0
    for t,frame in enumerate(fr):
        if t>0:
            mv=frame['move']
            if ((t%2)==1)==side: tr.own_move(mv)
            b.push(chess.Move.from_uci(mv))
        tr.observe(frame[key])
        if t+1>=len(fr) or b.turn!=side or not (lo<=t+1<=hi): continue
        k+=1
        if k%every: continue
        played=chess.Move.from_uci(fr[t+1]['move'])
        legal=list(b.generate_pseudo_legal_moves())
        if len(legal)<2: continue
        J=[judge(b,m,side) for m in legal]
        ft=tr.features()
        out.append({'game':d['id'],'t':t,'ply':t+1,'side':side,'result':res,'opp':d['black'] if side else d['white'],
                    'cur':ft.cur.tolist(),'last':ft.last.tolist(),'age':ft.age.tolist(),'inv':ft.inv.tolist(),'plyf':int(ft.ply),
                    'legal':[m.uci() for m in legal],'legal_idx':[canon_move(m,side) for m in legal],
                    'J':[float(x) for x in J],'played':played.uci(),'fen':b.fen()})
    return out
if __name__=='__main__':
    from multiprocessing import Pool
    who=sys.argv[1]; pattern=sys.argv[2]; outp=sys.argv[3]; every=int(sys.argv[4]) if len(sys.argv)>4 else 2
    files=sorted(glob.glob(pattern))
    if len(sys.argv)>5: random.seed(0); files=random.sample(files,min(len(files),int(sys.argv[5])))
    jobs=[(f,who,16,100,every) for f in files]
    with Pool(13) as pool, open(outp,'w') as fh:
        n=0
        for rows in pool.imap_unordered(run,jobs):
            for r in rows: fh.write(json.dumps(r)+'\n'); n+=1
    print('positions',n)
