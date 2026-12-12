"""Per-move belief-weighted value and piece-loss mass under v11's weighting (temp 3 + plausibility + opening prior, eps 0.3)."""
import json,gzip,sys,zlib,collections
V11='/home/mrpotato/classes/6.7980/fow-v11'
sys.path.insert(0,V11)
import numpy as np, chess
from tracker.cpp_tracker import CppTracker
from bot.configs import for_method
from bot.beliefs import make_weighter
from bot.entry import add_plausibility, set_endgame_terms
from bot.opening_prior import add_opening_prior
from bot.cpp_search import cpp_search
CAP='/home/mrpotato/classes/6.7980/FogOfWar/belief/B_capmark_int8.onnx'
T="baby there's no plane"; NW=48; EPS=0.3; WIN=100_000
E={(r['game'],r['ply']):r for r in map(json.loads,open('evalpos_v11_sub.jsonl'))}
def kc(b,c):
    k=b.king(c); return k is None or b.is_attacked_by(not c,k)
def v3(b,m,me):
    if not b.is_pseudo_legal(m): return None
    x=b.copy(stack=False); x.push(m)
    if x.king(not me) is None: return WIN
    if kc(x,me): return -WIN
    return cpp_search(x,me,3)
def run_game(args):
    gid,plies=args; rows=[]
    cfg=for_method('A'); set_endgame_terms(cfg.endgame_terms>0)
    d=json.load(gzip.open(f'ours/{gid}.json.gz')); me=d['white']==T; fr=d['frames']; key='white' if me else 'black'
    tr=CppTracker(me,cap=100_000,seed=0,time_budget=1.5); W=make_weighter(CAP,me); ours=0
    for p in range(max(plies)):
        obs=fr[p][key]; W.observe(obs); tr.update(obs)
        if (p+1)%2!=(1 if me else 0): continue
        played=fr[p+1]['move']; legal=tr.legal_moves()
        if p+1 in plies:
            rng=np.random.default_rng(zlib.crc32(f'{gid}{p}'.encode()))
            worlds=tr.worlds(); lw=None
            if len(worlds)>1: worlds,lw,_=W.score_worlds(worlds,rng,max_scored=1536); worlds=list(worlds)
            if lw is not None: lw=np.asarray(lw,float)/cfg.belief_temp
            if lw is not None and cfg.plaus_temp>0: lw=add_plausibility(lw,worlds,me,cfg)
            if cfg.opening_prior>0 and len(worlds)>1:
                lw=add_opening_prior(lw if lw is not None else np.zeros(len(worlds)),worlds,2*ours+(0 if me else 1),cfg.opening_alpha)
            n=len(worlds)
            if lw is not None:
                w=np.exp(lw-np.max(lw)); w/=w.sum(); pr=(1-EPS)*w+EPS/n
            else: pr=np.full(n,1/n)
            idx=np.arange(n) if n<=NW else rng.choice(n,NW,replace=False,p=pr)
            aw=pr[idx]/pr[idx].sum()
            M=np.full((len(legal),len(idx)),np.nan)
            for j,i in enumerate(idx):
                b=worlds[int(i)].copy(stack=False); b.turn=me
                for a,m in enumerate(legal):
                    v=v3(b,m,me)
                    if v is not None: M[a,j]=max(-3000,min(3000,v))
            best=np.nanmax(M,axis=0)
            out={}
            for a,m in enumerate(legal):
                ok=~np.isnan(M[a]); ww=aw[ok]/aw[ok].sum() if ok.any() else None
                if ww is None: continue
                out[m.uci()]=[float(M[a,ok]@ww), float(((best[ok]-M[a,ok])>=300)@ww), float(M[a,ok].min())]
            rows.append({'game':gid,'ply':p+1,'n':n,'mv':out})
        tr.record_move(chess.Move.from_uci(played)); W.record_move(played); ours+=1
    return rows
if __name__=='__main__':
    from multiprocessing import Pool
    by=collections.defaultdict(set)
    for g,p in E: by[g].add(p)
    with Pool(13) as pool, open('calib_v11.jsonl','w') as fh:
        n=0
        for rows in pool.imap_unordered(run_game,list(by.items())):
            for r in rows: fh.write(json.dumps(r)+'\n')
            n+=len(rows); print(n,file=sys.stderr,flush=True)
