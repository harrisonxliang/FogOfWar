"""Replay v11 (tag arena-v11-live) offline on judged positions, mirroring bot/entry.py's pipeline.
Budgets per position: arena wall time spent / 3 (~arena compute on this ~3x faster box), arena time (x1), and x1 with another seed."""
import json,gzip,sys,zlib,collections,time
V11='/home/mrpotato/classes/6.7980/fow-v11'
sys.path.insert(0,V11)
import numpy as np, chess
from tracker.cpp_tracker import CppTracker
from tracker.tracker import world_key
from bot.configs import for_method
from bot.planner import plan_move
from bot.beliefs import make_weighter
from bot.entry import add_plausibility, set_endgame_terms
from bot.opening_prior import add_opening_prior
from referee import FowBoard
CAP='/home/mrpotato/classes/6.7980/FogOfWar/belief/B_capmark_int8.onnx'
SF=V11+'/third_party/stockfish/linux/stockfish'
T="baby there's no plane"
E={(r['game'],r['ply']):r for r in map(json.loads,open('evalpos_v11_sub.jsonl'))}
def run_game(args):
    gid,plies=args; rows=[]
    cfg=for_method('A',eval_mode='stockfish',sf_path=SF)
    import dataclasses; cfgwp=dataclasses.replace(cfg,wp_scale=600.0)
    set_endgame_terms(cfg.endgame_terms>0)
    d=json.load(gzip.open(f'ours/{gid}.json.gz')); me=d['white']==T; fr=d['frames']; key='white' if me else 'black'; ci=0 if me else 1
    tr=CppTracker(me,cap=100_000,seed=0,time_budget=1.5); W=make_weighter(CAP,me)
    ours=0; fb=FowBoard()
    for p in range(max(plies)):
        if p>0: fb.push(chess.Move.from_uci(fr[p]['move']))
        obs=fr[p][key]; W.observe(obs)
        if tr.size()>=5000 and hasattr(tr,'set_prior'): tr.set_prior(W.log_marginals())
        tr.update(obs)
        if (p+1)%2!=(1 if me else 0): continue
        played=fr[p+1]['move']; legal=tr.legal_moves()
        if p+1 in plies:
            seed=zlib.crc32(f'{gid}{p}'.encode())
            spent=fr[p]['clocks'][ci]-fr[p+1]['clocks'][ci]+2.0
            worlds=tr.worlds(); lw=None
            if len(worlds)>1:
                worlds,lw,_=W.score_worlds(worlds,np.random.default_rng(seed),max_scored=1536); worlds=list(worlds)
            raw=None if lw is None else np.asarray(lw,float)
            def pipe(temp):
                if raw is None: return None
                l=raw/temp
                if cfg.plaus_temp>0: l=add_plausibility(l,worlds,me,cfg)
                if cfg.opening_prior>0 and len(worlds)>1: l=add_opening_prior(l,worlds,2*ours+(0 if me else 1),cfg.opening_alpha)
                return l
            lw15=pipe(1.5)
            if lw is not None and cfg.belief_temp!=1.0: lw=np.asarray(lw,float)/cfg.belief_temp
            if lw is not None and cfg.plaus_temp>0: lw=add_plausibility(lw,worlds,me,cfg)
            if cfg.opening_prior>0 and len(worlds)>1:
                base=lw if lw is not None else np.zeros(len(worlds))
                lw=add_opening_prior(base,worlds,2*ours+(0 if me else 1),cfg.opening_alpha)
            out={'game':gid,'ply':p+1,'spent':spent,'S':tr.size()}
            truth=fb.board_fen(); ti=next((i for i,w in enumerate(worlds) if w.board_fen()==truth),None)
            out['truth_present']=ti is not None
            base_lw=np.zeros(len(worlds)) if lw is None else np.asarray(lw,float)
            W2=list(worlds); L2=base_lw.copy()
            if ti is None:
                tb=type(worlds[0])(fb.fen()); tb.turn=me; W2.append(tb); L2=np.append(L2,np.median(base_lw)); ti=len(W2)-1
            cover_lw=L2
            pw=np.exp(L2-L2.max()); pw/=pw.sum(); out['truth_w']=float(pw[ti])
            tw=max(0.25,pw[ti]); q=np.delete(pw,ti); q=(1-tw)*q/q.sum() if q.sum()>0 else q; pw2=np.insert(q,ti,tw)
            orc_lw=np.log(np.maximum(pw2,1e-300))
            for name,wl,ll,cf in (('wp600_cover',W2,cover_lw,cfgwp),('wp600_t15',worlds,lw15,cfgwp),('cp_t15',worlds,lw15,cfg)):
                bud,s=spent,seed
                t0=time.monotonic()
                ch,dg=plan_move(wl,legal,me,cf,bud,np.random.default_rng(s),
                                danger_index=0 if tr.danger() else None,log_weights=ll,ply=p)
                out[name]=ch; out['r_'+name]=dg.get('completed_rounds',0); out['t_'+name]=time.monotonic()-t0
            rows.append(out)
        tr.record_move(chess.Move.from_uci(played)); W.record_move(played); ours+=1
    return rows
if __name__=='__main__':
    from multiprocessing import Pool
    by=collections.defaultdict(set)
    for g,p in E: by[g].add(p)
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 7) as pool, open('sweep_wp2.jsonl','w') as fh:
        n=0
        for rows in pool.imap_unordered(run_game,list(by.items())):
            for r in rows: fh.write(json.dumps(r)+'\n')
            n+=len(rows); print(n,file=sys.stderr,flush=True)
