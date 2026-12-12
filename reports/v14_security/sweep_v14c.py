"""Replay v14 (origin/v14 + security port, branch v14-security) on its own arena positions.
Arms per position (same seed, budget = arena time spent / 2.5 ~ arena compute): base v14, +security quiet-only, +security all moves."""
import json,gzip,glob,sys,zlib,collections,time,dataclasses
R='/home/mrpotato/classes/6.7980/FogOfWar'; sys.path.insert(0,R)
import numpy as np, chess
from tracker.cpp_tracker import CppTracker
from bot.configs import for_method
from bot.planner import plan_move
from bot.beliefs import make_weighter
from bot.entry import add_plausibility, set_endgame_terms, set_piece_exposure, set_kernel_toggles
from bot.opening_prior import add_opening_prior
from bot.capture_risk import capture_risk_penalties
from bot.security import add_security_penalty
from referee import FowBoard
from bot.security import _net_loss, VALUE_CP, exposure
def losses(boards,legal,me):
    """(n_boards, n_moves) net loss matrix; king moves 0."""
    bs=[]
    for b in boards:
        b=b.copy(stack=False); b.turn=me; bs.append(b)
    L=np.zeros((len(bs),len(legal)))
    for j,mv in enumerate(legal):
        pc=bs[0].piece_at(mv.from_square)
        if pc is None or pc.piece_type==chess.KING: continue
        val=VALUE_CP[mv.promotion] if mv.promotion else VALUE_CP[pc.piece_type]
        for i,b in enumerate(bs): L[i,j]=_net_loss(b,mv,me,val)
    return L
def softmax(x):
    x=np.asarray(x,float); x=x-x.max(); e=np.exp(x); return e/e.sum()
CAP=R+'/belief/B_capmark_int8.onnx'; SF=R+'/third_party/stockfish/linux/stockfish'
T="baby there's no plane"
def run_game(path):
    rows=[]
    cfg=for_method('A',eval_mode='stockfish',sf_path=SF,belief_onnx=CAP)
    set_endgame_terms(cfg.endgame_terms>0); set_piece_exposure(cfg.piece_exposure); set_kernel_toggles(cfg)
    cq=dataclasses.replace(cfg,sec_pen=1.0,sec_quiet_only=1.0); ca=dataclasses.replace(cfg,sec_pen=1.0,sec_quiet_only=0.0)
    d=json.load(gzip.open(path)); me=d['white']==T; fr=d['frames']; key='white' if me else 'black'; ci=0 if me else 1
    tr=CppTracker(me,cap=100_000,seed=0,time_budget=1.5); W=make_weighter(CAP,me); W.topk=cfg.belief_topk>0; W.topk_random=int(cfg.belief_topk_random)
    fb=FowBoard(); ours=0
    for p in range(len(fr)-1):
        if p>0: fb.push(chess.Move.from_uci(fr[p]['move']))
        obs=fr[p][key]; tr.update(obs); W.observe(obs)
        if (p+1)%2!=(1 if me else 0): continue
        played=fr[p+1]['move']
        if p+1>=16 and ours%2==0:
            legal=tr.legal_moves(); seed=zlib.crc32(f"{d['id']}{p}".encode())
            spent=fr[p]['clocks'][ci]-fr[p+1]['clocks'][ci]+2.0; bud=max(0.3,spent/2.5)
            worlds=tr.worlds(); allw=worlds; lw=None
            if len(worlds)>1:
                worlds,lw,_=W.score_worlds(worlds,np.random.default_rng(seed),max_scored=1536)
            if lw is not None and cfg.belief_temp!=1.0: lw=np.asarray(lw,float)/cfg.belief_temp
            if lw is not None and cfg.plaus_temp>0: lw=add_plausibility(lw,worlds,me,cfg)
            if cfg.opening_prior>0 and len(worlds)>1:
                lw=add_opening_prior(lw if lw is not None else np.zeros(len(worlds)),worlds,2*ours+(0 if me else 1),cfg.opening_alpha)
            crisk=capture_risk_penalties(obs,me,legal,worlds,cfg.capture_risk) if cfg.capture_risk>0 else {}
            out={'game':d['id'],'ply':p+1,'fen':fb.fen(),'played':played,'spent':spent,'S':tr.size()}
            lw=np.zeros(len(worlds)) if lw is None else lw   # 1 world / unscored: flat
            out['flat']=bool(np.ptp(lw)==0)
            L=losses(worlds,legal,me)
            uni=exposure(allw,legal,me,np.random.default_rng(seed^7),200)
            tb=fb.copy(stack=False); tb.turn=me
            out['moves']={mv.uci():{'uni':uni.get(mv,0.0)} for mv in legal}
            for tp in (1,3):
                w=softmax(np.asarray(lw,float)/tp); E=w@L; P=w@(L>0)
                for j,mv in enumerate(legal):
                    out['moves'][mv.uci()][f'e{tp}']=float(E[j]); out['moves'][mv.uci()][f'p{tp}']=float(P[j])
            P0=(L>0).mean(0)
            for j,mv in enumerate(legal):
                dm=out['moves'][mv.uci()]; dm['p_scored_flat']=float(P0[j])
                pc=tb.piece_at(mv.from_square)
                dm['truth']=0.0 if pc is None or pc.piece_type==chess.KING else _net_loss(tb,mv,me,VALUE_CP[mv.promotion] if mv.promotion else VALUE_CP[pc.piece_type])
            for tp in (1,3):
                extra=dict(crisk)
                for mv in legal:
                    e=out['moves'][mv.uci()][f'e{tp}']
                    if e>0: extra[mv]=extra.get(mv,0.0)+e
                ch,dg=plan_move(worlds,legal,me,cfg,bud,np.random.default_rng(seed),danger_index=0 if tr.danger() else None,
                                log_weights=lw,extra_penalties=extra,ply=p)
                out[f'bel{tp}']=ch
            rows.append(out)
        tr.record_move(chess.Move.from_uci(played)); W.record_move(played); ours+=1
    return rows
if __name__=='__main__':
    from multiprocessing import Pool
    files=sorted(glob.glob('v14/*.json.gz'))
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 7) as pool, open('sweep_v14c.jsonl','w') as fh:
        n=0
        for rows in pool.imap_unordered(run_game,files):
            for r in rows: fh.write(json.dumps(r)+'\n')
            n+=len(rows); print(n,file=sys.stderr,flush=True)
