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
VC={chess.PAWN:100,chess.KNIGHT:300,chess.BISHOP:300,chess.ROOK:500,chess.QUEEN:900,chess.KING:0}
def vis_board(obs,me):
    b=chess.Board(None); b.turn=me
    for sq,c in enumerate(obs):
        if c not in '?-': b.set_piece_at(sq,chess.Piece.from_symbol(c))
    return b
def vis_loss(vb,m,me):
    """Largest net loss to a VISIBLE enemy piece right after m, on the board of what we see."""
    if not vb.is_pseudo_legal(m): return 0.0
    mover=vb.piece_at(m.from_square); victim=vb.piece_at(m.to_square)
    gained=VC[victim.piece_type] if victim is not None and victim.color!=me else 0
    x=vb.copy(stack=False); x.push(m); worst=0.0
    for sq,p in x.piece_map().items():
        if p.color!=me or p.piece_type==chess.KING: continue
        att=x.attackers(not me,sq)
        if not att: continue
        v=VC[p.piece_type]; amin=min(VC[x.piece_at(a).piece_type] or 1e9 for a in att)
        loss=v if not x.attackers(me,sq) else (v-amin if amin<v else 0)
        if sq==m.to_square: loss=max(0,loss-gained)
        worst=max(worst,loss)
    return float(worst)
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
            vb=vis_board(obs,me); vpen={mv:vis_loss(vb,mv,me) for mv in legal}
            out['vis_loss']={mv.uci():v for mv,v in vpen.items() if v>0}
            for name,c,bmul,usevis in (('vis',cfg,1,True),('cr10',dataclasses.replace(cfg,capture_risk=1.0),1,False),
                                       ('cr15',dataclasses.replace(cfg,capture_risk=1.5),1,False),('t2x',cfg,2,False)):
                cr=capture_risk_penalties(obs,me,legal,worlds,c.capture_risk) if c.capture_risk>0 else {}
                extra=dict(cr)
                if usevis:
                    for mv,v in vpen.items():
                        if v>0: extra[mv]=extra.get(mv,0.0)+v
                ch,dg=plan_move(worlds,legal,me,c,bud*bmul,np.random.default_rng(seed),danger_index=0 if tr.danger() else None,
                                log_weights=lw,extra_penalties=extra,ply=p)
                out[name]=ch
            rows.append(out)
        tr.record_move(chess.Move.from_uci(played)); W.record_move(played); ours+=1
    return rows
if __name__=='__main__':
    from multiprocessing import Pool
    files=sorted(glob.glob('v14/*.json.gz'))
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 7) as pool, open('sweep_v14b.jsonl','w') as fh:
        n=0
        for rows in pool.imap_unordered(run_game,files):
            for r in rows: fh.write(json.dumps(r)+'\n')
            n+=len(rows); print(n,file=sys.stderr,flush=True)
