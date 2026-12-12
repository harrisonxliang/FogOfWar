"""For positions where plain v14 walked into a capture: capture the planner's final (moves x worlds) table
and compare the walk-in move with the best alternative in worlds where its destination is attacked vs safe."""
import json,gzip,sys,zlib,dataclasses,collections
sys.path.insert(0,'/home/mrpotato/classes/6.7980/FogOfWar')
import numpy as np, chess
import sweep_v14 as S
import bot.planner as PL
from bot.security import _net_loss, VALUE_CP
CAP=[]
_orig=PL.choose
def spy(moves,values,weights=None,**kw):
    f=sys._getframe(1).f_locals
    boards=f.get('stage_picked') if 'stage_picked' in f and f.get('deep') is not None and list(moves)==[m.uci() for m in f['deep']] else f.get('picked')
    CAP.append((list(moves),np.array(values,float),None if weights is None else np.array(weights,float),list(boards)))
    return _orig(moves,values,weights=weights,**kw)
PL.choose=spy
B={(r['game'],r['ply']):r for r in map(json.loads,open('sweep_v14.jsonl'))}
C={(r['game'],r['ply']):r for r in map(json.loads,open('sweep_v14c.jsonl'))}
targets=collections.defaultdict(set)
for k,r in C.items():
    if k in B and r['moves'].get(B[k]['base'],{}).get('truth',0)>0: targets[k[0]].add(k[1])
def run(gid):
    from tracker.cpp_tracker import CppTracker
    from bot.configs import for_method
    from bot.beliefs import make_weighter
    from bot.entry import add_plausibility, set_endgame_terms, set_piece_exposure, set_kernel_toggles
    from bot.opening_prior import add_opening_prior
    from bot.capture_risk import capture_risk_penalties
    from referee import FowBoard
    cfg=for_method('A',eval_mode='stockfish',sf_path=S.SF,belief_onnx=S.CAP)
    set_endgame_terms(cfg.endgame_terms>0); set_piece_exposure(cfg.piece_exposure); set_kernel_toggles(cfg)
    d=json.load(gzip.open(f'v14/{gid}.json.gz')); me=d['white']==S.T; fr=d['frames']; key='white' if me else 'black'; ci=0 if me else 1
    tr=CppTracker(me,cap=100_000,seed=0,time_budget=1.5); W=make_weighter(S.CAP,me); W.topk=True; W.topk_random=int(cfg.belief_topk_random)
    fb=FowBoard(); ours=0; out=[]
    for p in range(len(fr)-1):
        if p>0: fb.push(chess.Move.from_uci(fr[p]['move']))
        obs=fr[p][key]; tr.update(obs); W.observe(obs)
        if (p+1)%2!=(1 if me else 0): continue
        played=fr[p+1]['move']
        if p+1 in targets[gid]:
            legal=tr.legal_moves(); seed=zlib.crc32(f"{gid}{p}".encode())
            spent=fr[p]['clocks'][ci]-fr[p+1]['clocks'][ci]+2.0; bud=max(0.3,spent/2.5)
            worlds=tr.worlds()
            worlds,lw,_=W.score_worlds(worlds,np.random.default_rng(seed),max_scored=1536) if len(worlds)>1 else (worlds,None,{})
            if lw is not None and cfg.plaus_temp>0: lw=add_plausibility(lw,worlds,me,cfg)
            if cfg.opening_prior>0 and len(worlds)>1:
                lw=add_opening_prior(lw if lw is not None else np.zeros(len(worlds)),worlds,2*ours+(0 if me else 1),cfg.opening_alpha)
            crisk=capture_risk_penalties(obs,me,legal,worlds,cfg.capture_risk)
            CAP.clear()
            ch,dg=PL.plan_move(worlds,legal,me,cfg,bud,np.random.default_rng(seed),danger_index=0 if tr.danger() else None,
                               log_weights=lw,extra_penalties=dict(crisk),ply=p)
            walk=B[(gid,p+1)]['base']
            if CAP:
                moves,V,w,boards=CAP[-1]
                w=np.ones(V.shape[1])/V.shape[1] if w is None else w/w.sum()
                tb=fb.copy(stack=False); tb.turn=me; mw=chess.Move.from_uci(walk); pc=tb.piece_at(mw.from_square)
                val=VALUE_CP[mw.promotion] if mw.promotion else VALUE_CP[pc.piece_type]
                rec={'game':gid,'ply':p+1,'walk':walk,'chosen_now':ch,'true_loss':_net_loss(tb,mw,me,val),'in_table':walk in moves,
                     'n_worlds':len(boards),'n_moves':len(moves)}
                if walk in moves and len(boards)==V.shape[1]:
                    i=moves.index(walk)
                    att=[]
                    for b in boards:
                        bb=b.copy(stack=False); bb.turn=me; att.append(_net_loss(bb,mw,me,val)>0)
                    att=np.array(att)
                    agg=(V*w).sum(1); others=[j for j in range(len(moves)) if j!=i]
                    alt=max(others,key=lambda j:agg[j]) if others else None
                    rec.update(frac_att=float(w[att].sum()),alt=moves[alt] if alt is not None else None)
                    if alt is not None:
                        diff=V[i]-V[alt]
                        rec['diff_att']=float((diff[att]*w[att]).sum()/w[att].sum()) if att.any() else None
                        rec['diff_safe']=float((diff[~att]*w[~att]).sum()/w[~att].sum()) if (~att).any() else None
                        rec['agg_gap']=float(agg[i]-agg[alt])
                out.append(rec)
        tr.record_move(chess.Move.from_uci(played)); W.record_move(played); ours+=1
    return out
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(7) as pool, open('why_walk.jsonl','w') as fh:
        for rows in pool.imap_unordered(run,sorted(targets)):
            for r in rows: fh.write(json.dumps(r)+'\n')
    print('done',sum(len(v) for v in targets.values()))
