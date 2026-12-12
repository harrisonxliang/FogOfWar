"""Replay the tracker serially (idle machine) at positions where the loaded run had S=1 and the truth was not sampled."""
import sys, json, gzip, collections, time
sys.argv=['x']; sys.path.insert(0,'.')
from pimc_sf import *
tgt=collections.defaultdict(set)
for f in ['pimc_sf.jsonl','pimc_sf_part2.jsonl']:
    for l in open(f):
        r=json.loads(l)
        if r['S']==1 and not r['truth_in_sample']: tgt[r['game']].add(r['ply'])
out=[]
for gid,plies in sorted(tgt.items()):
    d=json.load(gzip.open(f'{GAMES}/{gid}.json.gz')); me=d['white']==T; fr=d['frames']; key='white' if me else 'black'
    tr=CppTracker(me,cap=100_000,seed=0,time_budget=1.5); fb=FowBoard()
    for p in range(max(plies)):
        if p>0: fb.push(chess.Move.from_uci(fr[p]['move']))
        t0=time.time(); tr.update(fr[p][key]); dt=time.time()-t0
        if (p+1)%2!=(1 if me else 0): continue
        if p+1 in plies:
            w=tr.worlds(); truth=fb.board_fen()
            out.append(dict(game=gid,ply=p+1,S=tr.size(),truth_in=any(b.board_fen()==truth for b in w),upd_s=round(dt,2)))
            print(out[-1],flush=True)
        tr.record_move(chess.Move.from_uci(fr[p+1]['move']))
json.dump(out,open('tracker_collapse_replay.json','w'))
