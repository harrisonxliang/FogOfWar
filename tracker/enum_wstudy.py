#!/usr/bin/env python3
"""Would a carried path weight (particle-filter style) rank the truth better at
the cap cut than the memoryless prior? Plain expansion + prior cut (v17 policy
decides survivors); at every prior cut the probe reports the truth's rank under
  prior | weight | prior + lam * weight (lam .5, 1, 2).
weight_mode 1: uniform-random opponent, w += -log(#pseudo-legal moves of parent)
weight_mode 2: cumulative prior, w += prior score of the child at each cut step

    python tracker/enum_wstudy.py --mode 1 --games 40 --out data/enum/wstudy1.json
"""
import argparse, ctypes as C, json, sys
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
D = Path('../FogOfWar/local_games/arena_ours')


def one(job):
    gid, sd, mode = job
    import chess
    from tracker.cpp_tracker import CppTracker, fields_from_board
    from bot.beliefs import CapmarkWeighter
    from referee import FowBoard
    side = sd == 'w'; name = 'white' if side else 'black'
    frames = json.loads((D / f'{gid}.json').read_text())['frames']
    t = CppTracker(side, cap=100_000, time_budget=1.5, park=100_000)
    L = t.lib
    L.ft_set_probe.argtypes = [C.c_void_p, C.POINTER(C.c_ulonglong)]
    L.ft_probe.argtypes = [C.c_void_p, C.POINTER(C.c_double)]
    L.ft_set_weight_mode.argtypes = [C.c_void_p, C.c_longlong]; L.ft_set_weight_mode(t.handle, mode)
    w = CapmarkWeighter('belief/B_capmark_int8.onnx', side)
    true = FowBoard(); cuts = []
    for i in range(len(frames) - 1):
        obs = frames[i][name]; w.observe(obs)
        if t.size() >= 5000: t.set_prior(w.log_marginals(), keep_top=0.85)
        L.ft_set_probe(t.handle, fields_from_board(true))
        t.update(obs)
        pr = (C.c_double * 8)(); L.ft_probe(t.handle, pr)
        if pr[0] > 0 and pr[1] > 0:
            cuts.append({'ply': i, 'n': pr[0], 'cut': pr[3], 'r': list(pr[2:3]) + list(pr[4:8])})
        mv = chess.Move.from_uci(frames[i + 1]['move'])
        if true.turn == side:
            w.record_move(mv.uci()); t.record_move(mv)
        true.push(mv)
    return {'game': gid, 'side': sd, 'cuts': cuts}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', type=int, default=1); ap.add_argument('--games', type=int, default=40)
    ap.add_argument('--jobs', type=int, default=1); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    games = json.load(open('data/enum/capgames.json'))[:a.games]
    with Pool(a.jobs) as p:
        res = p.map(one, [(g, s, a.mode) for g, s in games])
    json.dump(res, open(a.out, 'w'))
    import numpy as np
    cuts = [c for r in res for c in r['cuts']]
    names = ['prior', 'weight', 'p+.5w', 'p+1w', 'p+2w']
    print(f'mode {a.mode}: {len(cuts)} prior cuts with the truth among the children')
    for k, nm in enumerate(names):
        kept = np.mean([c['r'][k] < 0.85 * c['cut'] for c in cuts])
        pct = np.median([c['r'][k] / c['n'] for c in cuts])
        lost = [c for c in cuts if c['r'][0] >= 0.85 * c['cut']]
        saved = np.mean([c['r'][k] < 0.85 * c['cut'] for c in lost]) if lost else float('nan')
        print(f'  {nm:7} truth in kept top {kept:6.1%}   median rank {pct:5.1%} from top   '
              f'of the {len(lost)} cuts the prior loses: kept {saved:5.1%}')
