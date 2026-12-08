"""Stage 1 test of the information-set solver (gt/solver.py) on v14's 667 benchmark
positions (same positions and tracker/belief setup as reports/v15/sweep_v15.py).

Arms (all from the same root boards, deterministic given the seed):
  gt      equilibrium choice: our second move shared across states we cannot tell apart
  pimc    same tree and leaves, second move tailored per state (strategy fusion)
  screen  2-ply: best value after the opponent's best capture sequence on every root
Baselines (paired, same positions): v14 replay runs v14 and v14_2
(reports/v17/sweep_v17.jsonl) and v14's arena move.

PREDICTIONS, written before the run (grade_gt.py):
  P1  gt avoidable-loss rate <= 4.0% (v14 runs 6.6-7.2%), paired CI excluding 0
  P2  gt piece-blunder rate (>= 300cp Stockfish regret) <= v14's (~9%)
  P3  gt mean Stockfish regret no worse than v14 by more than 10cp (positional
      judgement here is the kernel's, weaker than v14's Stockfish)
  P4  gt beats pimc on avoidable losses (the information-set structure matters)
KILL: if P1 fails (gt not clearly below v14 on avoidable losses), stop and rethink
before building stage 2.

    cd reports/v18 && ../../.venv/bin/python sweep_gt.py 14 [n_games]
"""
import glob
import gzip
import json
import os
import sys
import time
import zlib

R = '/home/mrpotato/classes/6.7980/FogOfWar'
sys.path.insert(0, R)
import chess
import numpy as np

CAP = R + '/belief/B_capmark_int8.onnx'
T = "baby there's no plane"
GAMES = '/tmp/claude-1000/s/398233321973/scratchpad/v14'
N_ROOTS = int(os.environ.get('N_ROOTS', 64))
K = int(os.environ.get('K', 8))
OUT = os.environ.get('OUT', 'sweep_gt.jsonl')


def run_game(path):
    from tracker.cpp_tracker import CppTracker
    from bot.configs import for_method
    from bot.beliefs import make_weighter
    from bot.breadth import mixture_boards
    from referee import FowBoard
    from gt.solver import decide
    cfg = for_method('A', eval_mode='stockfish', belief_onnx=CAP)
    d = json.load(gzip.open(path)); me = d['white'] == T; fr = d['frames']; key = 'white' if me else 'black'
    tr = CppTracker(me, cap=100_000, seed=0, time_budget=1.5)
    W = make_weighter(CAP, me); W.topk = cfg.belief_topk > 0; W.topk_random = int(cfg.belief_topk_random)
    rows, ours = [], 0
    for p in range(len(fr) - 1):
        obs = fr[p][key]; tr.update(obs); W.observe(obs)
        if (p + 1) % 2 != (1 if me else 0):
            continue
        played = fr[p + 1]['move']
        if p + 1 >= 16 and ours % 2 == 0:
            t0 = time.time()
            seed = zlib.crc32(f"{d['id']}{p}".encode())
            legal = [m if isinstance(m, chess.Move) else chess.Move.from_uci(str(m)) for m in tr.legal_moves()]
            allw = tr.worlds(); worlds, lw = allw, None
            if len(allw) > 1:
                worlds, lw, _ = W.score_worlds(allw, np.random.default_rng(seed), max_scored=1536)
            draws = mixture_boards(worlds, lw, allw, N_ROOTS, 0.5, np.random.default_rng(seed + 1)) if len(allw) > 1 else [allw[0]]
            cnt = {}
            for b in draws:
                cnt.setdefault(b.board_fen(), [b, 0])[1] += 1
            roots = []
            for b, c in cnt.values():
                x = FowBoard(b.fen()); x.turn = me
                roots.append((x, c))
            res = decide([x for x, _ in roots], [c for _, c in roots], me, legal, k=K)
            rows.append({'game': d['id'], 'ply': p + 1, 'played': played, 'S': tr.size(), 'roots': len(roots),
                         'gt': res['move'], 'pimc': res['pimc'], 'screen': res['screen'],
                         'shortlist': res['shortlist'], 'vals': res['vals'], 'secs': time.time() - t0})
        tr.record_move(chess.Move.from_uci(played)); W.record_move(played); ours += 1
    return rows


if __name__ == '__main__':
    from multiprocessing import Pool
    files = sorted(glob.glob(GAMES + '/*.json.gz'))
    if len(sys.argv) > 2:
        files = files[:int(sys.argv[2])]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 14) as pool, open(OUT, 'w') as fh:
        n = 0
        for rows in pool.imap_unordered(run_game, files):
            for r in rows:
                fh.write(json.dumps(r) + '\n')
            fh.flush()
            n += len(rows); print(n, file=sys.stderr, flush=True)
