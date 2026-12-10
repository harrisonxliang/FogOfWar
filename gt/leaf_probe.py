#!/usr/bin/env python3
"""Leaf depth vs tree size in gtcfr, on real decisions.

Replays games6 decisions as the current bot runs them (belief-guided cap 0.75, 512 boards,
diverse 64 tree boards, top-8 shortlist), then solves each decision with the SAME boards and
candidate moves at several settings:
  L0, L1, L2 at the bot's 6 s     (leaf = kernel search of depth 0 = quiescence, 1, 2)
  refL2, refL0 at 24 s            (two slow references, one per leaf family)
Records tree nodes, depth of our deepest expanded decision, and the picked move; reports
agreement of each 6 s setting with each reference. Agreement with refL2 favours L2 and
agreement with refL0 favours L0 (same leaf family), so look at both.
Decision rule (stated before running): play games with L0 or L1 if its tree is much larger and
it agrees with BOTH references at least as often as L2 does.

    .venv/bin/python gt/leaf_probe.py --games 8 --every 5 --jobs 2
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

CAND = 'lean_q20_r512_g6_L2'
CONFIGS = {'L0': (0, 6.0), 'L1': (1, 6.0), 'L2': (2, 6.0), 'refL2': (2, 24.0), 'refL0': (0, 24.0)}
EVERY = 5


def run(path):
    import chess
    from referee import FowBoard  # noqa: F401
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import make_weighter
    from gt.relax_tracker import RelaxStream
    from gt.lean import make_roots, visible_check, choose_gtcfr
    g = json.loads(Path(path).read_text()); side = g['white_name'] == CAND
    key = 'white' if side else 'black'; fr = g['frames']
    tr = CppTracker(side, cap=100_000, seed=0, time_budget=1.5); rt = RelaxStream(side)
    W = make_weighter(str(ROOT / 'belief/B_capmark_int8.onnx'), side); W.topk, W.topk_random = True, 128
    out, prev_vis = [], False
    for p in range(len(fr) - 1):
        obs = fr[p][key]; W.observe(obs)
        tr.set_prior(W.log_marginals(), 0.25)
        tr.update(obs); rt.update(obs)
        if (p % 2 == 0) != side:
            continue
        mv = chess.Move.from_uci(fr[p + 1]['move']); n = p // 2 + 1
        if 8 <= n <= 45 and n % EVERY == 0:
            legal = [m if isinstance(m, chess.Move) else chess.Move.from_uci(str(m)) for m in tr.legal_moves()]
            if len(legal) > 1:
                rng = np.random.default_rng(p)
                roots, ws, _ = make_roots(tr, W, rt, side, obs, 512, 0.5, 0.25, rng, check_mult=8.0 if prev_vis else 3.0)
                row = {'game': Path(path).name, 'mv': n, 'S': tr.size()}
                for name, (depth, secs) in CONFIGS.items():
                    best, table, st = choose_gtcfr(roots, ws, side, legal, set(), secs, depth, 0.25, 1,
                                                   top=8, n_boards=64, diverse=True, rng=None, q=0.2)
                    row[name] = {'pick': best.uci(), 'nodes': st['nodes'], 'deep': st['deepest_set'],
                                 'ply': st['max_ply'], 'leaves': st['leaf_evals']}
                out.append(row)
                print(json.dumps(row), flush=True)
        prev_vis = visible_check(obs, side)
        tr.record_move(mv); rt.record_move(mv); W.record_move(mv.uci())
    return out


def main():
    global EVERY
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--games', type=int, default=8); ap.add_argument('--every', type=int, default=5)
    ap.add_argument('--jobs', type=int, default=2)
    args = ap.parse_args()
    EVERY = args.every
    files = sorted(str(f) for f in (ROOT / 'reports/games6_gtcfr').glob('*__*__*.json') if CAND in f.name)[::3][:args.games]
    with Pool(args.jobs) as pool:
        res = [r for rows in pool.map(run, files) for r in rows]
    json.dump(res, open(ROOT / 'reports/games6_gtcfr/leaf_probe.json', 'w'))
    print(f'\n{len(res)} decisions from {len(files)} games')
    print(f"{'setting':8s} {'nodes med':>10} {'p10':>7} {'p90':>8} {'our depth':>9} {'max ply':>7}  agree refL2  agree refL0")
    for name in CONFIGS:
        nd = [r[name]['nodes'] for r in res]
        print(f"{name:8s} {np.median(nd):10.0f} {np.percentile(nd, 10):7.0f} {np.percentile(nd, 90):8.0f} "
              f"{np.mean([r[name]['deep'] for r in res]):9.2f} {np.mean([r[name]['ply'] for r in res]):7.1f}  "
              f"{np.mean([r[name]['pick'] == r['refL2']['pick'] for r in res]):11.0%}  "
              f"{np.mean([r[name]['pick'] == r['refL0']['pick'] for r in res]):11.0%}")
    print(f"references agree with each other: {np.mean([r['refL2']['pick'] == r['refL0']['pick'] for r in res]):.0%}")


if __name__ == '__main__':
    main()
