#!/usr/bin/env python3
"""Probe ft_gtcfr on real decisions (games4 staged games vs real bots): tree size, depth,
leaf cost, and how often its pick differs from the move the lean bot played.
Mechanics only (no judgement of move quality).

    .venv/bin/python gt/gtcfr_probe.py --secs 6 --leaf-depth 2 --every 6 --games 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--secs', type=float, default=6.0)
    ap.add_argument('--leaf-depth', type=int, default=2)
    ap.add_argument('--explore', type=float, default=0.25)
    ap.add_argument('--every', type=int, default=6)
    ap.add_argument('--games', type=int, default=4)
    ap.add_argument('--top', type=int, default=8)
    ap.add_argument('--boards', type=int, default=64)
    args = ap.parse_args()
    import chess
    from referee import FowBoard
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import make_weighter
    from gt.relax_tracker import RelaxStream
    from gt.lean import make_roots, visible_check, choose_gtcfr
    cand = 'lean_q20_r512_s1'
    files = [f for f in sorted((ROOT / 'reports/games4_staged').glob('*__*__*.json'))
             if 'random' not in f.name and 'baseline' not in f.name][:args.games]
    for path in files:
        g = json.loads(path.read_text()); side = g['white_name'] == cand
        key = 'white' if side else 'black'; fr = g['frames']
        tr = CppTracker(side, cap=100_000, seed=0, time_budget=1.5); rt = RelaxStream(side)
        W = make_weighter(str(ROOT / 'belief/B_capmark_int8.onnx'), side); W.topk, W.topk_random = True, 128
        prev_vis = False
        for p in range(len(fr) - 1):
            obs = fr[p][key]; tr.update(obs); rt.update(obs); W.observe(obs)
            if (p % 2 == 0) != side:
                continue
            mv = chess.Move.from_uci(fr[p + 1]['move'])
            if (p // 2) % args.every == 3:
                legal = [m if isinstance(m, chess.Move) else chess.Move.from_uci(str(m)) for m in tr.legal_moves()]
                rng = np.random.default_rng(p)
                roots, ws, _ = make_roots(tr, W, rt, side, obs, 256, 0.5, 0.25, rng, check_mult=8.0 if prev_vis else 3.0)
                t0 = time.monotonic()
                best, table, st = choose_gtcfr(roots, ws, side, legal, set(), args.secs, args.leaf_depth, args.explore, 1,
                                             top=args.top, n_boards=args.boards, rng=None, q=0.2)
                dt = time.monotonic() - t0
                top = sorted(table.items(), key=lambda kv: -kv[1][0])[:3]
                print(f'{path.name[:34]:34s} mv{p // 2 + 1:3d} boards {len(roots):3d} moves {len(legal):2d} '
                      f'{dt:4.1f}s nodes {st["nodes"]:7d} sets {st["expanded_sets"]:5d}/{st["sets"]:6d} '
                      f'it {st["iters"]:5d} sims {st["sims"]:5d} leaves {st["leaf_evals"]:6d} ply {st["max_ply"]:2d} '
                      f'deepset {st["deepest_set"]} skip {st["skipped"]} | played {mv.uci()} pick {best.uci()} '
                      f'top {[(u, v[0], v[2]) for u, v in top]}', flush=True)
            prev_vis = visible_check(obs, side)
            tr.record_move(mv); rt.record_move(mv); W.record_move(mv.uci())


if __name__ == '__main__':
    main()
