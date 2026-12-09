#!/usr/bin/env python3
"""Offline test of the 2-ply king-threat pass (lean.deep_check) on games1-3.

Same tracker, belief, relaxed boards, check weighting and seed in both arms; the new
arm adds deep_check. Targets: our decision just before each inescapable check
(gt/quiet_check_check.py). Ordinary: every 3rd other decision.
PRE-STATED: (1) new pick prevents every inescapable check (true board) in >= half
of the targets; (2) ordinary picks change in <= 10% with true-board nets no worse;
(3) median deep-pass time keeps a move under 2.5 s.

    OMP_NUM_THREADS=1 .venv/bin/python gt/deep_check_test.py
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

CAND = 'lean_q20_r512'


def run(path):
    import time
    import chess
    from referee import FowBoard
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import make_weighter
    from gt.relax_tracker import RelaxStream
    from gt.lean import make_roots, choose, deep_check, visible_check
    from gt.quiet_check_check import king_hit, safe_moves, allows_inescapable
    from value.loss_anatomy import net_of
    g = json.loads(Path(path).read_text()); side = g['white_name'] == CAND
    key = 'white' if side else 'black'; fr = g['frames']
    tb = FowBoard(); boards = [tb.copy(stack=False)]
    for p in range(1, len(fr)):
        tb.push(chess.Move.from_uci(fr[p]['move'])); boards.append(tb.copy(stack=False))
    own = [p for p in range(len(fr) - 1) if boards[p].turn == side]
    target = None
    if g['result'] == ('0-1' if side else '1-0') and 'King' in g['reason'] and len(own) >= 2:
        bL = boards[own[-1]]
        if bL.king(side) is not None and king_hit(bL, side) and not safe_moves(bL, side):
            target = own[-2]
    tr = CppTracker(side, cap=100_000, seed=0, time_budget=1.5); rt = RelaxStream(side)
    W = make_weighter(str(ROOT / 'belief/B_capmark_int8.onnx'), side); W.topk, W.topk_random = True, 128
    out = []; prev_vis = False
    for k, p in enumerate(range(len(fr) - 1)):
        obs = fr[p][key]; tr.update(obs); rt.update(obs); W.observe(obs)
        if boards[p].turn != side:
            continue
        b = boards[p]; mv = chess.Move.from_uci(fr[p + 1]['move'])
        mult = 8.0 if prev_vis else 3.0
        if p == target or (p // 2) % 3 == 0:
            legal = [m if isinstance(m, chess.Move) else chess.Move.from_uci(str(m)) for m in tr.legal_moves()]
            rng = np.random.default_rng(7 + p)
            roots, ws, _ = make_roots(tr, W, rt, side, obs, 256, 0.5, 0.25, rng, check_mult=mult)
            m1, table = choose(roots, ws, side, legal, 0.2, set())
            t0 = time.monotonic()
            m2, info = deep_check(roots, ws, side, legal, 0.2, set(), table, m1, np.random.default_rng(99 + p))
            dt = time.monotonic() - t0
            row = {'game': path, 'mv': p // 2 + 1, 'target': p == target, 'changed': m1 != m2, 'secs': dt,
                   'flagged': bool(info.get('deep_flags')),
                   'net1': net_of(b, m1, side)[0], 'net2': net_of(b, m2, side)[0]}
            if p == target or m1 != m2:
                row['inesc1'] = allows_inescapable(b, m1, side); row['inesc2'] = allows_inescapable(b, m2, side)
            out.append(row)
        prev_vis = visible_check(obs, side)
        tr.record_move(mv); rt.record_move(mv); W.record_move(mv.uci())
    return out


def main():
    files = [str(f) for d in ('games1', 'games2', 'games3') for f in sorted((ROOT / 'reports' / d).glob('*__*__*.json'))
             if CAND in f.name and 'random' not in f.name and 'baseline' not in f.name]
    with Pool(12) as pool:
        R = [r for rs in pool.map(run, files) for r in rs]
    json.dump(R, open(ROOT / 'reports/games3/deep_check_test.json', 'w'))
    T = [r for r in R if r['target']]
    print(f'(1) targets: {len(T)}; old pick prevents every inescapable check {sum(not r["inesc1"] for r in T)}, '
          f'new pick {sum(not r["inesc2"] for r in T)}; deep pass flagged something in {sum(r["flagged"] for r in T)}')
    O = [r for r in R if not r['target']]
    ch = [r for r in O if r['changed']]
    d = np.array([r['net2'] - r['net1'] for r in ch]) if ch else np.zeros(0)
    print(f'(2) ordinary: {len(O)}; flagged {sum(r["flagged"] for r in O)} ({np.mean([r["flagged"] for r in O]):.1%}); '
          f'pick changed {len(ch)} ({len(ch) / len(O):.1%})')
    if ch:
        print(f'    in changed: mean net change {d.mean():+.2f}; worse by >= 2: {(d <= -2).sum()}, better by >= 2: {(d >= 2).sum()}; '
              f'allows an inescapable check (true board): old {sum(r["inesc1"] for r in ch)}, new {sum(r["inesc2"] for r in ch)}')
    s = np.array([r['secs'] for r in R])
    print(f'(3) deep pass seconds: median {np.median(s):.2f}, p95 {np.percentile(s, 95):.2f}, max {s.max():.2f}')


if __name__ == '__main__':
    main()
