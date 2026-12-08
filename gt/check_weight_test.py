#!/usr/bin/env python3
"""Offline test of check weighting: re-decide every lean decision with weights 1 vs 3/8.

Same tracker, belief and root sample for both arms (same rng seed per decision), so
the pick can differ only where some root board has our king in check.
PRE-STATED: in decisions really in a hidden check, king-losing picks drop by >= half;
in decisions NOT in check, the pick changes in <= 5% and true-board nets do not get worse.

    OMP_NUM_THREADS=1 .venv/bin/python gt/check_weight_test.py reports/games1 --candidate lean_q20_r512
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


def run(args):
    path, cand, base, after = args
    import chess
    from referee import FowBoard
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import make_weighter
    from gt.lean import make_roots, choose, visible_check, in_check
    from value.loss_anatomy import net_of
    g = json.loads(Path(path).read_text())
    side = g['white_name'] == cand; key = 'white' if side else 'black'; fr = g['frames']
    tr = CppTracker(side, cap=100_000, seed=0, time_budget=1.5)
    W = make_weighter(str(ROOT / 'belief/B_capmark_int8.onnx'), side); W.topk, W.topk_random = True, 128
    tb = FowBoard(); out = []; prev_vis = False; k = 0
    for p in range(len(fr) - 1):
        if p > 0:
            tb.push(chess.Move.from_uci(fr[p]['move']))
        obs = fr[p][key]; tr.update(obs); W.observe(obs)
        if tb.turn != side:
            continue
        mv = chess.Move.from_uci(fr[p + 1]['move'])
        k += 1
        mult = after if prev_vis else base
        vis = visible_check(obs, side)
        legal = [m if isinstance(m, chess.Move) else chess.Move.from_uci(str(m)) for m in tr.legal_moves()]
        rng = np.random.default_rng(1000 + k)
        roots, ws, info = make_roots(tr, W, None, side, obs, 512, 0.5, 0.0, rng)
        real = in_check(tb, side)
        row = {'mv': p // 2 + 1, 'vis': vis, 'hidden_check': real and not vis, 'chk_boards': info['check_boards'],
               'mult': mult, 'changed': False}
        if info['check_boards'] and not vis and legal:
            ws2 = [w * (mult if in_check(x, side) else 1) for x, w in zip(roots, ws)]
            m1, _ = choose(roots, ws, side, legal, 0.2, set())
            m2, _ = choose(roots, ws2, side, legal, 0.2, set())
            n1, n2 = net_of(tb, m1, side)[0], net_of(tb, m2, side)[0]
            row.update({'changed': m1 != m2, 'net1': n1, 'net2': n2, 'm1': m1.uci(), 'm2': m2.uci()})
        out.append(row)
        prev_vis = vis
        tr.record_move(mv); W.record_move(mv.uci())
    return Path(path).name, out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dir'); ap.add_argument('--candidate', required=True)
    ap.add_argument('--mult', type=float, default=3.0); ap.add_argument('--mult-after', type=float, default=8.0)
    a = ap.parse_args()
    files = [str(f) for f in sorted(Path(a.dir).glob('*__*__*.json')) if a.candidate in f.name]
    with Pool(10) as pool:
        res = pool.map(run, [(f, a.candidate, a.mult, a.mult_after) for f in files])
    R = [dict(r, game=g) for g, rs in res for r in rs]
    json.dump(R, open(Path(a.dir) / f'check_weight_test_{a.mult:g}_{a.mult_after:g}.json', 'w'))
    T = [r for r in R if 'net1' in r]
    print(f'{len(R)} decisions; {len(T)} without a visible check but with some check board (only these can change)')
    H = [r for r in T if r['hidden_check']]
    N = [r for r in R if not r['hidden_check'] and not r['vis']]
    print(f"  really in a hidden check: {sum(r['hidden_check'] for r in R)} decisions, {len(H)} with check boards; "
          f"king-losing picks (net <= -10): unweighted {sum(r['net1'] <= -10 for r in H)}, weighted {sum(r['net2'] <= -10 for r in H)}; "
          f"changed {sum(r['changed'] for r in H)}")
    NT = [r for r in N if 'net1' in r]
    ch = [r for r in NT if r['changed']]
    print(f"  NOT in check: {len(N)} decisions; pick changed in {len(ch)} ({len(ch) / len(N):.1%} of all, {len(ch) / max(1, len(NT)):.1%} of those with check boards)")
    if ch:
        d = np.array([r['net2'] - r['net1'] for r in ch])
        print(f"    in changed ones: mean net change {d.mean():+.2f} pawns; worse by >= 2: {(d <= -2).sum()}, better by >= 2: {(d >= 2).sum()}; "
              f"avoidable-style losses (net <= -2): unweighted {sum(r['net1'] <= -2 for r in ch)}, weighted {sum(r['net2'] <= -2 for r in ch)}")


if __name__ == '__main__':
    main()
