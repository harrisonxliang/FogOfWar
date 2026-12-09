#!/usr/bin/env python3
"""Offline: one-pass lean bot vs decision-level deepening (lean.choose_staged), same boards.

Decisions: our move before each inescapable check in games1-3 (targets) + every
--every-th other decision (vs real bots only). Same tracker, belief, relaxed boards,
check weighting and root sample in both arms. Measured on the TRUE board:
  king       the move lets the opponent force our king's capture next turn
  avoidable  true-board net <= -2 pawns while some move has net > -2
  regret     win prob of the best move minus that of the chosen move, by a depth-5
             search of the true board (perfect-information view of decision quality)

    OMP_NUM_THREADS=1 .venv/bin/python gt/staged_test.py --stages 0:all:all,3:12:128,5:4:64
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

CAND = 'lean_q20_r512'


def run(args):
    path, stages_spec, every = args
    import chess
    from referee import FowBoard
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import make_weighter
    from gt.relax_tracker import RelaxStream
    from gt.lean import make_roots, choose_staged, parse_stages, visible_check, PRUNE
    from gt.quiet_check_check import king_hit, safe_moves, allows_inescapable
    from gt.rsearch import root_search, set_prune
    from gt.solver import wp, KING
    from value.loss_anatomy import net_of
    set_prune(**PRUNE)
    stages = parse_stages(stages_spec)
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
    for k, p in enumerate(own):
        pass
    for p in range(len(fr) - 1):
        obs = fr[p][key]; tr.update(obs); rt.update(obs); W.observe(obs)
        if boards[p].turn != side:
            continue
        b = boards[p]; mv = chess.Move.from_uci(fr[p + 1]['move'])
        mult = 8.0 if prev_vis else 3.0
        if p == target or (p // 2) % every == 0:
            legal = [m if isinstance(m, chess.Move) else chess.Move.from_uci(str(m)) for m in tr.legal_moves()]
            roots, ws, _ = make_roots(tr, W, rt, side, obs, 256, 0.5, 0.25, np.random.default_rng(7 + p), check_mult=mult)
            m1, t1, _ = choose_staged(roots, ws, side, legal, 0.2, set(), stages[:1], np.random.default_rng(99 + p))
            t0 = time.monotonic()
            m2, _, info = choose_staged(roots, ws, side, legal, 0.2, set(), stages, np.random.default_rng(99 + p))
            secs = time.monotonic() - t0
            tl = [m for m in legal if b.is_pseudo_legal(m)]
            v, _, _, _ = root_search(b, not side, tl, 5)
            tv = {m.uci(): (0.0 if x >= KING else 1.0 if x <= -KING else float(wp(-x))) for m, x in zip(tl, v)}
            nets = {m.uci(): net_of(b, m, side)[0] for m in tl}
            best_net, best_v = max(nets.values()), max(tv.values())
            row = {'game': Path(path).name, 'mv': p // 2 + 1, 'target': p == target, 'changed': m1 != m2, 'secs': secs}
            for arm, m in (('one', m1), ('staged', m2)):
                u = m.uci()
                row[arm] = {'king': allows_inescapable(b, m, side), 'avoidable': nets.get(u, -15) <= -2 < best_net,
                            'regret': best_v - tv.get(u, 0.0), 'net': nets.get(u, -15)}
            out.append(row)
        prev_vis = visible_check(obs, side)
        tr.record_move(mv); rt.record_move(mv); W.record_move(mv.uci())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stages', default='0:all:all,3:12:128,5:4:64'); ap.add_argument('--every', type=int, default=6)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    files = [str(f) for d in ('games1', 'games2', 'games3') for f in sorted((ROOT / 'reports' / d).glob('*__*__*.json'))
             if CAND in f.name and 'random' not in f.name and 'baseline' not in f.name]
    with Pool(12) as pool:
        R = [r for rs in pool.map(run, [(f, a.stages, a.every) for f in files]) for r in rs]
    json.dump(R, open(ROOT / f'reports/search_tune/staged_test{"_" + a.tag if a.tag else ""}.json', 'w'))
    for lab, S in (('targets (before an inescapable check)', [r for r in R if r['target']]),
                   ('ordinary decisions', [r for r in R if not r['target']])):
        print(f'{lab}: {len(S)}; pick changed {np.mean([r["changed"] for r in S]):.1%}')
        for arm in ('one', 'staged'):
            print(f"   {arm:7s} allows forced king loss {sum(r[arm]['king'] for r in S):4d}   avoidable material loss "
                  f"{sum(r[arm]['avoidable'] for r in S):4d}   mean true-board regret {np.mean([r[arm]['regret'] for r in S]):.4f}"
                  f"   regret > 0.1: {np.mean([r[arm]['regret'] > 0.1 for r in S]):.1%}")
    s = np.array([r['secs'] for r in R])
    print(f'staged seconds per decision: median {np.median(s):.1f}, p95 {np.percentile(s, 95):.1f}')


if __name__ == '__main__':
    main()
