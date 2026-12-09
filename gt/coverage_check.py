#!/usr/bin/env python3
"""How close are the boards a bot decides on to the real board?

Replays each finished game from the candidate's observations exactly as the lean bot
runs (tracker cap 100k / 1.5 s, relaxed tracker, belief weighter, make_roots with 512
draws) and at every own decision records:
  in_set     real board in the exact tracker's set (board placement only)
  in_roots   real board among the drawn boards (what the one-pass / shortlist uses)
  in_tree    real board among the 64 boards drawn by weight for the gtcfr tree
  chance     what uniform drawing from the set would give: min(1, draws / set size)
  miss_*     opponent pieces of the real board not on the same square (same type) in
             the CLOSEST drawn board (0 = exact), for the roots and the 64 tree boards
  wmiss      weight-averaged misplaced pieces over the roots (a typical board, not the best)

    .venv/bin/python gt/coverage_check.py reports/games6_gtcfr --candidate lean_q20_r512_g6_L2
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

CAND = None
PRIOR = 0.0


def opp_set(b, side):
    return {(s, p.piece_type) for s, p in b.piece_map().items() if p.color != side}


def run(path):
    import chess
    from referee import FowBoard
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import make_weighter
    from gt.relax_tracker import RelaxStream
    from gt.lean import make_roots, visible_check, diverse_subset
    g = json.loads(Path(path).read_text()); side = g['white_name'] == CAND
    key = 'white' if side else 'black'; fr = g['frames']
    tb = FowBoard(); boards = [tb.copy(stack=False)]
    for p in range(1, len(fr)):
        tb.push(chess.Move.from_uci(fr[p]['move'])); boards.append(tb.copy(stack=False))
    tr = CppTracker(side, cap=100_000, seed=0, time_budget=1.5); rt = RelaxStream(side)
    W = make_weighter(str(ROOT / 'belief/B_capmark_int8.onnx'), side); W.topk, W.topk_random = True, 128
    rows, prev = [], False
    for p in range(len(fr) - 1):
        obs = fr[p][key]; W.observe(obs)
        if PRIOR > 0:
            tr.set_prior(W.log_marginals(), 1.0 - PRIOR)
        tr.update(obs); rt.update(obs)
        if boards[p].turn != side:
            continue
        b = boards[p]; mv = chess.Move.from_uci(fr[p + 1]['move'])
        fen = b.board_fen(); truth = opp_set(b, side)
        in_set = any(w.board_fen() == fen for w in tr.worlds())
        rng = np.random.default_rng(p)
        roots, ws, info = make_roots(tr, W, rt, side, obs, 512, 0.5, 0.25, rng, check_mult=8.0 if prev else 3.0)
        w = np.asarray(ws, float); w /= w.sum()
        cnt = {}
        for i in rng.choice(len(roots), size=64, p=w):
            cnt[int(i)] = cnt.get(int(i), 0) + 1
        miss = np.array([len(truth - opp_set(r, side)) for r in roots])
        tree = sorted(cnt)
        div, _ = diverse_subset(roots, ws, side, 64)
        rows.append({'mv': p // 2 + 1, 'S': tr.size(), 'exact': bool(tr.exact), 'in_set': in_set,
                     'in_roots': bool((miss == 0).any() and any(r.board_fen() == fen for r in roots)),
                     'in_tree': any(roots[i].board_fen() == fen for i in tree),
                     'w_true': float(sum(wi for r, wi in zip(roots, w) if r.board_fen() == fen)),
                     'chance': min(1.0, 512 / max(1, tr.size())), 'n_roots': len(roots),
                     'miss_roots': int(miss.min()), 'miss_tree': int(min(miss[i] for i in tree)),
                     'miss_div': int(min(miss[i] for i in div)), 'in_div': any(roots[i].board_fen() == fen for i in div),
                     'wmiss': float(miss @ w), 'n_opp': len(truth), 'relaxed': info['relaxed']})
        prev = visible_check(obs, side)
        tr.record_move(mv); rt.record_move(mv); W.record_move(mv.uci())
    return Path(path).name, rows


def main():
    global CAND
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dir'); ap.add_argument('--candidate', required=True); ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--prior-cap', type=float, default=0.0, help='belief-guided tracker cap (as lean --prior-cap)')
    ap.add_argument('--out', default='coverage_check.json')
    global PRIOR
    args = ap.parse_args()
    CAND = args.candidate; PRIOR = args.prior_cap
    files = sorted(str(f) for f in Path(args.dir).glob('*__*__*.json') if CAND in f.name)
    with Pool(args.jobs) as pool:
        res = pool.map(run, files)
    out = Path(args.dir) / args.out
    json.dump(res, open(out, 'w'))
    R = [r for _, rs in res for r in rs]
    print(f'{len(res)} games, {len(R)} decisions')
    hdr = f"{'moves':>8} {'n':>4} {'set med':>8} {'in set':>7} {'in 512':>7} {'uniform':>8} {'in 64':>6} {'true wt':>8} " \
          f"{'closest<=1':>10} {'closest64<=1':>12} {'div64<=1':>9} {'div64 in':>8} {'typical miss':>12} {'opp pcs':>7}"
    print(hdr)
    for lo, hi in ((1, 10), (11, 20), (21, 30), (31, 40), (41, 60), (61, 999), (1, 999)):
        X = [r for r in R if lo <= r['mv'] <= hi]
        if not X:
            continue
        m = lambda k: np.mean([r[k] for r in X])          # noqa: E731
        lab = f'{lo}-{hi}' if hi < 999 else (f'{lo}+' if lo > 1 else 'all')
        print(f"{lab:>8} {len(X):4d} {np.median([r['S'] for r in X]):8.0f} {m('in_set'):7.0%} {m('in_roots'):7.0%} "
              f"{m('chance'):8.0%} {m('in_tree'):6.0%} {m('w_true'):8.3f} "
              f"{np.mean([r['miss_roots'] <= 1 for r in X]):10.0%} {np.mean([r['miss_tree'] <= 1 for r in X]):12.0%} "
              f"{np.mean([r['miss_div'] <= 1 for r in X]):9.0%} {m('in_div'):8.0%} "
              f"{m('wmiss'):12.2f} {m('n_opp'):7.1f}")


if __name__ == '__main__':
    main()
