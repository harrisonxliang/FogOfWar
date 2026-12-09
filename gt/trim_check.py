#!/usr/bin/env python3
"""How likely is the real board to be thrown away when the tracker trims its set to the cap?

Replays each game from the candidate's observations with an (almost) uncapped exact
tracker (cap 3M, 20 s expansion budget), so at every own decision we have the FULL set of
possible boards. Where that set exceeds 100k (where the real tracker trims) and holds the
real board, the real board is ranked by the belief model's score (the weighter's
log-probability from per-square marginals of the current view), and its chance of
surviving ONE trim to 100k is computed under three rules:
  uniform     random 100k (the tracker today):           100k / n
  top+random  top 75k by score + 25k uniform of the rest: 1 if rank < 75k else 25k / (n - 75k)
  top         top 100k by score:                          1 if rank < 100k else 0
Per decision also: n, the real board's rank and percentile. Decisions where even the
uncapped replay was truncated by the time budget are flagged (the full set unknown).

    .venv/bin/python gt/trim_check.py reports/games6_gtcfr --candidate lean_q20_r512_g6_L2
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

CAP, TOP = 100_000, 75_000
CAND = None


def run(path):
    import chess
    from referee import FowBoard
    from tracker.cpp_tracker import CppTracker, fields_from_board
    from bot.beliefs import make_weighter
    g = json.loads(Path(path).read_text()); side = g['white_name'] == CAND
    key = 'white' if side else 'black'; fr = g['frames']
    tr = CppTracker(side, cap=3_000_000, seed=0, time_budget=20.0)
    W = make_weighter(str(ROOT / 'belief/B_capmark_int8.onnx'), side)
    tb = FowBoard(); rows = []
    for p in range(len(fr) - 1):
        if p > 0:
            tb.push(chess.Move.from_uci(fr[p]['move']))
        obs = fr[p][key]; W.observe(obs); tr.update(obs)
        if tb.turn == side:
            n = tr.size()
            row = {'mv': p // 2 + 1, 'n': n, 'truncated': bool(tr.stats['truncated'] or tr.stats['capped']
                                                               or tr.stats['rebuilt'] or tr.stats['fallback'])}
            if n > CAP and not row['truncated']:
                F = tr.dump_fields()
                t = np.array(list(fields_from_board(tb)), dtype=np.uint64)
                same = np.all(F[:, :8] == t[None, :8], axis=1)
                if same.any():
                    sc = W.score_fields(F)
                    ts = sc[np.flatnonzero(same)[0]]
                    rank = float((sc > ts).sum() + 0.5 * ((sc == ts).sum() - 1))
                    row.update(in_set=True, rank=rank, pct=rank / n,
                               uniform=CAP / n, toprand=1.0 if rank < TOP else (CAP - TOP) / (n - TOP),
                               top=1.0 if rank < CAP else 0.0)
                else:
                    row['in_set'] = False
            rows.append(row)
            tr.record_move(chess.Move.from_uci(fr[p + 1]['move']))
            W.record_move(fr[p + 1]['move'])
        if row_stop(rows):
            break
    return Path(path).name, rows


def row_stop(rows):
    """Stop a game once the uncapped replay itself is truncated (nothing more to learn)."""
    return bool(rows) and rows[-1].get('truncated', False)


def main():
    global CAND
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dirs', nargs='+'); ap.add_argument('--candidate', required=True)
    ap.add_argument('--jobs', type=int, default=4)
    args = ap.parse_args()
    CAND = args.candidate
    files = sorted(str(f) for d in args.dirs for f in Path(d).glob('*__*__*.json') if CAND in f.name)
    with Pool(args.jobs) as pool:
        res = pool.map(run, files)
    json.dump(res, open(Path(args.dirs[0]) / 'trim_check.json', 'w'))
    R = [r for _, rs in res for r in rs]
    big = [r for r in R if r.get('in_set')]
    print(f"{len(res)} games, {len(R)} decisions replayed uncapped; set > 100k at {sum(r['n'] > CAP for r in R)}; "
          f"usable (full set known, real board in it) {len(big)}; replay truncated at {sum(r['truncated'] for r in R)}")
    if not big:
        return
    pct = np.array([r['pct'] for r in big]); n = np.array([r['n'] for r in big])
    print(f"  set size where trimming: median {np.median(n):,.0f}, quartiles {np.percentile(n, 25):,.0f} - {np.percentile(n, 75):,.0f}, max {n.max():,}")
    print(f"  real board's percentile by belief score (0 = top): median {np.median(pct):.3f}; "
          f"top 10% {np.mean(pct < .1):.0%}, top half {np.mean(pct < .5):.0%}, bottom 10% {np.mean(pct > .9):.0%}")
    for k in ('uniform', 'toprand', 'top'):
        v = np.array([r[k] for r in big])
        print(f"  survive one trim to 100k, {k:8s}: mean {v.mean():.1%}  (median {np.median(v):.1%}; lost for sure in {np.mean(v == 0):.0%})")
    for lo, hi in ((1e5, 3e5), (3e5, 1e6), (1e6, 1e9)):
        X = [r for r in big if lo < r['n'] <= hi]
        if X:
            print(f"    n in ({lo:,.0f}, {hi:,.0f}]: {len(X):3d} decisions; uniform {np.mean([r['uniform'] for r in X]):.1%}, "
                  f"top+random {np.mean([r['toprand'] for r in X]):.1%}, top {np.mean([r['top'] for r in X]):.1%}")


if __name__ == '__main__':
    main()
