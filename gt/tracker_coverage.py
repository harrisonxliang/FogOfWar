#!/usr/bin/env python3
"""How often is the true board missing from the tracker's set of possible boards?

Replays each game from one side's observations with the tracker as the bots run it
(cap 100k, 1.5 s expansion budget) and records, at every own decision, whether the
true board is in the set, the set size and whether it was ever capped/truncated.

    .venv/bin/python gt/tracker_coverage.py --games reports/games1 --side-name lean_q20_r512
    .venv/bin/python gt/tracker_coverage.py --arena <dir of v14 .json.gz> --side-name "baby there's no plane"
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402


def run(args):
    path, name, arena = args
    import chess
    from referee import FowBoard
    from tracker.cpp_tracker import CppTracker
    g = json.load(gzip.open(path)) if arena else json.loads(Path(path).read_text())
    side = (g['white'] == name) if arena else (g['white_name'] == name)
    key = 'white' if side else 'black'
    fr = g['frames']
    tr = CppTracker(side, cap=100_000, seed=0, time_budget=1.5)
    tb = FowBoard(); rows = []
    for p in range(len(fr) - 1):
        if p > 0:
            tb.push(chess.Move.from_uci(fr[p]['move']))
        tr.update(fr[p][key])
        if tb.turn != side:
            continue
        fen = tb.board_fen()
        rows.append({'mv': p // 2 + 1, 'in': any(w.board_fen() == fen for w in tr.worlds()), 'S': tr.size(),
                     'inexact': not tr.exact})
        tr.record_move(chess.Move.from_uci(fr[p + 1]['move']))
    return Path(path).name, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--games'); ap.add_argument('--arena'); ap.add_argument('--side-name', required=True)
    ap.add_argument('--out')
    args = ap.parse_args()
    if args.games:
        files, arena = sorted(str(f) for f in Path(args.games).glob('*__*__*.json')), False
        files = [f for f in files if args.side_name in Path(f).name]
    else:
        files, arena = sorted(str(f) for f in Path(args.arena).glob('*.json.gz')), True
    with Pool(14) as pool:
        res = pool.map(run, [(f, args.side_name, arena) for f in files])
    if args.out:
        json.dump(res, open(args.out, 'w'))
    rows = [r for _, rs in res for r in rs]
    games_lost = sum(any(not r['in'] for r in rs) for _, rs in res)
    print(f'{len(res)} games, {len(rows)} decisions; true board missing in {np.mean([not r["in"] for r in rows]):.1%} of decisions; '
          f'lost at some point in {games_lost}/{len(res)} games')
    for lo, hi in ((1, 10), (11, 20), (21, 30), (31, 40), (41, 60), (61, 999)):
        R = [r for r in rows if lo <= r['mv'] <= hi]
        if R:
            print(f'   moves {lo:2d}-{hi if hi < 999 else "":3}  missing {np.mean([not r["in"] for r in R]):6.1%}   median set {np.median([r["S"] for r in R]):8.0f}'
                  f'   set capped/truncated so far {np.mean([r["inexact"] for r in R]):6.1%}   n={len(R)}')


if __name__ == '__main__':
    main()
