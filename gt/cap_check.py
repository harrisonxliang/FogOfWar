#!/usr/bin/env python3
"""Does the belief-guided tracker cap keep the real board in the set?

Replays each game from the candidate's observations with the tracker exactly as the
lean bot runs it (cap 100k, 1.5 s expansion budget, belief weighter observing first),
once per cap rule, and records at every own decision whether the real board is in the set:
  uniform   random subset at the cap (old rule)
  prior75   top 75% of the cap by belief score + 25% uniform of the rest
Prediction (stated before running): real board in the set at moves 11-30 rises from
40-56% (uniform) to 70-85% (prior75); kill if it rises by < 5 points.

    .venv/bin/python gt/cap_check.py reports/games6_gtcfr --candidate lean_q20_r512_g6_L2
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

RULES = {'uniform': 0.0, 'prior75': 0.75}
CAND = None


def run(args):
    path, rule = args
    import chess
    from referee import FowBoard
    from tracker.cpp_tracker import CppTracker, fields_from_board
    from bot.beliefs import make_weighter
    g = json.loads(Path(path).read_text()); side = g['white_name'] == CAND
    key = 'white' if side else 'black'; fr = g['frames']
    tr = CppTracker(side, cap=100_000, seed=0, time_budget=1.5)
    W = make_weighter(str(ROOT / 'belief/B_capmark_int8.onnx'), side)
    keep = RULES[rule]
    tb = FowBoard(); rows = []
    for p in range(len(fr) - 1):
        if p > 0:
            tb.push(chess.Move.from_uci(fr[p]['move']))
        obs = fr[p][key]
        W.observe(obs)
        if keep > 0:
            tr.set_prior(W.log_marginals(), 1.0 - keep)
        tr.update(obs)
        if tb.turn != side:
            continue
        F = tr.dump_fields()
        t = np.array(list(fields_from_board(tb)), dtype=np.uint64)
        rows.append({'mv': p // 2 + 1, 'n': tr.size(), 'in_set': bool(np.all(F[:, :8] == t[None, :8], axis=1).any()),
                     'capped': int(tr.stats['capped']), 'truncated': int(tr.stats['truncated'])})
        mv = fr[p + 1]['move']
        tr.record_move(chess.Move.from_uci(mv)); W.record_move(mv)
    return Path(path).name, rule, rows


def main():
    global CAND
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dirs', nargs='+'); ap.add_argument('--candidate', required=True)
    ap.add_argument('--jobs', type=int, default=6)
    args = ap.parse_args()
    CAND = args.candidate
    files = sorted(str(f) for d in args.dirs for f in Path(d).glob('*__*__*.json') if CAND in f.name)
    with Pool(args.jobs) as pool:
        res = pool.map(run, [(f, r) for f in files for r in RULES])
    json.dump(res, open(Path(args.dirs[0]) / 'cap_check.json', 'w'))
    by = {r: [row for _, rr, rows in res if rr == r for row in rows] for r in RULES}
    print(f'{len(files)} games; decisions per rule: {len(by["uniform"])}')
    print(f"{'moves':>8} " + ' '.join(f'{r:>9}' for r in RULES) + '   (real board in the tracker set)')
    for lo, hi in ((1, 10), (11, 20), (21, 30), (31, 40), (41, 60), (61, 999), (11, 30), (1, 999)):
        cells = []
        for r in RULES:
            X = [x['in_set'] for x in by[r] if lo <= x['mv'] <= hi]
            cells.append(f'{np.mean(X):9.0%}' if X else f'{"-":>9}')
        lab = f'{lo}-{hi}' if hi < 999 else (f'{lo}+' if lo > 1 else 'all')
        print(f'{lab:>8} ' + ' '.join(cells))
    lost = {r: sum(any(not x['in_set'] for x in rows) for _, rr, rows in res if rr == r) for r in RULES}
    print('games where the real board was ever lost: ' + ', '.join(f'{r} {lost[r]}/{len(files)}' for r in RULES))
    # paired difference per decision (same game, same move)
    pu = {(n, x['mv']): x['in_set'] for n, rr, rows in res if rr == 'uniform' for x in rows}
    pp = {(n, x['mv']): x['in_set'] for n, rr, rows in res if rr == 'prior75' for x in rows}
    keys = [k for k in pu if k in pp and 11 <= k[1] <= 30]
    d = np.array([pp[k] - pu[k] for k in keys], float)
    rng = np.random.default_rng(0)
    games = sorted({k[0] for k in keys})
    boot = []
    for _ in range(2000):                               # resample games (decisions within a game are correlated)
        gs = rng.choice(games, len(games))
        boot.append(np.mean([pp[k] - pu[k] for g_ in gs for k in keys if k[0] == g_]))
    print(f'moves 11-30, prior75 - uniform: {d.mean():+.1%}  95% CI (games resampled) [{np.percentile(boot, 2.5):+.1%}, {np.percentile(boot, 97.5):+.1%}]')


if __name__ == '__main__':
    main()
