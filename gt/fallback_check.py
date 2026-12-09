#!/usr/bin/env python3
"""Decisions where the exact tracker's board contradicts the observation (after a failed
rebuild it falls back to a guessed board): how often, and does deciding on relaxed-tracker
boards instead change the outcome? Same position, same seed; old = tracker board only.

    .venv/bin/python gt/fallback_check.py reports/games1 reports/games2 --candidate lean_q20_r512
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
    path, cand = args
    import chess
    from referee import FowBoard
    from tracker.cpp_tracker import CppTracker
    from gt.relax_tracker import RelaxStream
    from gt.lean import make_roots, choose
    from value.loss_anatomy import net_of
    g = json.loads(Path(path).read_text())
    side = g['white_name'] == cand; key = 'white' if side else 'black'; fr = g['frames']
    tr = CppTracker(side, cap=100_000, seed=0, time_budget=1.5); rt = RelaxStream(side); tb = FowBoard(); out = []
    lost = (g['result'] == '0-1') == side and g['result'] != '1/2-1/2'
    for p in range(len(fr) - 1):
        if p > 0:
            tb.push(chess.Move.from_uci(fr[p]['move']))
        obs = fr[p][key]; tr.update(obs); rt.update(obs)
        if tb.turn != side:
            continue
        mv = chess.Move.from_uci(fr[p + 1]['move'])
        legal = [m if isinstance(m, chess.Move) else chess.Move.from_uci(str(m)) for m in tr.legal_moves()]
        r1, w1, i1 = make_roots(tr, None, None, side, obs, 256, 0.5, 0.0, np.random.default_rng(p))
        if i1['junk']:
            r2, w2, i2 = make_roots(tr, None, rt, side, obs, 256, 0.5, 0.25, np.random.default_rng(p))
            m1, _ = choose(r1, w1, side, legal, 0.2, set()); m2, _ = choose(r2, w2, side, legal, 0.2, set())
            out.append({'game': Path(path).name, 'mv': p // 2 + 1, 'lost_game': lost, 'relaxed': i2['relaxed'],
                        'net_old': net_of(tb, m1, side)[0], 'net_new': net_of(tb, m2, side)[0],
                        'net_played': net_of(tb, mv, side)[0], 'best': max(net_of(tb, m, side)[0] for m in legal)})
        tr.record_move(mv); rt.record_move(mv)
    return Path(path).name, sum(1 for p in range(len(fr) - 1) if (p % 2 == 0) == side), out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dirs', nargs='+'); ap.add_argument('--candidate', required=True)
    a = ap.parse_args()
    files = [str(f) for d in a.dirs for f in sorted(Path(d).glob('*__*__*.json')) if a.candidate in f.name]
    with Pool(14) as pool:
        res = pool.map(run, [(f, a.candidate) for f in files])
    R = [r for _, _, rs in res for r in rs]
    n_dec = sum(n for _, n, _ in res)
    games = sorted({r['game'] for r in R})
    print(f'{len(files)} games, {n_dec} decisions; tracker board contradicts the observation in {len(R)} decisions ({len(R) / n_dec:.1%}), in {len(games)} games')
    print(f"  of those games lost: {sum(1 for gm in games if any(r['lost_game'] for r in R if r['game'] == gm))}")
    print(f"  relaxed sampler produced boards in {sum(r['relaxed'] > 0 for r in R)} of {len(R)} (mean {np.mean([r['relaxed'] for r in R]):.0f})")
    for k in ('net_old', 'net_new', 'net_played'):
        v = np.array([r[k] for r in R])
        print(f'  {k:10s}: king-losing picks (net <= -10) {int((v <= -10).sum()):3d}   avoidable losses (net <= -2 while best > -2) '
              f"{sum(1 for r in R if r[k] <= -2 < r['best']):3d}   mean net {v.mean():+.2f}")
    json.dump(R, open(ROOT / 'reports/games2/fallback_check.json', 'w'))


if __name__ == '__main__':
    main()
