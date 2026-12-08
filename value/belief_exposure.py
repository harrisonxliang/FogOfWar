"""Does our belief model know which risks are real? Equal-weight vs belief-weighted exposure.

Same decisions as value/exposure_check.py (from move 11, opponents rated 1400-1750).
For the chosen move: exposure = share of boards where it loses >= 2 pawns net
(C++ FoW quiescence), over 100 boards drawn (a) uniformly from the tracker's
consistent set, (b) by the capmark belief model's weights (as v14 samples).
(b) is computed when (a) >= 2%. Compared against what happened on the true board.

    .venv/bin/python -m value.belief_exposure --top-per-team 30
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from value.diag_teams import GROUPS, US  # noqa: E402
from value.loss_anatomy import net_of  # noqa: E402

CAP = str(ROOT / 'belief/B_capmark_int8.onnx')


def exposure(boards, move, me):
    hits = n = 0
    for b in boards:
        w = b.copy(stack=False)
        w.turn = me
        if move in set(w.pseudo_legal_moves):
            n += 1
            hits += net_of(w, move, me)[0] <= -2
    return hits / n if n else None


def game_job(args):
    path, team = args
    import chess
    from referee import FowBoard
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import make_weighter
    d = json.load(gzip.open(path))
    me = d['white'] == team
    key = 'white' if me else 'black'
    fr = d['frames']
    tr = CppTracker(me, cap=100_000, seed=0, time_budget=0.5)
    W = make_weighter(CAP, me)
    W.topk, W.topk_random = True, 128
    fb = FowBoard()
    rows = []
    for p in range(len(fr) - 1):
        if p > 0:
            fb.push(chess.Move.from_uci(fr[p]['move']))
        obs = fr[p][key]
        tr.update(obs)
        W.observe(obs)
        if (p + 1) % 2 != (1 if me else 0):
            continue
        played = chess.Move.from_uci(fr[p + 1]['move'])
        if p // 2 + 1 >= 11:
            worlds = tr.worlds()
            rng = np.random.default_rng(zlib.crc32(f"{d['id']}{p}".encode()))
            uni = [worlds[int(i)] for i in rng.choice(len(worlds), min(100, len(worlds)), replace=False)]
            eu = exposure(uni, played, me)
            eb = None
            if eu is not None and eu >= 0.02:
                if len(worlds) > 1:
                    scored, lw, _ = W.score_worlds(worlds, rng, max_scored=1536)
                    w = np.exp(np.asarray(lw, float) - np.max(lw)) if lw is not None else np.ones(len(scored))
                    w /= w.sum()
                    eb = exposure([scored[int(i)] for i in rng.choice(len(scored), 100, p=w)], played, me)
                else:
                    eb = eu
            if eu is not None:
                rows.append({'eu': eu, 'eb': eb, 'lost': net_of(fb, played, me)[0] <= -2, 'S': len(worlds)})
        if p + 1 < len(fr):
            tr.record_move(played)
            W.record_move(fr[p + 1]['move'])
    return team, rows


def auc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return float('nan')
    pos, neg = score[y], score[~y]
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def main():
    from value.gap_breakdown import select_jobs
    ap = argparse.ArgumentParser()
    ap.add_argument('--top-per-team', type=int, default=30)
    ap.add_argument('--us-dir', default='/tmp/claude-1000/s/398233321973/scratchpad/v14')
    ap.add_argument('--jobs', type=int, default=14)
    ap.add_argument('--out', default=str(ROOT / 'data/belief_exposure.json'))
    args = ap.parse_args()
    top = set(next(iter(GROUPS.values())))
    jobs = [(f, t) for f, t, _ in select_jobs(args.top_per_team, 1400, 1750, args.us_dir) if t == US or t in top]
    with Pool(args.jobs) as pool:
        res = pool.map(game_job, jobs, chunksize=1)
    json.dump(res, open(args.out, 'w'))
    groups = {'us (v14)': [r for t, rs in res if t == US for r in rs],
              'top teams': [r for t, rs in res if t in top for r in rs]}
    print('A. risky moves by EQUAL-weight exposure (>= 10%): equal-weight vs belief-weighted prediction vs actual')
    for g, R in groups.items():
        S = [r for r in R if r['eu'] >= .1 and r['eb'] is not None]
        print(f"   {g:12s} n={len(S):4d}  equal-weight {np.mean([r['eu'] for r in S]):.0%}   belief-weighted {np.mean([r['eb'] for r in S]):.0%}"
              f"   actually lost {np.mean([r['lost'] for r in S]):.0%}")
    print('\nB. calibration by BELIEF-weighted exposure (moves with equal-weight exposure >= 2%): predicted -> actual (n)')
    for g, R in groups.items():
        S = [r for r in R if r['eb'] is not None]
        e = np.array([r['eb'] for r in S]); a = np.array([r['lost'] for r in S])
        cells = []
        for lo, hi in ((0, .02), (.02, .1), (.1, .3), (.3, .5), (.5, 1.01)):
            m = (e >= lo) & (e < hi)
            cells.append(f'[{lo:.0%},{hi:.0%}): {e[m].mean() if m.any() else 0:.0%} -> {a[m].mean() if m.any() else 0:.0%} ({m.sum()})')
        print(f'   {g:12s} ' + '  '.join(cells))
    print('\nC. which predicts the actual loss better? AUC among moves with equal-weight exposure >= 2%')
    for g, R in list(groups.items()) + [('both', groups['us (v14)'] + groups['top teams'])]:
        S = [r for r in R if r['eb'] is not None]
        y = [r['lost'] for r in S]
        print(f"   {g:12s} n={len(S):4d}  equal-weight {auc([r['eu'] for r in S], y):.3f}   belief-weighted {auc([r['eb'] for r in S], y):.3f}")
    print('\nD. risky moves that belief weights call SAFE (belief < 10% while equal-weight >= 10%)')
    for g, R in groups.items():
        S = [r for r in R if r['eu'] >= .1 and r['eb'] is not None]
        safe = [r for r in S if r['eb'] < .1]; risky = [r for r in S if r['eb'] >= .1]
        print(f"   {g:12s} share of its risky moves the belief model calls safe: {len(safe) / max(1, len(S)):.0%};  "
              f"actually lost: belief-safe {np.mean([r['lost'] for r in safe]) if safe else float('nan'):.0%} (n={len(safe)}), "
              f"belief-risky {np.mean([r['lost'] for r in risky]) if risky else float('nan'):.0%} (n={len(risky)})")


if __name__ == '__main__':
    main()
