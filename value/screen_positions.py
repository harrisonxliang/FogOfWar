"""Is the ~5% avoidable-loss floor a property of v14's POSITIONS or of decision rules?

Apply one fixed rule (the stage 1 2-ply screen: our move, then the opponent's best
capture sequence, scored in win probability on 64 of the mover's possible boards,
half belief-weighted, half uniform) to every decision from move 11 in opponent-
matched games (opponents rated 1400-1750), for v14 and for the top teams, each from
its OWN observations. On the true board, for every legal move: net = material
captured - opponent's best capture gain (C++ FoW quiescence).

Reported per group: the team's own avoidable-loss rate (its move nets <= -2 while
some legal move nets > -2), the screen's avoidable-loss rate in the same positions,
the share of legal moves that lose >= 2 ("tension"), and the share of decisions
with a trap present (some move loses >= 2 and some does not).

PREDICTION (before running): the screen's avoidable rate is ~2-3% in top teams'
positions vs ~5% in v14's. If so, the floor is about positions. If the screen makes
~5% in both, top teams decide better from equivalent information.

    .venv/bin/python -m value.screen_positions --top-per-team 30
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
N_ROOTS = 64


def game_job(args):
    path, team = args
    import chess
    from referee import FowBoard
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import make_weighter
    from bot.breadth import mixture_boards
    from gt.solver import screen
    d = json.load(gzip.open(path))
    me = d['white'] == team
    key = 'white' if me else 'black'
    fr = d['frames']
    tr = CppTracker(me, cap=100_000, seed=0, time_budget=0.5)
    W = make_weighter(CAP, me)
    W.topk, W.topk_random = True, 128
    tb = FowBoard()
    rows = []
    for p in range(len(fr) - 1):
        if p > 0:
            tb.push(chess.Move.from_uci(fr[p]['move']))
        obs = fr[p][key]
        tr.update(obs)
        W.observe(obs)
        if (p + 1) % 2 != (1 if me else 0):
            continue
        played = chess.Move.from_uci(fr[p + 1]['move'])
        mv_no = p // 2 + 1
        if mv_no >= 11:
            legal = list(tb.pseudo_legal_moves)
            nets = {m: net_of(tb, m, me)[0] for m in legal}
            if played in nets and len(legal) > 1:
                seed = zlib.crc32(f"{d['id']}{p}".encode())
                allw = tr.worlds()
                worlds, lw = allw, None
                if len(allw) > 1:
                    worlds, lw, _ = W.score_worlds(allw, np.random.default_rng(seed), max_scored=1536)
                draws = mixture_boards(worlds, lw, allw, N_ROOTS, 0.5, np.random.default_rng(seed + 1)) if len(allw) > 1 else [allw[0]]
                cnt = {}
                for b in draws:
                    cnt.setdefault(b.board_fen(), [b, 0])[1] += 1
                roots, ws = [], []
                for b, c in cnt.values():
                    x = FowBoard(b.fen()); x.turn = me
                    roots.append(x); ws.append(c)
                sc = screen(roots, ws, me, legal)
                pick = max(legal, key=lambda m: sc[m])
                best = max(nets.values())
                rows.append({'mv': mv_no, 'S': tr.size(), 'n_legal': len(legal),
                             'tension': float(np.mean([v <= -2 for v in nets.values()])),
                             'trap': bool(best > -2 and min(nets.values()) <= -2),
                             'own_avoid': bool(nets[played] <= -2 and best > -2),
                             'screen_avoid': bool(nets[pick] <= -2 and best > -2)})
        tr.record_move(played)
        W.record_move(fr[p + 1]['move'])
    return team, rows


def main():
    from value.gap_breakdown import select_jobs
    ap = argparse.ArgumentParser()
    ap.add_argument('--top-per-team', type=int, default=30)
    ap.add_argument('--us-dir', default='/tmp/claude-1000/s/398233321973/scratchpad/v14')
    ap.add_argument('--jobs', type=int, default=14)
    ap.add_argument('--out', default=str(ROOT / 'data/screen_positions.json'))
    args = ap.parse_args()
    top = set(next(iter(GROUPS.values())))
    jobs = [(f, t) for f, t, _ in select_jobs(args.top_per_team, 1400, 1750, args.us_dir) if t == US or t in top]
    with Pool(args.jobs) as pool:
        res = pool.map(game_job, jobs, chunksize=1)
    json.dump(res, open(args.out, 'w'))
    G = {'us (v14)': [r for t, rs in res if t == US for r in rs], 'top teams': [r for t, rs in res if t in top for r in rs]}
    rng = np.random.default_rng(0)

    def ci(x):
        x = np.asarray(x, float)
        b = x[rng.integers(0, len(x), (4000, len(x)))].mean(1)
        return f'{x.mean():5.1%} [{np.percentile(b, 2.5):.1%}, {np.percentile(b, 97.5):.1%}]'

    for lo, hi, lab in ((11, 999, 'moves 11+'), (11, 20, 'moves 11-20'), (21, 40, 'moves 21-40'), (41, 999, 'moves 41+')):
        print(f'\n{lab}')
        print(f"   {'group':10s} {'n':>5s}  {'own avoidable':>22s}  {'SCREEN avoidable':>22s}  {'trap present':>12s}  {'tension':>8s}  {'screen | trap':>14s}  {'states':>7s}")
        for g, Rr in G.items():
            R_ = [r for r in Rr if lo <= r['mv'] <= hi]
            if not R_:
                continue
            tr_ = [r for r in R_ if r['trap']]
            print(f"   {g:10s} {len(R_):5d}  {ci([r['own_avoid'] for r in R_]):>22s}  {ci([r['screen_avoid'] for r in R_]):>22s}  "
                  f"{np.mean([r['trap'] for r in R_]):12.1%}  {np.mean([r['tension'] for r in R_]):8.1%}  "
                  f"{np.mean([r['screen_avoid'] for r in tr_]) if tr_ else float('nan'):14.1%}  {np.median([r['S'] for r in R_]):7.0f}")


if __name__ == '__main__':
    main()
