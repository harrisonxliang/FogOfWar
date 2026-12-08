"""Invisible-threat exposure of chosen moves: v14 vs top teams (opponents rated 1400-1750).

Hypothesis (design layer 3): losses are preceded by moves that leave our pieces open
to threats the opponent can create INVISIBLY, and top teams' moves carry less of it.

Per decision of the measured team from move 11, on 50 of ITS possible boards (C++
tracker, belief-weighted draws mixed half-and-half with uniform draws from the full
consistent set):
  after the chosen move, for each opponent QUIET reply (non-capture): if we then
  passed, could the opponent win >= 2 pawns (or our king) with a capture whose first
  capturing piece stands on a square we would NOT see after that reply?
  exposure = share of boards where at least one such reply exists.
Only decisions where the chosen move does not already hang >= 2 pawns on the true
board are scored (so the threat is new). Outcome: true-board material change from
before the decision to 6 plies later (team's view) <= -2.

Pass criteria (stated before running): (1) top teams' mean exposure >= 30% lower
than v14's in moves 11-40; (2) exposure predicts the later loss, AUC >= 0.6, loss
rate rising across buckets; (3) within an exposure bucket v14's later-loss rate is
close to top teams'.

    .venv/bin/python -m value.threat_exposure --top-per-team 30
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
from value.gap_breakdown import material  # noqa: E402
from value.loss_anatomy import gain_for, best_capture, net_of  # noqa: E402

CAP = str(ROOT / 'belief/B_capmark_int8.onnx')
N_BOARDS = 50


def invisible_threat(board, mv, me):
    """True if, after our move `mv` on `board`, some opponent quiet reply creates a
    >= 2 pawn (or king) capture threat from a square we would not see."""
    from tracker.fastvision import board_vision
    x = board.copy(stack=False)
    x.turn = me
    if not x.is_pseudo_legal(mv):
        return None
    x.push(mv)                                   # opponent to move
    for r in list(x.pseudo_legal_moves):
        if x.piece_at(r.to_square) is not None or x.is_en_passant(r):
            continue                             # captures are the immediate exchange
        y = x.copy(stack=False)
        y.push(r)                                # our turn
        z = y.copy(stack=False)
        z.turn = not me                          # if we passed
        z.ep_square = None
        if gain_for(z, not me) < 2:
            continue
        c = best_capture(z, me)
        if c is None:
            continue
        if not (board_vision(y, me) >> c.from_square) & 1:
            return True
    return False


def game_job(args):
    path, team = args
    import chess
    from referee import FowBoard
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import make_weighter
    from bot.breadth import mixture_boards
    d = json.load(gzip.open(path))
    me = d['white'] == team
    key = 'white' if me else 'black'
    fr = d['frames']
    tr = CppTracker(me, cap=100_000, seed=0, time_budget=0.5)
    W = make_weighter(CAP, me)
    W.topk, W.topk_random = True, 128
    fb = FowBoard()
    boards_true = [fb.copy(stack=False)]
    for p in range(1, len(fr)):
        b = boards_true[-1].copy(stack=False)
        b.push(chess.Move.from_uci(fr[p]['move']))
        boards_true.append(b)
    rows = []
    for p in range(len(fr) - 1):
        obs = fr[p][key]
        tr.update(obs)
        W.observe(obs)
        if (p + 1) % 2 != (1 if me else 0):
            continue
        played = chess.Move.from_uci(fr[p + 1]['move'])
        mv_no = p // 2 + 1
        tb = boards_true[p]
        if mv_no >= 11 and p + 7 < len(boards_true):
            imm = net_of(tb, played, me)[0]
            if imm > -2:
                rng = np.random.default_rng(zlib.crc32(f"{d['id']}{p}t".encode()))
                allw = tr.worlds()
                worlds, lw = allw, None
                if len(allw) > 1:
                    worlds, lw, _ = W.score_worlds(allw, np.random.default_rng(zlib.crc32(f"{d['id']}{p}".encode())), max_scored=1536)
                boards = mixture_boards(worlds, lw, allw, N_BOARDS, 0.5, rng) if len(allw) > 1 else [allw[0]]
                hits = [invisible_threat(b, played, me) for b in boards]
                hits = [h for h in hits if h is not None]
                if hits:
                    later = material(boards_true[p + 7], me) - material(tb, me)
                    rows.append({'mv': mv_no, 'expo': float(np.mean(hits)), 'later': float(later),
                                 'true_threat': bool(invisible_threat(tb, played, me))})
        if p + 1 < len(fr):
            tr.record_move(played)
            W.record_move(fr[p + 1]['move'])
    return team, rows


def auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return float('nan')
    pos, neg = s[y], s[~y]
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main():
    from value.gap_breakdown import select_jobs
    ap = argparse.ArgumentParser()
    ap.add_argument('--top-per-team', type=int, default=30)
    ap.add_argument('--us-dir', default='/tmp/claude-1000/s/398233321973/scratchpad/v14')
    ap.add_argument('--jobs', type=int, default=14)
    ap.add_argument('--out', default=str(ROOT / 'data/threat_exposure.json'))
    args = ap.parse_args()
    top = set(next(iter(GROUPS.values())))
    jobs = [(f, t) for f, t, _ in select_jobs(args.top_per_team, 1400, 1750, args.us_dir) if t == US or t in top]
    with Pool(args.jobs) as pool:
        res = pool.map(game_job, jobs, chunksize=1)
    json.dump(res, open(args.out, 'w'))
    G = {'us (v14)': [r for t, rs in res if t == US for r in rs], 'top teams': [r for t, rs in res if t in top for r in rs]}
    print('(1) mean invisible-threat exposure of chosen moves (no immediate hang), by move number; n decisions')
    for g, R in G.items():
        cells = []
        for lo, hi in ((11, 20), (21, 30), (31, 40), (41, 999), (11, 40)):
            S = [r['expo'] for r in R if lo <= r['mv'] <= hi]
            cells.append(f'{np.mean(S):.3f} ({len(S)})' if S else '-')
        print(f'   {g:10s} 11-20 {cells[0]:>13s}  21-30 {cells[1]:>13s}  31-40 {cells[2]:>13s}  41+ {cells[3]:>13s}  | 11-40 {cells[4]}')
    a, b = np.mean([r['expo'] for r in G['top teams'] if 11 <= r['mv'] <= 40]), np.mean([r['expo'] for r in G['us (v14)'] if 11 <= r['mv'] <= 40])
    print(f'   top teams vs v14 (moves 11-40): {100 * (a / b - 1):+.0f}%   [criterion: <= -30%]')
    print('\n(2) later loss (material change over the next 6 plies <= -2) by exposure bucket; AUC of exposure')
    for g, R in list(G.items()) + [('both', G['us (v14)'] + G['top teams'])]:
        e = np.array([r['expo'] for r in R]); y = np.array([r['later'] <= -2 for r in R])
        cells = []
        for lo, hi in ((0, 1e-9), (1e-9, .2), (.2, .5), (.5, 1.01)):
            m = (e >= lo) & (e < hi)
            cells.append(f'{y[m].mean():5.1%} (n={m.sum()})' if m.any() else '-')
        print(f'   {g:10s} exposure 0: {cells[0]:>15s}  0-20%: {cells[1]:>15s}  20-50%: {cells[2]:>15s}  >=50%: {cells[3]:>15s}   AUC {auc(e, y):.3f}')
    print('\n   true-board check: share of chosen moves that really allowed an invisible threat: '
          + ', '.join(f"{g} {np.mean([r['true_threat'] for r in R]):.1%}" for g, R in G.items()))
    print('   later-loss rate overall: ' + ', '.join(f"{g} {np.mean([r['later'] <= -2 for r in R]):.1%}" for g, R in G.items()))


if __name__ == '__main__':
    main()
