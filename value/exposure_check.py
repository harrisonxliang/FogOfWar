"""Risk appetite: how exposed are the moves each team chooses, across its possible boards?

For every decision of the measured team (opponents rated 1400-1750), up to 100 boards
sampled uniformly from the C++ tracker's consistent set (the mover's own information):
  exposure(m)  share of boards where move m loses >= 2 pawns net
               (captured - opponent's best capture gain, C++ FoW quiescence)
  ev(m)        mean net over those boards (pawns)
Reports, per team group and phase: the chosen move's exposure distribution, how often a
risky move (exposure >= 10%) was chosen while a safe one (< 2%) existed, whether the
risk bought expected material (ev chosen vs best safe move), and how often the risk
actually came true on the true board.

    .venv/bin/python -m value.exposure_check --top-per-team 30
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

PH = (('11-20', 11, 20), ('21-30', 21, 30), ('31-40', 31, 40), ('41+', 41, 999))


def game_job(args):
    path, team = args
    import chess
    from referee import FowBoard, fow_moves
    from tracker.cpp_tracker import CppTracker
    d = json.load(gzip.open(path))
    me = d['white'] == team
    key = 'white' if me else 'black'
    fr = d['frames']
    tr = CppTracker(me, cap=100_000, seed=0, time_budget=0.5)
    fb = FowBoard()
    rows = []
    for p in range(len(fr) - 1):
        if p > 0:
            fb.push(chess.Move.from_uci(fr[p]['move']))
        tr.update(fr[p][key])
        if (p + 1) % 2 != (1 if me else 0):
            continue
        played = chess.Move.from_uci(fr[p + 1]['move'])
        mv_no = p // 2 + 1
        if mv_no >= 11:
            legal = list(fow_moves(fb))
            worlds = tr.worlds()
            rng = np.random.default_rng(zlib.crc32(f"{d['id']}{p}".encode()))
            idx = rng.choice(len(worlds), min(100, len(worlds)), replace=False)
            loss = np.zeros(len(legal)); tot = np.zeros(len(legal)); cnt = np.zeros(len(legal))
            for i in idx:
                w = worlds[int(i)].copy(stack=False)
                w.turn = me
                pl = set(w.pseudo_legal_moves)
                for j, m in enumerate(legal):
                    if m in pl:
                        n = net_of(w, m, me)[0]
                        loss[j] += n <= -2; tot[j] += n; cnt[j] += 1
            ok = cnt > 0
            if played in legal and ok.any():
                j = legal.index(played)
                expo = np.where(ok, loss / np.maximum(cnt, 1), np.nan)
                ev = np.where(ok, tot / np.maximum(cnt, 1), np.nan)
                safe = ok & (expo < 0.02)
                v = fb.piece_at(played.to_square)
                rows.append({'mv': mv_no, 'expo': float(expo[j]) if ok[j] else None, 'ev': float(ev[j]) if ok[j] else None,
                             'min_expo': float(np.nanmin(expo)), 'safe_exists': bool(safe.any()),
                             'best_safe_ev': float(np.nanmax(np.where(safe, ev, np.nan))) if safe.any() else None,
                             'true_net': net_of(fb, played, me)[0],
                             'capture': v is not None and v.color != me})
        if p + 1 < len(fr):
            tr.record_move(played)
    return team, rows


def main():
    from value.gap_breakdown import select_jobs
    ap = argparse.ArgumentParser()
    ap.add_argument('--top-per-team', type=int, default=30)
    ap.add_argument('--us-dir', default='/tmp/claude-1000/s/398233321973/scratchpad/v14')
    ap.add_argument('--jobs', type=int, default=14)
    ap.add_argument('--out', default=str(ROOT / 'data/exposure_check.json'))
    args = ap.parse_args()
    top = set(next(iter(GROUPS.values())))
    jobs = [(f, t) for f, t, _ in select_jobs(args.top_per_team, 1400, 1750, args.us_dir) if t == US or t in top]
    with Pool(args.jobs) as pool:
        res = pool.map(game_job, jobs, chunksize=1)
    json.dump(res, open(args.out, 'w'))
    groups = {'us (v14)': [r for t, rs in res if t == US for r in rs if r['expo'] is not None],
              'top teams': [r for t, rs in res if t in top for r in rs if r['expo'] is not None]}
    print('A. exposure of the CHOSEN move (share of possible boards where it loses >= 2), all moves from move 11')
    print(f"   {'':12s} {'n':>6s} {'0%':>7s} {'0-10%':>7s} {'10-30%':>7s} {'30-50%':>7s} {'>=50%':>7s}   mean")
    for g, R in groups.items():
        e = np.array([r['expo'] for r in R])
        b = [np.mean(e == 0), np.mean((e > 0) & (e < .1)), np.mean((e >= .1) & (e < .3)), np.mean((e >= .3) & (e < .5)), np.mean(e >= .5)]
        print(f'   {g:12s} {len(e):6d} ' + ' '.join(f'{x:7.1%}' for x in b) + f'   {e.mean():.3f}')
    print('\nB. chose a risky move (exposure >= 10%) while a safe move (< 2%) existed, % of decisions, by move number')
    print(f"   {'':12s}" + ''.join(f'{lab:>9s}' for lab, _, _ in PH) + '      all')
    for g, R in groups.items():
        cells = []
        for lab, lo, hi in PH + (('all', 11, 999),):
            S = [r for r in R if lo <= r['mv'] <= hi]
            cells.append(f"{np.mean([r['expo'] >= .1 and r['safe_exists'] for r in S]):9.1%}")
        print(f'   {g:12s}' + ''.join(cells))
    print('\nC. those unforced risky moves: what did the risk buy, and how often did it come true?')
    for g, R in groups.items():
        S = [r for r in R if r['expo'] >= .1 and r['safe_exists']]
        d = np.array([r['ev'] - r['best_safe_ev'] for r in S])
        print(f"   {g:12s} n={len(S):4d}  expected material vs best safe move {d.mean():+.2f} pawns "
              f"(risk bought >= +1 expected pawn in {np.mean(d >= 1):.0%}, cost expected material in {np.mean(d < 0):.0%}); "
              f"captures {np.mean([r['capture'] for r in S]):.0%}; mean exposure {np.mean([r['expo'] for r in S]):.0%}; "
              f"actually lost >= 2 on the true board {np.mean([r['true_net'] <= -2 for r in S]):.0%}")
    print('\nD. calibration of exposure on chosen moves (predicted share of boards vs actual loss rate on the true board)')
    for g, R in groups.items():
        e = np.array([r['expo'] for r in R]); a = np.array([r['true_net'] <= -2 for r in R])
        print(f'   {g:12s} ' + '  '.join(f'[{lo:.0%},{hi:.0%}): {e[(e >= lo) & (e < hi)].mean() if ((e >= lo) & (e < hi)).any() else 0:.0%} -> {a[(e >= lo) & (e < hi)].mean() if ((e >= lo) & (e < hi)).any() else 0:.0%} (n={((e >= lo) & (e < hi)).sum()})'
                                     for lo, hi in ((0, 1e-9), (1e-9, .1), (.1, .3), (.3, .5), (.5, 1.01))))


if __name__ == '__main__':
    main()
