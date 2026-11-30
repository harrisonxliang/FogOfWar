#!/usr/bin/env python3
"""Correctness + size/timing check for the exact tracker on replay files.

For every game and BOTH sides, feeds observations in the referee's protocol
order (an observation before every ply; record_move after our own ply) and
checks after every update:

  - truth-in-S: the true board (placement + castling + ep + turn) is in S.
    A miss while S was never capped/rebuilt is a TRACKER BUG.
  - legal moves: ObservationTracker's legal set == fow_moves(true board)
    on our turns (sanity on the interface the planner uses).

Reports |S| and update time by ply bucket. Works on self-play and arena
replays (same schema: frames with 'board', 'white', 'black', 'move').

    .venv/Scripts/python tracker/check_replays.py --replays data/selfplay --games 50
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess
import numpy as np

import random

from referee import FowBoard, fow_moves, observation
from tracker.tracker import ExactTracker, world_key


def make_tracker(impl, side, cap, time_budget=None, debug=False):
    if impl == 'cpp':
        from tracker.cpp_tracker import CppTracker
        return CppTracker(side, cap=cap, time_budget=time_budget)
    return ExactTracker(side, cap=cap, time_budget=time_budget, debug=debug)


def check_game(replay, side, cap, time_budget=None, debug=False, soundness=False, impl='py'):
    frames = replay['frames']
    name = 'white' if side else 'black'
    tracker = make_tracker(impl, side, cap, time_budget, debug)
    true = FowBoard()
    rows, problems = [], []
    for i in range(len(frames) - 1):  # the referee never sends the final frame's obs
        obs = frames[i][name]
        tracker.update(obs)
        keys = tracker.world_keys()
        truth_in = world_key(true) in keys
        approximate = not tracker.exact
        if not truth_in and not approximate:
            problems.append(f'ply {i}: truth missing from exact S (size {len(keys)})')
        if soundness and tracker.stats['fallback'] == 0:
            # Every world must reproduce the observation under the REFEREE's rule.
            worlds = tracker.worlds()
            idx = range(len(worlds)) if len(worlds) <= 30 else \
                random.Random(i).sample(range(len(worlds)), 30)
            for w in (worlds[j] for j in idx):
                if observation(w, side) != obs:
                    problems.append(f'ply {i}: unsound world {w.fen()}')
                    break
        rows.append({'ply': i, 'size': tracker.size(), 'time': tracker.stats['times'][-1],
                     'truth': truth_in, 'approx': approximate})
        move = chess.Move.from_uci(frames[i + 1]['move'])
        if true.turn == side:
            ours = {m.uci() for m in tracker.legal_moves()}
            theirs = {m.uci() for m in fow_moves(true)}
            if ours != theirs:
                problems.append(f'ply {i}: legal set mismatch {sorted(ours ^ theirs)}')
            tracker.record_move(move)
        true.push(move)
    return rows, problems, tracker.stats


def bucket(ply):
    for hi in (10, 20, 40, 60, 80, 120):
        if ply < hi:
            return f'<{hi}'
    return '120+'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replays', type=Path, default=Path('data/selfplay'))
    parser.add_argument('--games', type=int, default=20)
    parser.add_argument('--cap', type=int, default=20_000)
    parser.add_argument('--max-plies', type=int, default=None,
                        help='skip games longer than this (speed)')
    parser.add_argument('--time-budget', type=float, default=None,
                        help='per-update expansion budget in seconds (default: none)')
    parser.add_argument('--debug', action='store_true',
                        help='assert bitboard predictions equal the pushed boards')
    parser.add_argument('--soundness', action='store_true',
                        help='re-check sampled worlds with referee.observation')
    parser.add_argument('--impl', choices=('py', 'cpp'), default='py',
                        help='tracker implementation: pure Python or the compiled core')
    parser.add_argument('--out', type=Path, default=None, help='write JSON results here')
    args = parser.parse_args()

    files = sorted(args.replays.glob('*.json'))[:args.games]
    all_rows, all_problems = [], []
    totals = {'capped': 0, 'truncated': 0, 'rebuilt': 0, 'fallback': 0}
    started = time.monotonic()
    for path in files:
        replay = json.loads(path.read_text())
        if args.max_plies and len(replay['frames']) - 1 > args.max_plies:
            continue
        for side in (chess.WHITE, chess.BLACK):
            rows, problems, stats = check_game(replay, side, args.cap, args.time_budget,
                                               args.debug, args.soundness, args.impl)
            for r in rows:
                r['game'] = path.name
                r['side'] = 'w' if side else 'b'
                # policy of the OPPONENT (whose hidden moves inflate S)
                r['opp'] = replay.get('black' if side else 'white', '?')
            all_rows += rows
            all_problems += [f'{path.name} {"w" if side else "b"} {p}' for p in problems]
            for k in totals:
                totals[k] += stats[k]
    elapsed = time.monotonic() - started

    sizes = np.array([r['size'] for r in all_rows])
    times = np.array([r['time'] for r in all_rows]) * 1000
    exact_rows = [r for r in all_rows if not r['approx']]
    approx_rows = [r for r in all_rows if r['approx']]
    print(f'{len(files)} games, {len(all_rows)} updates, {elapsed:.0f}s wall')
    print(f'truth-in-S exact: {sum(r["truth"] for r in exact_rows)}/{len(exact_rows)}   '
          f'after cap/rebuild: {sum(r["truth"] for r in approx_rows)}/{len(approx_rows)}')
    print(f'cap events {totals["capped"]}, truncated expansions {totals["truncated"]}, '
          f'rebuilds {totals["rebuilt"]}, stub fallbacks {totals["fallback"]}')
    print(f'|S|  median {np.median(sizes):.0f}  p90 {np.percentile(sizes, 90):.0f}  max {sizes.max()}')
    print(f'ms   median {np.median(times):.1f}  p90 {np.percentile(times, 90):.1f}  '
          f'p99 {np.percentile(times, 99):.1f}  max {times.max():.0f}')
    print('\nby ply   n      |S| med   |S| p90   |S| max   ms med   ms p99   ms max')
    order = ['<10', '<20', '<40', '<60', '<80', '<120', '120+']
    for b in order:
        rs = [r for r in all_rows if bucket(r['ply']) == b]
        if not rs:
            continue
        s = np.array([r['size'] for r in rs])
        t = np.array([r['time'] for r in rs]) * 1000
        print(f'{b:6} {len(rs):5}  {np.median(s):9.0f} {np.percentile(s, 90):9.0f} {s.max():9} '
              f'{np.median(t):8.1f} {np.percentile(t, 99):8.1f} {t.max():8.0f}')
    print('\nby opponent policy     n   |S| med  |S| p90  truth%  ms p99')
    for opp in sorted({r['opp'] for r in all_rows}):
        rs = [r for r in all_rows if r['opp'] == opp]
        s = np.array([r['size'] for r in rs])
        t = np.array([r['time'] for r in rs]) * 1000
        print(f'{opp:18} {len(rs):5} {np.median(s):8.0f} {np.percentile(s, 90):8.0f} '
              f'{100 * np.mean([r["truth"] for r in rs]):6.1f} {np.percentile(t, 99):7.0f}')
    if all_problems:
        print(f'\nPROBLEMS ({len(all_problems)}):')
        for p in all_problems[:30]:
            print('  ' + p)
    else:
        print('\nno problems')
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({'rows': all_rows, 'problems': all_problems,
                                        'totals': totals, 'args': vars(args) | {
                                            'replays': str(args.replays), 'out': str(args.out)}},
                                       default=str))


if __name__ == '__main__':
    main()
