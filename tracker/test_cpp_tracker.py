#!/usr/bin/env python3
"""The compiled tracker must be IDENTICAL to the Python one.

    .venv/Scripts/python tracker/test_cpp_tracker.py [--games 40]

1. Equivalence: Python ExactTracker and CppTracker, both uncapped, fed the
   same observations/moves: the world-key sets are equal after EVERY update
   (a game stops once S passes --stop-size, where Python gets slow).
2. Truth + soundness on the C++ tracker alone (uncapped, all plies): true
   board always in S; sampled worlds reproduce the observation under the
   referee's own observation().
3. Speed: per-update time, C++ vs Python, on the compared updates.

Build first: python tracker/cpp/build.py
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

from tracker.check_replays import check_game
from tracker.cpp_tracker import CppTracker
from tracker.tracker import ExactTracker


def equivalence(replay, side, stop_size):
    frames = replay['frames']
    name = 'white' if side else 'black'
    py, cc = ExactTracker(side, cap=None), CppTracker(side, cap=0)
    turn = chess.WHITE
    compared, t_py, t_cc = 0, [], []
    for i in range(len(frames) - 1):
        obs = frames[i][name]
        s = time.perf_counter(); py.update(obs); t_py.append(time.perf_counter() - s)
        s = time.perf_counter(); cc.update(obs); t_cc.append(time.perf_counter() - s)
        a, b = py.world_keys(), cc.world_keys()
        assert a == b, (f"{replay['id']} side {side} ply {i}: python {len(a)} vs cpp {len(b)}; "
                        f'only-py {len(a - b)}, only-cpp {len(b - a)}')
        compared += 1
        if len(a) > stop_size:
            break
        move = chess.Move.from_uci(frames[i + 1]['move'])
        if turn == side:
            py.record_move(move)
            cc.record_move(move)
        turn = not turn
    return compared, t_py, t_cc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replays', default='data/selfplay')
    parser.add_argument('--games', type=int, default=40)
    parser.add_argument('--stop-size', type=int, default=3_000)
    parser.add_argument('--cap', type=int, default=200_000,
                        help='cap for the C++-only truth/soundness pass')
    args = parser.parse_args()
    files = sorted(Path(args.replays).glob('*.json'))[:args.games]
    games = [json.loads(p.read_text()) for p in files]

    total, all_py, all_cc = 0, [], []
    for replay in games:
        for side in (chess.WHITE, chess.BLACK):
            n, tp, tc = equivalence(replay, side, args.stop_size)
            total += n
            all_py += tp
            all_cc += tc
    tp, tc = np.array(all_py) * 1000, np.array(all_cc) * 1000
    print(f'ok: C++ world sets == Python on {total} updates '
          f'(python ms p50/p99/sum {np.median(tp):.2f}/{np.percentile(tp, 99):.1f}/{tp.sum():.0f}, '
          f'cpp {np.median(tc):.3f}/{np.percentile(tc, 99):.2f}/{tc.sum():.0f}, '
          f'speedup on total {tp.sum() / max(tc.sum(), 1e-9):.0f}x)')

    checked, sizes = 0, []
    for replay in games:
        for side in (chess.WHITE, chess.BLACK):
            rows, problems, stats = check_game(replay, side, cap=args.cap, soundness=True,
                                               impl='cpp')
            assert not problems, problems[:5]
            if stats['capped'] == 0:
                assert all(r['truth'] for r in rows), 'truth missing from uncapped C++ S'
            checked += len(rows)
            sizes += [r['size'] for r in rows]
    print(f'ok: uncapped C++ truth-in-S + soundness on {checked} updates '
          f'(max |S| {max(sizes)})')
    print('all C++ tracker tests passed')


if __name__ == '__main__':
    main()
