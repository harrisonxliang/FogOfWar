#!/usr/bin/env python3
"""Tracker regression tests (run before every merge; ~1 minute).

    .venv/Scripts/python tracker/test_tracker.py [--replays data/selfplay]

1. fast vision == referee.observation on every replay position, both sides.
2. Exact mode (no cap hit): the true board is in S after EVERY observation,
   bitboard predictions equal the boards python-chess actually pushes (debug),
   and sampled worlds reproduce the observation under the referee's own rule.
3. Protocol shape: worlds() have us to move on our turns, contain both kings,
   and a danger world (if any) is at index 0.
4. Fallback never leaves S empty, even when fed an inconsistent observation.

Needs self-play replays: python boardgen/generate_games.py --games 140 --out data/selfplay
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess

from referee import FowBoard, observation
from tracker.check_replays import check_game
from tracker.fastvision import fast_observation
from tracker.tracker import ExactTracker


def load(replays, limit=None):
    files = sorted(Path(replays).glob('*.json'))
    return [json.loads(p.read_text()) for p in files[:limit]]


def test_fast_vision(games):
    count = 0
    for replay in games:
        board = FowBoard()
        for frame in replay['frames']:
            if frame['move']:
                board.push(chess.Move.from_uci(frame['move']))
            for side in (chess.WHITE, chess.BLACK):
                assert fast_observation(board, side) == observation(board, side), \
                    f"{replay['id']} ply {frame['ply']} side {side}: {board.fen()}"
                count += 1
    print(f'ok: fast vision == referee on {count} positions')


def test_exact_truth(games, cap=20_000, max_plies=40):
    checked = 0
    for replay in games:
        if len(replay['frames']) - 1 > max_plies:
            continue
        for side in (chess.WHITE, chess.BLACK):
            rows, problems, stats = check_game(replay, side, cap, debug=True, soundness=True)
            assert not problems, problems[:5]
            if stats['capped'] == 0 and stats['rebuilt'] == 0:
                assert all(r['truth'] for r in rows)
            checked += len(rows)
    print(f'ok: truth in S / predictions / soundness over {checked} updates')


def test_protocol_shape(games):
    for replay in games[:6]:
        frames = replay['frames']
        for side in (chess.WHITE, chess.BLACK):
            name = 'white' if side else 'black'
            tracker = ExactTracker(side, cap=2_000, time_budget=0.5)
            true = FowBoard()
            for i in range(len(frames) - 1):
                tracker.update(frames[i][name])
                move = chess.Move.from_uci(frames[i + 1]['move'])
                if true.turn == side:
                    worlds = tracker.worlds()
                    assert worlds, 'S empty on our turn'
                    for w in worlds:
                        assert w.turn == side
                        assert w.king(chess.WHITE) is not None and w.king(chess.BLACK) is not None
                    if tracker.danger():
                        king = worlds[0].king(side)
                        assert worlds[0].attackers_mask(not side, king)
                    tracker.record_move(move)
                true.push(move)
    print('ok: worlds() shape (turn, both kings, danger first)')


def test_fallback_never_empty():
    tracker = ExactTracker(chess.WHITE, time_budget=0.5)
    tracker.update(FowBoard().fen and observation(FowBoard(), chess.WHITE))
    tracker.record_move(chess.Move.from_uci('e2e4'))
    after = FowBoard()
    after.push(chess.Move.from_uci('e2e4'))
    tracker.update(observation(after, chess.WHITE))
    # An impossible observation: our e4 pawn teleported back to e2.
    tracker.update(observation(FowBoard(), chess.WHITE))
    assert tracker.size() >= 1 and tracker.stats['fallback'] >= 1
    print('ok: inconsistent observation -> stub fallback, S never empty')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replays', default='data/selfplay')
    parser.add_argument('--games', type=int, default=40)
    args = parser.parse_args()
    games = load(args.replays, args.games)
    assert games, f'no replays in {args.replays}'
    test_fast_vision(games)
    test_protocol_shape(games)
    test_fallback_never_empty()
    test_exact_truth(games)
    print('all tracker tests passed')


if __name__ == '__main__':
    main()
