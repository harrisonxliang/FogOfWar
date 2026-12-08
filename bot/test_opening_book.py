"""Tests for bot/opening_book.py (observation-keyed opening book)."""
import glob
import json
import os
from types import SimpleNamespace

import chess
import pytest

from bot import opening_book as ob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WROOT = 'RNBQKBNRPPPPPPPP----------------????????????????????????????????'
BROOT = '????????????????????????????????----------------pppppppprnbqkbnr'
B1_KEY = '2290596902027984082'   # lane C prototype: key_hash(2, BROOT)


def cfg(level=2, max_ply=10, min_edge=0.02):
    return SimpleNamespace(opening_book=level, book_max_ply=max_ply, book_min_edge=min_edge)


def black_after(white_uci):
    b = chess.Board()
    b.push_uci(white_uci)
    return list(b.legal_moves)


def test_key_hash_matches_lane_formula_for_black_root():
    assert str(ob.key_hash(2, BROOT)) == B1_KEY
    book = ob.load_book()
    assert B1_KEY in book
    assert book[B1_KEY]['move'] == 'c7c5' and book[B1_KEY]['k'] == 2
    assert ob.describe(2, BROOT) == book[B1_KEY]


def test_black_root_observation_reconstructed_from_a_replay():
    files = sorted(glob.glob(os.path.join(ROOT, 'local_games', 'arena_bulk', '*.json')))[:3]
    if not files:
        pytest.skip('no replays')
    with open(files[0], encoding='utf-8') as fh:
        frames = json.load(fh)['frames']
    # k=2: black moves at frame 2; its observation before the move is frames[1]['black']
    assert frames[0]['white'] == WROOT
    assert frames[1]['black'] == BROOT
    assert ob.describe(2, frames[1]['black'])['move'] == 'c7c5'


def test_black_first_move_is_c5_deep_and_one_move():
    legal = black_after('d2d4')
    assert ob.book_move(2, BROOT, legal, False, cfg(2)).uci() == 'c7c5'
    assert ob.book_move(2, BROOT, legal, False, cfg(1)).uci() == 'c7c5'


def test_white_first_move_is_d4():
    legal = list(chess.Board().legal_moves)
    assert ob.book_move(1, WROOT, legal, True, cfg(2)).uci() == 'd2d4'
    assert ob.book_move(1, WROOT, legal, True, cfg(1)).uci() == 'd2d4'


def test_miss_at_k5_returns_none():
    assert ob.describe(5, '?' * 64) is None
    assert ob.book_move(5, '?' * 64, list(chess.Board().legal_moves), True, cfg(2)) is None


def test_hit_with_illegal_move_returns_none():
    legal = [chess.Move.from_uci('e7e5'), chess.Move.from_uci('g8f6')]
    assert ob.book_move(2, BROOT, legal, False, cfg(2)) is None


def test_book_off_returns_none():
    assert ob.book_move(2, BROOT, black_after('d2d4'), False, cfg(0)) is None
    assert ob.book_move(1, WROOT, list(chess.Board().legal_moves), True, cfg(0)) is None


def test_edge_threshold_and_ply_cap_fall_through():
    legal = black_after('d2d4')
    # edge 0.0457 < 0.5 -> deep miss, but the one-move fallback still gives c5
    assert ob.book_move(2, BROOT, legal, False, cfg(2, min_edge=0.5)).uci() == 'c7c5'
    # a k=3 hit is refused by book_max_ply=2 and k=3 is not a first move -> None
    book = ob.load_book()
    h3 = next((h for h, e in book.items() if e['k'] == 3), None)
    if h3:
        assert ob.book_move(3, 'x' * 64, [], True, cfg(2, max_ply=2)) is None


def test_fail_open_on_missing_or_corrupt_table(tmp_path):
    assert ob.load_book(str(tmp_path / 'nope.json')) == {}
    bad = tmp_path / 'bad.json'
    bad.write_text('{not json', encoding='utf-8')
    assert ob.load_book(str(bad)) == {}
    assert ob.book_move(2, BROOT, black_after('d2d4'), False, cfg(2), path=str(bad)).uci() == 'c7c5'
    assert ob.book_move(1, WROOT, None, True, cfg(2)) is None   # bad legal_moves -> never raises
