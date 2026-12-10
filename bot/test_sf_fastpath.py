"""Candidate #13 (per-pair Python overhead): the fast path must ask the engine
for EXACTLY the position the slow path did.

  _plain_board(x)  == chess.Board(None).set_fen(x.fen()) + clean rights + ep check
  _fast_fen(b)     == b.fen(shredder=False, en_passant='fen')  (python-chess's
                      position line)
  bitboard memo key <-> board_fen() key: same equivalence classes
  _RawUci.analyse  merges info lines like python-chess's AnalysisResult.info

Run: .venv/Scripts/python -m pytest bot/test_sf_fastpath.py -q -p no:cacheprovider
"""
from __future__ import annotations

import io
import json
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess
import chess.engine

from referee import FowBoard
from bot.sf_search import _RawUci, _fast_fen, _plain_board


def _old_plain(board):
    b = chess.Board(None)
    b.set_fen(board.fen())
    b.castling_rights = b.clean_castling_rights()
    if b.ep_square is not None and not b.has_legal_en_passant():
        b.ep_square = None
    return b


def _old_key(board):
    return (board.board_fen(), board.turn, board.castling_rights, board.ep_square)


def _new_key(board):
    return (board.pawns, board.knights, board.bishops, board.rooks, board.queens,
            board.kings, board.occupied_co[1], board.turn, board.castling_rights,
            board.ep_square)


def _sample_boards(n_games=60, seed=7):
    """FoW playouts (pseudo-legal moves, kings may be captured): promotions,
    castling, ep, and positions that are chess-illegal all occur."""
    rng = random.Random(seed)
    boards = []
    for _ in range(n_games):
        b = FowBoard()
        for _ply in range(rng.randint(5, 80)):
            moves = list(b.generate_pseudo_legal_moves())
            if not moves or b.king(True) is None or b.king(False) is None:
                break
            mv = rng.choice(moves)
            b.push(mv)
            boards.append(b.copy(stack=False))
    cache = Path(tempfile.gettempdir()) / 'fow_bench_pairs_worlds.json'
    if cache.exists():  # the bench's tracker worlds, when they have been built
        for pos in json.loads(cache.read_text())['positions']:
            for fen in pos['fens'][:40]:
                w = FowBoard(fen)
                for mv in list(w.generate_pseudo_legal_moves())[:5]:
                    x2 = w.copy(stack=False)
                    x2.push(mv)
                    boards.append(x2)
    return boards


def test_plain_board_matches_set_fen_round_trip():
    boards = _sample_boards()
    assert len(boards) > 500
    for x in boards:
        a, b = _old_plain(x), _plain_board(x)
        assert a.fen(shredder=False, en_passant='fen') == b.fen(shredder=False, en_passant='fen')
        assert (a.castling_rights, a.ep_square, a.promoted, a.turn) == \
               (b.castling_rights, b.ep_square, b.promoted, b.turn)
        assert a.status() == b.status()
        assert (a.halfmove_clock, a.fullmove_number) == (b.halfmove_clock, b.fullmove_number)


def test_fast_fen_matches_python_chess_position_line():
    for x in _sample_boards(seed=11):
        b = _plain_board(x)
        assert _fast_fen(b) == b.fen(shredder=False, en_passant='fen')
    # Castling letters and ep squares on the start position and after 1. e4.
    s = chess.Board()
    assert _fast_fen(s) == chess.STARTING_FEN
    s.push_san('e4')
    assert _fast_fen(s) == s.fen(shredder=False, en_passant='fen')
    # Not-clean rights (never produced by _plain_board) defer to python-chess.
    odd = chess.Board('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')
    odd.castling_rights = chess.BB_A1 | chess.BB_H1 | chess.BB_B8
    assert _fast_fen(odd) == odd.fen(shredder=False, en_passant='fen')


def test_bitboard_key_has_same_equivalence_classes_as_board_fen_key():
    boards = _sample_boards(seed=3)
    by_old, by_new = {}, {}
    for i, x in enumerate(boards):
        by_old.setdefault(_old_key(x), []).append(i)
        by_new.setdefault(_new_key(x), []).append(i)
    assert sorted(map(tuple, by_old.values())) == sorted(map(tuple, by_new.values()))


def _fake_raw(stdout_lines):
    raw = _RawUci.__new__(_RawUci)
    raw.proc = SimpleNamespace(stdout=io.BytesIO(b''.join(l + b'\n' for l in stdout_lines)),
                               stdin=io.BytesIO(), poll=lambda: None)
    raw._pending = []
    raw.config, raw.defaults, raw.options, raw.id = {}, {}, set(), {}
    raw.first_game = False
    return raw


def test_raw_analyse_merges_info_like_python_chess():
    lines = [
        b'info string NNUE evaluation using nn-abc.nnue',
        b'info depth 1 seldepth 1 multipv 1 score cp 31 nodes 20 nps 20000 hashfull 0 tbhits 0 time 1 pv e2e4',
        b'info depth 2 seldepth 2 multipv 1 score cp 25 lowerbound nodes 60 nps 60000 time 1 pv e2e4 e7e5',
        b'info depth 3 currmove d2d4 currmovenumber 2',
        b'info depth 3 seldepth 4 multipv 1 score mate -2 nodes 4012 nps 1000000 time 4 pv d2d4 d7d5',
        b'bestmove d2d4 ponder d7d5',
    ]
    fen = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1'
    raw = _fake_raw(lines)
    sent = []
    raw.send_line = sent.append
    info = raw.analyse(fen, 14, 4000)
    assert sent == [f'position fen {fen}', 'go depth 14 nodes 4000']
    # python-chess merges every info line into one dict: last score / nodes / depth win.
    ref = {}
    root = chess.Board(fen)
    for l in lines[:-1]:
        ref.update(chess.engine._parse_uci_info(l.decode()[5:], root, chess.engine.INFO_ALL))
    assert info['score'] == ref['score']
    assert info['nodes'] == ref['nodes'] == 4012
    assert info['depth'] == ref['depth'] == 3
    assert info['score'].pov(chess.WHITE).mate() == 2   # black (mover) gets mated


def test_raw_setoption_only_when_differs_from_default():
    raw = _fake_raw([])
    raw.options = {'Threads', 'Hash', 'Ponder', 'MultiPV'}
    raw.defaults = {'Threads': 1, 'Hash': 16, 'Ponder': False, 'MultiPV': 1}
    sent = []
    raw.send_line = sent.append
    raw.flush = lambda: None
    raw.configure({'Threads': 1, 'Hash': 32})
    assert sent == ['setoption name Hash value 32']   # what python-chess sent (captured Dec 8)
    raw.configure({'Threads': 2})
    assert sent[-1] == 'setoption name Threads value 2'
    raw._prelude(True)
    assert sent[-1] == 'setoption name Threads value 2'  # Ponder false / MultiPV 1 are defaults: silent
