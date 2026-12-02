#!/usr/bin/env python3
"""Differential tests for the C++ search kernel against the Python reference.

    .venv/Scripts/python bot/test_cpp_search.py

Methodology mirrors Christine's tracker validation: the Python code is the
readable specification; the C++ must match it EXACTLY on randomly generated
positions, or print a reproducing FEN.
"""
from __future__ import annotations

from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess
from referee import FowBoard, fow_moves
from boardeval.evaluator import material_eval, terminal_score
from bot import cpp_search

SIDES = (chess.WHITE, chess.BLACK)


def random_positions(games=30, max_plies=40, seed=5):
    """Boards from random playouts (both turns, all phases), stopping when a
    king falls. Returns FowBoard copies."""
    rng = random.Random(seed)
    out = []
    for _ in range(games):
        board = FowBoard()
        for _ in range(rng.randrange(4, max_plies)):
            moves = list(fow_moves(board))
            if not moves:
                break
            board.push(rng.choice(moves))
            if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
                break
            out.append(board.copy(stack=False))
    return out


def py_minimax(board, side, depth):
    """Pure minimax with material_eval(fog=True) leaves — the specification
    for ft_search(use_qsearch=0). Mirrors s_search: terminal at every node,
    no-moves -> eval."""
    terminal = terminal_score(board, side)
    if terminal is not None:
        return terminal
    if depth <= 0:
        return material_eval(board, side, fog=True)
    moves = list(fow_moves(board))
    if not moves:
        # Referee: a mover with no pseudo-legal moves loses.
        return -100000.0 if board.turn == side else 100000.0
    best = None
    maximizing = board.turn == side
    for move in moves:
        board.push(move)
        value = py_minimax(board, side, depth - 1)
        board.pop()
        if best is None or (value > best) == maximizing:
            best = value
    return best


def test_eval_equality(positions):
    for board in positions:
        for side in SIDES:
            py = material_eval(board, side, fog=True)
            cpp = cpp_search.cpp_eval(board, side, fog=True)
            assert abs(py - cpp) < 1e-6, \
                f'eval mismatch {py} vs {cpp} side={side} fen={board.fen()}'
    print(f'ok: ft_eval == material_eval(fog=True) on {len(positions)}x2 positions')


def test_search_depth1_equality(positions):
    for board in positions:
        for side in SIDES:
            py = py_minimax(board, side, 1)
            cpp = cpp_search.cpp_search(board, side, 1, qsearch=False)
            assert abs(py - cpp) < 1e-6, \
                f'd1 mismatch {py} vs {cpp} side={side} fen={board.fen()}'
    print(f'ok: ft_search(d=1, no qsearch) == python minimax on {len(positions)}x2')


def test_search_depth2_equality(positions):
    subset = positions[:40]
    for board in subset:
        for side in SIDES:
            py = py_minimax(board, side, 2)
            cpp = cpp_search.cpp_search(board, side, 2, qsearch=False)
            assert abs(py - cpp) < 1e-6, \
                f'd2 mismatch {py} vs {cpp} side={side} fen={board.fen()}'
    print(f'ok: ft_search(d=2, no qsearch) == python minimax on {len(subset)}x2')


def test_qsearch_resolves_hanging_capture():
    # White queen can take a defended knight: plain eval at depth 0 after
    # Qxd5?? sees +N; qsearch sees the recapture. Compare the two directly on
    # the position AFTER the bad capture.
    board = FowBoard(None)
    board.set_piece_at(chess.A1, chess.Piece.from_symbol('K'))
    board.set_piece_at(chess.D5, chess.Piece.from_symbol('Q'))  # just captured
    board.set_piece_at(chess.H8, chess.Piece.from_symbol('k'))
    board.set_piece_at(chess.E6, chess.Piece.from_symbol('p'))  # defends d5
    board.turn = chess.BLACK
    board.castling_rights = 0
    plain = cpp_search.cpp_search(board, chess.WHITE, 0, qsearch=False)
    with_q = cpp_search.cpp_search(board, chess.WHITE, 0, qsearch=True)
    assert with_q < plain - 500, 'qsearch must see exd5 winning the queen'
    print('ok: quiescence resolves the hanging-queen recapture')


def test_qsearch_sees_quiet_promotion():
    # Reviewer repro: White Kh1+Rc5 vs Black Kh8 + pawn a2, BLACK to move.
    # The a2 pawn queens next ply; qsearch at depth 0 must price that, not
    # stand pat on the 240cp passer eval.
    board = FowBoard(None)
    board.set_piece_at(chess.H1, chess.Piece.from_symbol('K'))
    board.set_piece_at(chess.C5, chess.Piece.from_symbol('R'))
    board.set_piece_at(chess.H8, chess.Piece.from_symbol('k'))
    board.set_piece_at(chess.A2, chess.Piece.from_symbol('p'))
    board.turn = chess.BLACK
    board.castling_rights = 0
    value = cpp_search.cpp_search(board, chess.WHITE, 0, qsearch=True)
    assert value < -200, f'qsearch must see a1=Q, got {value}'
    print('ok: quiescence resolves a quiet promotion')


def test_search_catches_two_ply_trap():
    # The zhgf2qgt trap, faithfully: white king e1 BOXED by its own pieces
    # (Qd1, Bf1, Pd2, Pe2), f2 open and the only flight square. Black queen
    # g6 threatens Qg3 followed by Qxe1 — g3 is uncapturable and f2
    # unblockable, so after any move that ignores it the loss is FORCED in
    # 3 plies. g2g3 occupies the infiltration square and survives. This is
    # exactly what the 1-ply risk filter could not see (risk_floor hit 1.000
    # only after Qg3 was already on the board).
    board = FowBoard(None)
    for sq_name, symbol in (('e1', 'K'), ('d1', 'Q'), ('f1', 'B'), ('a1', 'R'),
                            ('d2', 'P'), ('e2', 'P'), ('f3', 'P'), ('g2', 'P'),
                            ('g6', 'q'), ('h8', 'k'), ('h7', 'p')):
        board.set_piece_at(chess.parse_square(sq_name),
                           chess.Piece.from_symbol(symbol))
    board.turn = chess.WHITE
    board.castling_rights = 0

    def after(uci):
        child = board.copy(stack=False)
        child.push(chess.Move.from_uci(uci))
        return cpp_search.cpp_search(child, chess.WHITE, 3)

    ignore = after('a1b1')   # ignores the threat -> Qg3, Qxe1 is unstoppable
    block = after('g2g4')    # the real game's save: g4 blocks, f3 defends it
    assert ignore <= -99000, f'forced loss must read as -WIN, got {ignore}'
    assert block > -50000, f'the blocking move must survive, got {block}'
    print('ok: depth-3 search proves the zhgf2qgt trap forced and finds g2g4')


def bench():
    board = FowBoard()
    nodes = []
    started = time.perf_counter()
    for move in list(fow_moves(board))[:10]:
        child = board.copy(stack=False)
        child.push(move)
        cpp_search.cpp_search(child, chess.WHITE, 3, nodes=nodes)
    elapsed = time.perf_counter() - started
    total = sum(nodes)
    print(f'bench: depth-3 from 10 openings: {total} nodes in {elapsed:.3f}s '
          f'({total / max(elapsed, 1e-9) / 1e6:.2f} Mnodes/s, '
          f'{elapsed / 10 * 1000:.1f} ms/move avg)')


if __name__ == '__main__':
    if not cpp_search.available():
        print('SKIP: fowtrack.dll missing or lacks ft_search '
              '(run tracker/cpp/build.py)', file=sys.stderr)
        sys.exit(1)
    positions = random_positions()
    test_eval_equality(positions)
    test_search_depth1_equality(positions)
    test_search_depth2_equality(positions)
    test_qsearch_resolves_hanging_capture()
    test_qsearch_sees_quiet_promotion()
    test_search_catches_two_ply_trap()
    bench()
    print('all cpp search tests passed')
