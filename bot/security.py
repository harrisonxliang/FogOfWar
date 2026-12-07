"""Security penalty (maximin-flavoured robustness against hidden attackers).

For each legal move, the share of possible worlds (uniform over a sample of the
tracker's consistent set, NOT the belief weights) in which the moved piece can
be won on its destination square: attacked there, and undefended or attacked by
a cheaper piece. The move is charged sec_pen * E[net loss] cp, where net loss =
piece value - value captured by the move. Active from ply sec_min_ply on.
Offline (v11 replay, Stockfish judge, plies 40+): exposed moves (share >= 0.15)
26% -> 14%, piece blunders 14.5% -> 13.0%.
"""
from __future__ import annotations

import chess
import numpy as np

VALUE_CP = {chess.PAWN: 100, chess.KNIGHT: 300, chess.BISHOP: 300,
            chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}


def _net_loss(board: chess.Board, move: chess.Move, side: bool, value: float) -> float:
    """cp we stand to lose on the destination in this world: our piece's value minus
    what the move captures, if the piece can be won there (else 0)."""
    if not board.is_pseudo_legal(move):
        return 0.0
    victim = board.piece_at(move.to_square)
    gained = VALUE_CP[victim.piece_type] if victim is not None and victim.color != side else 0.0
    if board.is_en_passant(move):
        gained = VALUE_CP[chess.PAWN]
    if gained >= value:
        return 0.0
    after = board.copy(stack=False)
    after.push(move)
    attackers = after.attackers(not side, move.to_square)
    if not attackers:
        return 0.0
    if after.attackers(side, move.to_square) and \
            min(VALUE_CP[after.piece_at(a).piece_type] or 1e9 for a in attackers) >= value:
        return 0.0
    return value - gained


def exposure(worlds, legal, side, rng, max_worlds=200, quiet_only=False):
    n = len(worlds)
    idx = range(n) if n <= max_worlds else rng.choice(n, int(max_worlds), replace=False)
    boards = []
    for i in idx:
        b = worlds[int(i)].copy(stack=False)
        b.turn = side
        boards.append(b)
    out = {}
    for mv in legal:
        piece = boards[0].piece_at(mv.from_square)
        if piece is None or piece.piece_type == chess.KING:
            continue  # king safety is move_risk's job
        if quiet_only and boards[0].piece_at(mv.to_square) is not None:
            continue  # visible capture: priced by capture_risk (v14)
        value = VALUE_CP[mv.promotion] if mv.promotion else VALUE_CP[piece.piece_type]
        loss = float(np.mean([_net_loss(b, mv, side, value) for b in boards]))
        if loss > 0:
            out[mv] = loss
    return out


def add_security_penalty(extra, worlds, legal, side, cfg, rng):
    for mv, loss in exposure(worlds, legal, side, rng, cfg.sec_worlds,
                             quiet_only=cfg.sec_quiet_only > 0).items():
        extra[mv] = extra.get(mv, 0.0) + cfg.sec_pen * loss
    return extra
