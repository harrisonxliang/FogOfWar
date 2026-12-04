"""Fog static-exchange hedge for CAPTURES (Dec 4).

Corpus fit (scratchpad capturerisk.py, 3000 arena games, 33k captures by
N/B/R/Q onto squares with NO visible enemy attacker): the chance that the
capturing piece is taken back next ply by a piece the capturer could NOT see
rises steeply with the destination's exposure in the capturer's own
observation (unseen squares from which an enemy piece could attack it):
    Q x minor   ex 0: 2.5%   3-4: 11%   5-7: 16%   8+: 30%   (E[net] +1.7 of +3)
    Q x pawn    ex 0: 2%     3-4:  9%   5-7: 12%   8+: 27%   (E[net] -0.65!)
    R x minor              3-4: 15%   5-7: 26%   8+: 56%
    B/N x minor            3-4: 8-20% 5-7: 23-31% 8+: 63-66%
The per-world search prices a recapture only in sampled worlds that contain
the defender; v10 lost 2.45 pts/game to such poisoned captures (40 queens in
166 games). This module charges every capture move P(hidden recapture) x
value(capturer) x (1 - REGAIN), scaled by configs.capture_risk, as an
extra penalty in the planner (same channel as the repetition discourager).
"""
from __future__ import annotations

import itertools
import chess

VALUE = {chess.PAWN: 100, chess.KNIGHT: 300, chess.BISHOP: 300, chess.ROOK: 500, chess.QUEEN: 900}
REGAIN = 0.2          # share of the capturer's value we win back by re-recapturing
BUCKETS = (0, 1, 3, 5, 8)   # exposure >= these -> bucket index 0..4
# P(hidden recapture) by capturer, victim class (pawn / minor-or-rook / queen), bucket
P_HIDDEN = {
    chess.QUEEN:  {'p': (0.022, 0.109, 0.087, 0.115, 0.267), 'm': (0.025, 0.051, 0.109, 0.156, 0.300), 'q': (0.30, 0.35, 0.419, 0.496, 0.712)},
    chess.ROOK:   {'p': (0.046, 0.082, 0.126, 0.191, 0.340), 'm': (0.050, 0.078, 0.150, 0.262, 0.556), 'q': (0.05, 0.06, 0.067, 0.173, 0.345)},
    chess.BISHOP: {'p': (0.016, 0.054, 0.168, 0.209, 0.350), 'm': (0.020, 0.022, 0.200, 0.309, 0.659), 'q': (0.05, 0.08, 0.10, 0.140, 0.264)},
    chess.KNIGHT: {'p': (0.023, 0.060, 0.120, 0.168, 0.394), 'm': (0.000, 0.000, 0.077, 0.226, 0.628), 'q': (0.00, 0.00, 0.01, 0.018, 0.198)},
}
_PIECE = {'n': chess.KNIGHT, 'b': chess.BISHOP, 'r': chess.ROOK, 'q': chess.QUEEN, 'p': chess.PAWN, 'k': chess.KING}


def _bucket(ex: int) -> int:
    b = 0
    for i, lo in enumerate(BUCKETS):
        if ex >= lo:
            b = i
    return b


def exposure_from_obs(obs: str, white: bool, t: int, has: set) -> int:
    """Unseen squares of `obs` (64 chars, '?' = unseen, a1 = index 0) from which
    an enemy piece type in `has` ({'N','B','R','Q','P'}) could attack square t.
    Rays run through unseen squares (the blocker is unknown) and stop at the
    first SEEN occupied square."""
    ex = 0
    if 'N' in has:
        for s in chess.SquareSet(chess.BB_KNIGHT_ATTACKS[t]):
            if obs[s] == '?':
                ex += 1
    tf, tr = t % 8, t // 8
    for df, dr, kinds in ((1, 0, 'RQ'), (-1, 0, 'RQ'), (0, 1, 'RQ'), (0, -1, 'RQ'),
                          (1, 1, 'BQ'), (1, -1, 'BQ'), (-1, 1, 'BQ'), (-1, -1, 'BQ')):
        if not any(k in has for k in kinds):
            continue
        f, r = tf + df, tr + dr
        while 0 <= f < 8 and 0 <= r < 8:
            s = r * 8 + f
            if obs[s] == '?':
                ex += 1
            elif obs[s] != '-':
                break
            f += df
            r += dr
    if 'P' in has:
        pr = tr + (1 if white else -1)
        if 0 <= pr < 8:
            for pf in (tf - 1, tf + 1):
                if 0 <= pf < 8 and obs[pr * 8 + pf] == '?':
                    ex += 1
    return ex


def _visible_attacker(obs: str, white: bool, t: int) -> bool:
    board = chess.Board(None)
    for i, c in enumerate(obs):
        if c not in '-?':
            board.set_piece_at(i, chess.Piece.from_symbol(c))
    return bool(board.attackers(not white, t))


def enemy_inventory(worlds, side: bool, limit: int = 32) -> set:
    """Enemy piece types present in any of the first `limit` worlds."""
    has = set()
    try:
        for w in itertools.islice(worlds, limit):
            them = w.occupied_co[not side]
            if w.knights & them: has.add('N')
            if w.bishops & them: has.add('B')
            if w.rooks & them: has.add('R')
            if w.queens & them: has.add('Q')
            if w.pawns & them: has.add('P')
    except Exception:
        return {'N', 'B', 'R', 'Q', 'P'}
    return has or {'N', 'B', 'R', 'Q', 'P'}


def capture_risk_penalties(obs: str, side: bool, legal_moves, worlds, scale: float) -> dict:
    """{move: cp penalty} for capture moves by N/B/R/Q whose destination has
    no visible enemy attacker (the search prices visible recaptures itself)."""
    out = {}
    if scale <= 0 or not obs or len(obs) != 64:
        return out
    has = None
    for mv in legal_moves:
        a, t = mv.from_square, mv.to_square
        pc, tgt = obs[a], obs[t]
        if pc in '-?' or tgt in '-?':
            continue
        cap_type = _PIECE.get(pc.lower())
        vic_type = _PIECE.get(tgt.lower())
        if cap_type not in P_HIDDEN or vic_type in (None, chess.KING):
            continue
        if _visible_attacker(obs, side, t):
            continue
        if has is None:
            has = enemy_inventory(worlds, side)
        ex = exposure_from_obs(obs, side, t, has)
        vclass = 'p' if vic_type == chess.PAWN else 'q' if vic_type == chess.QUEEN else 'm'
        p = P_HIDDEN[cap_type][vclass][_bucket(ex)]
        cp = scale * p * VALUE[cap_type] * (1.0 - REGAIN)
        if cp >= 1.0:
            out[mv] = cp
    return out
