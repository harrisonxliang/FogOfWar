"""Bitboard re-implementation of referee.observation's visibility rule.

referee.observation(board, side) costs ~400 us in python-chess (board copy +
Move objects + 64 piece_at calls). The tracker calls it once per candidate
world, so it dominates. This module computes the same thing from integer
bitboards in a few microseconds. test_tracker.py asserts equality with the
referee on every position of the self-play replays (both sides, both turns).

Visible squares for `side` (referee.observation):
  our pieces
  ∪ destinations of our pseudo-legal moves (no check rule):
      knights/king/sliders: attacks & ~ours
      pawns: single push to empty, double push from start rank through empty,
             diagonal captures onto THEIR pieces, en passant (only when it is
             our turn: the referee drops ep_square when side != turn) — plus
             the en-passant-captured pawn's square
      castling: destinations are always already visible through the rook's
             own attacks whenever castling is pseudo-legal (the files between
             king and rook must be empty), so no extra term.
"""
from __future__ import annotations

import chess

BB_ALL = chess.BB_ALL
FILE_A, FILE_H = chess.BB_FILE_A, chess.BB_FILE_H
RANK_3, RANK_6 = chess.BB_RANK_3, chess.BB_RANK_6
KNIGHT, KING = chess.BB_KNIGHT_ATTACKS, chess.BB_KING_ATTACKS
DIAG_ATT, DIAG_MASK = chess.BB_DIAG_ATTACKS, chess.BB_DIAG_MASKS
RANK_ATT, RANK_MASK = chess.BB_RANK_ATTACKS, chess.BB_RANK_MASKS
FILE_ATT, FILE_MASK = chess.BB_FILE_ATTACKS, chess.BB_FILE_MASKS
PIECE_TYPES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)


def _squares(bb):
    while bb:
        lsb = bb & -bb
        yield lsb.bit_length() - 1
        bb ^= lsb


def static_vision(knights, kings, ours):
    """Vision from knights + king: independent of occupancy except our own."""
    v = 0
    for sq in _squares(knights):
        v |= KNIGHT[sq]
    for sq in _squares(kings):
        v |= KING[sq]
    return v & ~ours


def slider_rays(diag, ortho, occ):
    """Union of our sliders' attack sets (up to and including first blockers)."""
    rays = 0
    while diag:
        lsb = diag & -diag
        sq = lsb.bit_length() - 1
        rays |= DIAG_ATT[sq][DIAG_MASK[sq] & occ]
        diag ^= lsb
    while ortho:
        lsb = ortho & -ortho
        sq = lsb.bit_length() - 1
        rays |= RANK_ATT[sq][RANK_MASK[sq] & occ] | FILE_ATT[sq][FILE_MASK[sq] & occ]
        ortho ^= lsb
    return rays


def pawn_sensitive(side, pawns):
    """Squares whose occupancy can change what our pawns see: push squares
    (single + double from the start rank) and diagonal capture squares.
    Independent of occupancy, so computed once per update."""
    if side:
        single = (pawns << 8) & BB_ALL
        double = ((pawns & chess.BB_RANK_2) << 16) & BB_ALL
        attacks = (((pawns & ~FILE_A) << 7) | ((pawns & ~FILE_H) << 9)) & BB_ALL
    else:
        single = pawns >> 8
        double = (pawns & chess.BB_RANK_7) >> 16
        attacks = ((pawns & ~FILE_A) >> 9) | ((pawns & ~FILE_H) >> 7)
    return single | double | attacks


def vision(side, pawns, diag, ortho, ours, theirs, static, ep_square=None, rays=None):
    """Visible-square mask. diag = our bishops|queens, ortho = rooks|queens,
    static = static_vision(...) (precomputed: it does not depend on them).
    ep_square only when it is OUR turn (referee drops it otherwise).
    rays: precomputed slider_rays(diag, ortho, ours|theirs), if available."""
    occ = ours | theirs
    v = ours | static | (rays if rays is not None else slider_rays(diag, ortho, occ))
    if side:
        single = (pawns << 8) & ~occ & BB_ALL
        double = ((single & RANK_3) << 8) & ~occ
        attacks = (((pawns & ~FILE_A) << 7) | ((pawns & ~FILE_H) << 9)) & BB_ALL
    else:
        single = (pawns >> 8) & ~occ
        double = ((single & RANK_6) >> 8) & ~occ
        attacks = ((pawns & ~FILE_A) >> 9) | ((pawns & ~FILE_H) >> 7)
    v |= single | double | (attacks & theirs)
    if ep_square is not None:
        ep_bb = 1 << ep_square
        # python-chess generate_pseudo_legal_ep: ep square empty, capturer on 5th/4th rank
        if not ep_bb & occ:
            rank = chess.BB_RANK_5 if side else chess.BB_RANK_4
            capturers = pawns & rank & chess.BB_PAWN_ATTACKS[not side][ep_square]
            if capturers:
                v |= ep_bb | (1 << (ep_square - 8 if side else ep_square + 8))
    # Non-pawn destinations exclude our own squares; ours are added back above.
    return v | ours


def board_vision(board, side):
    """Convenience: visible mask for `side` on a full board (tests, filter)."""
    ours = board.occupied_co[side]
    pawns = board.pawns & ours
    diag = (board.bishops | board.queens) & ours
    ortho = (board.rooks | board.queens) & ours
    static = static_vision(board.knights & ours, board.kings & ours, ours)
    # Slider attacks include our own squares; mask them out except ours-as-visible.
    ep = board.ep_square if board.turn == side else None
    return vision(side, pawns, diag, ortho, ours, board.occupied_co[not side], static, ep)


def fast_observation(board, side):
    """Same string as referee.observation(board, side) — for tests only."""
    v = board_vision(board, side)
    out = []
    for sq in range(64):
        if v >> sq & 1:
            piece = board.piece_at(sq)
            out.append(piece.symbol() if piece else '-')
        else:
            out.append('?')
    return ''.join(out)


class ObsMasks:
    """An observation string decoded into bitmasks for fast world checks."""

    __slots__ = ('visible', 'empty', 'ours', 'their_type', 'their_any')

    def __init__(self, obs, side):
        self.visible = self.empty = self.ours = self.their_any = 0
        self.their_type = {t: 0 for t in PIECE_TYPES}
        for sq, ch in enumerate(obs):
            if ch == '?':
                continue
            bit = 1 << sq
            self.visible |= bit
            if ch == '-':
                self.empty |= bit
            elif ch.isupper() == side:
                self.ours |= bit
            else:
                self.their_type[chess.Piece.from_symbol(ch).piece_type] |= bit
                self.their_any |= bit
