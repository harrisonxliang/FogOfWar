"""Method N's opponent model, history-free edition (P3 stand-in for the
tracker's full per-world opp_view_after).

The naive opponent chooses replies based on what THEY can see of world x2:
their believed board is x2 minus our pieces OUTSIDE their vision (the 'ghost'
board). This is exact for the present and approximates 'pieces stand where
last seen' with 'unseen pieces are unknown' — sound in FoW because vision
includes every square a piece can move to, so anything capturable is visible:
the ghost never hides a piece they could actually take.

Why it matters (arena post-mortem Dec 2): the clairvoyant min (method A)
refutes every fog raid WE consider with replies a real opponent cannot find
— the bot literally cannot attack. Method N scores their replies on the
ghost board, so our hidden batteries work, while the beta-mix with the
clairvoyant min keeps a safety floor against strong opponents.
"""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from referee import fow_moves
from tracker.fastvision import board_vision


def make_ghost(board, side):
    """The opponent's believed board of `board`: our (side's) pieces outside
    vision(board, not side) are removed — EXCEPT the king.

    Audit fix (Dec 3, the bug behind method N's first 0-6): removing our
    hidden king made every post-reply ghost eval terminal +WIN for them, so
    'their top-3 replies' were movegen-order noise. The king stays where it
    truly stands: they know one exists, they cannot exploit a square they
    cannot see, and keeping it preserves eval comparability across replies.
    """
    import chess
    them = not side
    visible = board_vision(board, them)
    ghost = board.copy(stack=False)
    for square in list(ghost.piece_map()):
        piece = ghost.piece_at(square)
        if (piece.color == side and piece.piece_type != chess.KING
                and not (visible >> square) & 1):
            ghost.remove_piece_at(square)
    return ghost


def naive_mixed_value(x2, side, cfg, searcher, ghost_eval):
    """V(x2) for method N: beta * clairvoyant min + (1-beta) * naive min.

    The naive component ranks the opponent's TRUE-legal replies by how good
    they look on the ghost board (their perspective), then takes the min of
    the TRUE continuation over only their top-3 — the replies a fog-blind
    opponent would actually consider.
    """
    v_min = searcher(x2, side, cfg.search_depth)
    if cfg.beta >= 1.0:
        return v_min
    replies = list(fow_moves(x2))
    if not replies:
        return v_min
    ghost = make_ghost(x2, side)
    believed = np.empty(len(replies))
    for i, reply in enumerate(replies):
        g2 = ghost.copy(stack=False)
        g2.push(reply)  # push is unchecked; removing pieces only frees lines
        believed[i] = ghost_eval(g2, not side)
    v_naive = None
    for i in np.argsort(-believed)[:3]:
        x3 = x2.copy(stack=False)
        x3.push(replies[int(i)])
        value = searcher(x3, side, max(1, cfg.search_depth - 1))
        if v_naive is None or value < v_naive:
            v_naive = value
    return cfg.beta * v_min + (1.0 - cfg.beta) * v_naive
