"""Opponent-view value with Stockfish (Dec 3): what would THEY play on the board
they can see, and what does that do to us on the true board?

Method A assumes a clairvoyant opponent, so the planner never plans a fog attack
and never credits a move for leaving their natural reply walking into our hidden
piece. Here the opponent's reply is chosen by Stockfish on their GHOST board
(bot.opp_view.make_ghost: our pieces outside their vision removed, our king kept)
and then played on the true world:

    V = (1 - beta) * V_clairvoyant + beta * V_blind
    V_blind = value for us after their ghost-board best move on the true world
              (terminal if that move captures our king; V_clairvoyant if the move
              is not legal on the true board - they tried to take a phantom).

Costs one extra engine `play` call per (world, move) pair (cached per turn).
configs.opp_view_beta = 0 disables. Validation can only come from the arena:
self-play opponents are fog-blind too, so the edge cancels (method C, Dec 3).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from boardeval.evaluator import terminal_score
from bot.opp_view import make_ghost


def sf_opp_view_value(x2, side, cfg, sf, depth):
    """x2: true world AFTER our move (opponent to move). sf: SFSearcher."""
    v_clair = sf(x2, side, depth)
    beta = float(getattr(cfg, 'opp_view_beta', 0.0) or 0.0)
    if beta <= 0.0 or getattr(sf, 'dead', False) or not hasattr(sf, 'best_move'):
        return v_clair
    try:
        ghost = make_ghost(x2, side)
        move = sf.best_move(ghost, int(getattr(cfg, 'opp_view_nodes', 2000)))
        if move is None or not x2.is_pseudo_legal(move):
            return v_clair
        x3 = x2.copy(stack=False)
        x3.push(move)
        t = terminal_score(x3, side)
        v_blind = t if t is not None else sf(x3, side, depth)
    except Exception:
        return v_clair
    return (1.0 - beta) * v_clair + beta * v_blind
