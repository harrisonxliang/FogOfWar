"""Conversion mode (boardeval/CANDIDATES.md #3): risk appetite by material lead.

Lane A evidence: ahead by 3+ pawns we lose 47 net pawns per 100 moves vs 8 when
even (poisoned captures 17.8, hidden snipes 26.1); 26 of 45 losses were
conversion failures. So when the belief says we are clearly ahead, tilt the
planner toward the worst world (lam up), tighten the absolute risk filter
(risk_cap down) and weigh the fog-SEE capture penalty more; when clearly
behind, loosen both (we need variance).

Pure functions, no state; everything here is wrapped so a bug can never cost
a move. The per-turn config returned by apply_conversion is a fresh
dataclasses.replace() copy - the caller's cfg is never mutated.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Optional, Sequence

import chess
import numpy as np

# Centipawn values; the king is 0 (both sides always have one).
_PIECE_VALUES = (
    ('pawns', 100),
    ('knights', 300),
    ('bishops', 300),
    ('rooks', 500),
    ('queens', 900),
)

_BEHIND_LAM = 0.1
_BEHIND_RISK_CAP = 0.35


def _board_balance(board: chess.Board, side: bool) -> int:
    """Material of `side` minus material of the other side, in cp (bitboards)."""
    us = board.occupied_co[side]
    them = board.occupied_co[not side]
    total = 0
    for attr, value in _PIECE_VALUES:
        bb = getattr(board, attr)
        total += value * (chess.popcount(bb & us) - chess.popcount(bb & them))
    return total


def material_lead(worlds: Sequence[chess.Board],
                  log_weights: Optional[np.ndarray],
                  side: bool,
                  max_worlds: int = 512) -> float:
    """Belief-weighted material balance (cp, our point of view).

    Softmax over the top `max_worlds` worlds by log weight; uniform when
    `log_weights` is None. Never raises (0.0 on any error / empty input).
    """
    try:
        n = len(worlds)
        if n == 0:
            return 0.0
        if log_weights is None:
            idx = np.arange(min(n, max_worlds))
            probs = np.full(len(idx), 1.0 / len(idx))
        else:
            lw = np.asarray(log_weights, dtype=float)
            if lw.shape[0] != n:
                n = min(n, lw.shape[0])
                lw = lw[:n]
            if n == 0:
                return 0.0
            if n > max_worlds:
                idx = np.argpartition(-lw, max_worlds - 1)[:max_worlds]
            else:
                idx = np.arange(n)
            sub = lw[idx]
            sub = sub - np.max(sub)
            probs = np.exp(sub)
            z = probs.sum()
            if not np.isfinite(z) or z <= 0:
                probs = np.full(len(idx), 1.0 / len(idx))
            else:
                probs /= z
        balances = np.fromiter((_board_balance(worlds[int(i)], side) for i in idx),
                               dtype=float, count=len(idx))
        return float(np.dot(probs, balances))
    except Exception:
        return 0.0


def apply_conversion(cfg, lead: float):
    """Per-turn config for this material lead; cfg itself is never mutated.

    conversion_mode <= 0 -> cfg unchanged.
    lead >= conv_lead    -> lam=conv_lam, risk_cap=conv_risk_cap,
                            capture_risk *= conv_crisk  (tighten; we are ahead)
    lead <= -conv_lead   -> lam=0.1, risk_cap=0.35 (more appetite; we are behind)
    otherwise            -> cfg unchanged.
    Never raises (returns cfg on error).
    """
    try:
        if float(getattr(cfg, 'conversion_mode', 0.0)) <= 0:
            return cfg
        conv_lead = float(getattr(cfg, 'conv_lead', 300.0))
        if lead >= conv_lead:
            crisk = float(getattr(cfg, 'capture_risk', 0.6)) * float(getattr(cfg, 'conv_crisk', 2.0))
            return replace(cfg,
                           lam=float(getattr(cfg, 'conv_lam', 0.35)),
                           risk_cap=float(getattr(cfg, 'conv_risk_cap', 0.15)),
                           capture_risk=crisk)
        if lead <= -conv_lead:
            return replace(cfg, lam=_BEHIND_LAM, risk_cap=_BEHIND_RISK_CAP)
        return cfg
    except Exception:
        return cfg


def describe(lead: float, cfg_before, cfg_after) -> str:
    """Short stderr fragment, e.g. 'conv lead=+412 lam=0.35 rcap=0.15 crisk=1.2'; '' if unchanged."""
    try:
        if cfg_after is cfg_before:
            return ''
        fields = ('lam', 'risk_cap', 'capture_risk')
        if all(getattr(cfg_after, f, None) == getattr(cfg_before, f, None) for f in fields):
            return ''
        return (f'conv lead={lead:+.0f} lam={getattr(cfg_after, "lam", 0.0):.2f} '
                f'rcap={getattr(cfg_after, "risk_cap", 0.0):.2f} '
                f'crisk={getattr(cfg_after, "capture_risk", 0.0):.2f}')
    except Exception:
        return ''
