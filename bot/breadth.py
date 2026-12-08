"""Breadth pass: the 1-ply-visible material picture over the FULL scored world
set, as a control variate for the planner's 16-32-world deep sample (Dec 3).

Why: arena v9 forensics. 6jt1yjsi ply 12 — Nxd5 grabs a pawn that a HIDDEN c6
pawn defends in most of the belief mass; with sampling seed 2 the same bot ranks
Nxd5 FIRST (+207), with seeds 1 and 3 it ranks it 21st-23rd. rlkq4lbn ply 49 —
Qd8f6 into a hidden Rf1 present in 18% of the mass but in none of the sampled
worlds. The K-world sample is the variance leak; the king veto already runs
over the full set, material did not.

Estimator (per candidate move a, world weights p over the scored set W, deep
sample S with aggregation weights q):
    V_hat(a) = sum_S q(w) V_deep(w, a)  +  [ sum_W p(w) B(w, a) - sum_S q(w) B(w, a) ]
where B(w, a) = kernel quiescence value of w after a (captures/exchanges/king
captures resolved, opponent to move). The bracket is the sample's material bias;
subtracting it leaves the deep-search information. B over 1536 worlds x 35
moves is one C++ call (ft_qsearch_batch, ~5 us per pair).

Fail-open: any failure -> no correction (the planner is unchanged).
"""
from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

ILLEGAL = -1e300
_LIB = None
_TRIED = False
# Running cost estimate (seconds per world x move pair), used by the planner to
# size the full-set pass to a fraction of the move budget. Starts at the dev-box
# figure and tracks the machine it runs on (the arena box is 2-3x slower).
_SEC_PER_PAIR = 100e-6   # arena measured 58-238 us/pair (dev box 30-45)


def sec_per_pair() -> float:
    return _SEC_PER_PAIR


def _note_cost(seconds: float, pairs: int) -> None:
    global _SEC_PER_PAIR
    if pairs >= 300 and seconds > 0:
        obs = min(500e-6, max(10e-6, seconds / pairs))
        _SEC_PER_PAIR = 0.5 * _SEC_PER_PAIR + 0.5 * obs


def _lib():
    global _LIB, _TRIED
    if _LIB is not None or _TRIED:
        return _LIB
    _TRIED = True
    try:
        from tracker.cpp_tracker import load
        lib = load()
        if lib is None or not hasattr(lib, 'ft_qsearch_batch'):
            return None
        lib.ft_qsearch_batch.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.c_longlong,
            ctypes.POINTER(ctypes.c_int8), ctypes.c_longlong, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double)]
        lib.ft_qsearch_batch.restype = None
        _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


def available() -> bool:
    return _lib() is not None


def pack_worlds(boards):
    """n x 11 u64 buffer in the kernel's to_fields layout."""
    from tracker.cpp_tracker import fields_from_board
    n = len(boards)
    buf = (ctypes.c_uint64 * (11 * n))()
    for i, board in enumerate(boards):
        buf[11 * i:11 * i + 11] = fields_from_board(board)[:]
    return buf


def pack_moves(moves):
    buf = (ctypes.c_int8 * (3 * len(moves)))()
    for i, mv in enumerate(moves):
        buf[3 * i] = mv.from_square
        buf[3 * i + 1] = mv.to_square
        buf[3 * i + 2] = (mv.promotion - 1) if mv.promotion else -1
    return buf


def qsearch_matrix(worlds_buf, n_worlds, moves_buf, n_moves, side):
    """n_moves x n_worlds kernel quiescence values (ILLEGAL where not legal)."""
    lib = _lib()
    out = np.empty(n_moves * n_worlds, dtype=np.float64)
    lib.ft_qsearch_batch(worlds_buf, n_worlds, moves_buf, n_moves, int(bool(side)),
                         out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    return out.reshape(n_moves, n_worlds)


TERMINAL = 40_000.0  # qsearch value at or above this = we capture the king in that world


def clip_breadth(matrix, win_cap=0.0, terminal_value=0.0):
    """Dec 8 (poisoned-capture autopsy): clip B exactly like decide.aggregate
    clips V. B_full is a mean over the top-512 scored worlds; worlds where a
    capture takes the king contribute +100k, so 40 mate worlds at 5% mass
    lifted B_full by +5000 cp and breadth_correct added that to EVERY sampled
    column of the capture (5vmxa8kd f6f1: +4018..+5729 in 15 attacker worlds
    where Stockfish said -830..-980). win_cap / terminal_value bound the
    sampled values but did not reach this term. King-loss values stay raw."""
    v = np.asarray(matrix, dtype=np.float64)
    if win_cap and win_cap > 0:
        v = np.minimum(v, win_cap)
    if terminal_value and terminal_value > 0:
        v = np.where(np.asarray(matrix) >= TERMINAL, terminal_value, v)
    return v


def weighted_breadth(matrix, weights, win_cap=0.0, terminal_value=0.0):
    """Per-move weighted mean of B over the worlds where the move is legal
    (weights renormalised per move). NaN for moves legal nowhere."""
    legal = matrix > ILLEGAL / 2
    w = np.asarray(weights, dtype=np.float64)[None, :] * legal
    tot = w.sum(axis=1)
    vals = np.where(legal, clip_breadth(matrix, win_cap, terminal_value), 0.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        b = (vals * w).sum(axis=1) / tot
    b[tot <= 0] = np.nan
    return b


class BreadthPass:
    """One per plan_move call: B_full over the scored set computed once, then
    B_sample for each round's picked worlds on demand."""

    def __init__(self, worlds, log_weights, moves, side, max_worlds=1536,
                 win_cap=0.0, terminal_value=0.0, epsilon=0.0):
        self.ok = False
        self.win_cap, self.terminal_value = win_cap, terminal_value
        self.n_full = 0
        self.seconds = 0.0
        if not available() or not moves or not worlds:
            return
        import time
        t0 = time.perf_counter()
        n = len(worlds)
        if log_weights is not None:
            lw = np.asarray(log_weights, dtype=np.float64)
            p = np.exp(lw - lw.max())
            p /= p.sum()
            if epsilon and epsilon > 0:
                # Dec 8: B_full under the SAME epsilon-mixed measure the K-sample
                # is drawn from (B_sample uses agg_weights = that measure
                # restricted to the sample). Pure softmax here vs mixed there
                # made (B_full - B_sample) a weight-mismatch term: on a 6-world
                # set with 3 king-capture worlds it was (0.25-0.31) x 100k cp.
                p = (1.0 - epsilon) * p + epsilon / n
        else:
            p = np.full(n, 1.0 / n)
        if n > max_worlds:
            # Keep the heaviest worlds (they carry the mass that matters) and
            # renormalise. Deterministic: no new sampling noise.
            keep = np.argsort(-p)[:max_worlds]
            boards = [worlds[int(i)] for i in keep]
            p = p[keep] / p[keep].sum()
        else:
            boards = list(worlds)
        self.moves = list(moves)
        self.side = side
        self.moves_buf = pack_moves(self.moves)
        self.index = {mv.uci(): i for i, mv in enumerate(self.moves)}
        matrix = qsearch_matrix(pack_worlds(boards), len(boards), self.moves_buf,
                                len(self.moves), side)
        self.b_full = weighted_breadth(matrix, p, self.win_cap, self.terminal_value)
        self.n_full = len(boards)
        self.seconds = time.perf_counter() - t0
        _note_cost(self.seconds, len(boards) * len(self.moves))
        self.ok = True

    def correction(self, candidates, picked, agg_weights):
        """b_full - b_sample for each candidate (0 where undefined)."""
        if not self.ok:
            return np.zeros(len(candidates))
        import time
        t0 = time.perf_counter()
        rows = [self.index.get(mv.uci()) for mv in candidates]
        if any(r is None for r in rows):
            return np.zeros(len(candidates))
        sub_moves = pack_moves(candidates)
        matrix = qsearch_matrix(pack_worlds(picked), len(picked), sub_moves,
                                len(candidates), self.side)
        b_sample = weighted_breadth(matrix, agg_weights, self.win_cap, self.terminal_value)
        corr = self.b_full[rows] - b_sample
        corr = np.where(np.isfinite(corr), corr, 0.0)
        self.seconds += time.perf_counter() - t0
        return corr
