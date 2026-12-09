"""Python side of the kernel's ft_gtcfr (tracker/cpp/gtcfr.inc): Obscuro-style growing-tree
equilibrium search over our possible boards, one call per decision."""
from __future__ import annotations

import ctypes

import numpy as np

STATS = ('nodes', 'sets', 'expanded_sets', 'iters', 'leaf_evals', 'sims', 'max_ply', 'leaf_search_nodes',
         'illegal_root', 'deepest_set', 'skipped')
_lib = None


def _get():
    global _lib
    if _lib is None:
        from bot.cpp_search import _get as get_kernel
        lib = get_kernel()
        f = lib.ft_gtcfr
        P = ctypes.POINTER
        D = P(ctypes.c_double)
        f.argtypes = [P(ctypes.c_ulonglong), D, ctypes.c_longlong, ctypes.c_int, P(ctypes.c_byte), ctypes.c_longlong,
                      D, D, D, D, D, D, P(ctypes.c_longlong), D]
        f.restype = ctypes.c_int
        _lib = lib
    return _lib


def gtcfr(boards, weights, side, moves, root_fixed=None, seconds=2.0, node_cap=2_000_000, leaf_depth=1,
          flags=15, explore=0.25, full_plies=0, perfect=False, seed=0, min_iters=50, leaf_nodes=0, hist_level=True):
    """boards: FowBoards with us (side) to move; weights: chance weight per board; moves: root
    moves. root_fixed: {uci: value} for moves whose value is fixed (e.g. repetition draws).
    Returns dict: sigma, q (average strategies), qbr (their best response), leaf (initial
    depth-`leaf_depth` value), each {uci: float}, plus 'stats' and 'board' (boards x moves:
    value against their best response per board, NaN where the move is illegal)."""
    from tracker.cpp_tracker import fields_from_board
    from gt.rsearch import encode_moves
    lib = _get()
    n, m = len(boards), len(moves)
    fields = (ctypes.c_ulonglong * (11 * n))()
    for i, b in enumerate(boards):
        f = fields_from_board(b)
        for j in range(11):
            fields[11 * i + j] = f[j]
    w = (ctypes.c_double * n)(*[float(x) for x in weights])
    fixed = (ctypes.c_double * m)(*[float((root_fixed or {}).get(mv.uci(), np.nan)) for mv in moves])
    params = (ctypes.c_double * 11)(seconds, node_cap, leaf_depth, flags, explore, full_plies, int(perfect), seed,
                                    min_iters, leaf_nodes, int(hist_level))
    sig, q, qbr, lf = [(ctypes.c_double * m)() for _ in range(4)]
    stats = (ctypes.c_longlong * 11)()
    per = (ctypes.c_double * (m * n))()
    lib.ft_gtcfr(fields, w, n, int(bool(side)), encode_moves(moves), m, fixed, params, sig, q, qbr, lf, stats, per)
    u = [mv.uci() for mv in moves]
    return {'sigma': dict(zip(u, sig)), 'q': dict(zip(u, q)), 'qbr': dict(zip(u, qbr)), 'leaf': dict(zip(u, lf)),
            'stats': dict(zip(STATS, stats)),
            'board': np.frombuffer(per, dtype=np.float64).reshape(m, n).T.copy()}     # boards x moves
