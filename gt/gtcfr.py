"""Python side of the kernel's ft_gtcfr (tracker/cpp/gtcfr.inc): Obscuro-style growing-tree
equilibrium search over our possible boards, one call per decision."""
from __future__ import annotations

import ctypes

import numpy as np

STATS = ('nodes', 'sets', 'expanded_sets', 'iters', 'leaf_evals', 'sims', 'max_ply', 'leaf_search_nodes',
         'illegal_root', 'deepest_set', 'skipped', 'sf_calls', 'sf_fallback', 'sf_ok', 'opp_sets', 'opp_sets_merged',
         'mm_iters', 'gadget_mode', 'unsafe_boards', 'reused', 'reused_roots')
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
                      D, D, D, D, D, D, P(ctypes.c_longlong), D, D]
        f.restype = ctypes.c_int
        _lib = lib
    return _lib


def gtcfr(boards, weights, side, moves, root_fixed=None, seconds=2.0, node_cap=2_000_000, leaf_depth=1,
          flags=15, explore=0.25, full_plies=0, perfect=False, seed=0, min_iters=50, leaf_nodes=0, hist_level=True,
          leaf='kernel', sf_depth=1, sf_scale=300.0, cfr_share=0.2, final_frac=0.0, last_iterate=False,
          threads=False, diag_extra=None, explore_mode=0, opp_sets=False, keep=False, gadget=False, alt=None, v_prev=0.0,
          reuse=None):
    """boards: FowBoards with us (side) to move; weights: chance weight per board; moves: root
    moves. root_fixed: {uci: value} for moves whose value is fixed (e.g. repetition draws).
    Returns dict: sigma, q (average strategies), qbr (their best response), leaf (initial
    depth-`leaf_depth` value), each {uci: float}, plus 'stats' and 'board' (boards x moves:
    value against their best response per board, NaN where the move is illegal).
    leaf='sf': children valued by one Stockfish depth-`sf_depth` MultiPV call per expansion
    (start the engine once with sf_start), win prob sigmoid(cp / sf_scale)."""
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
    params = (ctypes.c_double * 24)(seconds, node_cap, leaf_depth, flags, explore, full_plies, int(perfect), seed,
                                    min_iters, leaf_nodes, int(hist_level), 1 if leaf == 'sf' else 0, sf_depth,
                                    sf_scale, cfr_share, final_frac, int(last_iterate), int(threads),
                                    float(diag_extra or 0.0), int(explore_mode),
                                    int(opp_sets), int(keep), int(gadget),      # gadget 2 = Maxmargin throughout
                                    1 if reuse is not None else 0)
    if reuse is not None:                     # old-tree node per board (-1 = fresh), from carry()
        ru = np.asarray(reuse, np.int64)
        lib.ft_gtcfr_set_reuse.argtypes = [ctypes.POINTER(ctypes.c_longlong), ctypes.c_longlong]
        lib.ft_gtcfr_set_reuse(ru.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)), len(ru))
    if gadget:
        a = np.full(len(boards), np.nan) if alt is None else np.asarray(alt, np.float64)
        lib.ft_gtcfr_set_alt.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_longlong, ctypes.c_double]
        lib.ft_gtcfr_set_alt(a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(a), float(v_prev))
    sig, q, qbr, lf = [(ctypes.c_double * m)() for _ in range(4)]
    stats = (ctypes.c_longlong * len(STATS))()
    per = (ctypes.c_double * (m * n))()
    extra = (ctypes.c_double * (m * n + 4 * m))() if diag_extra is not None else None
    lib.ft_gtcfr(fields, w, n, int(bool(side)), encode_moves(moves), m, fixed, params, sig, q, qbr, lf, stats, per, extra)
    u = [mv.uci() for mv in moves]
    return {'sigma': dict(zip(u, sig)), 'q': dict(zip(u, q)), 'qbr': dict(zip(u, qbr)), 'leaf': dict(zip(u, lf)),
            'stats': dict(zip(STATS, stats)),
            'board': np.frombuffer(per, dtype=np.float64).reshape(m, n).T.copy(),     # boards x moves
            **({} if extra is None else _diag(extra, m, n))}


def _diag(extra, m, n):
    x = np.frombuffer(extra, dtype=np.float64)
    return {'board_before': x[:m * n].reshape(m, n).T.copy(),
            'gap_before': x[m * n:m * n + m] - x[m * n + m:m * n + 2 * m],
            'gap_after': x[m * n + 2 * m:m * n + 3 * m] - x[m * n + 3 * m:m * n + 4 * m]}


def sf_start(path=None, hash_mb=16):
    """Start the Stockfish leaf-evaluator process (once per bot). True if it answered."""
    from pathlib import Path
    lib = _get()
    lib.ft_sf_start.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.ft_sf_start.restype = ctypes.c_int
    path = path or str(Path(__file__).resolve().parent.parent / 'third_party/stockfish/linux/stockfish')
    return bool(lib.ft_sf_start(str(path).encode(), int(hash_mb)))


def world_fen(board):
    """FEN the kernel builds for a board (tests)."""
    from tracker.cpp_tracker import fields_from_board
    lib = _get()
    lib.ft_world_fen.argtypes = [ctypes.POINTER(ctypes.c_ulonglong), ctypes.c_char_p, ctypes.c_int]
    f = (ctypes.c_ulonglong * 11)(*fields_from_board(board))
    buf = ctypes.create_string_buffer(128)
    lib.ft_world_fen(f, buf, 128)
    return buf.value.decode()


def carry(move_index, cap=400_000):
    """Stage B: after playing root move `move_index` of the last tree kept with keep=True,
    the boards after each of their replies with mass = board chance x their strategy's
    probability (uniform where their node was never expanded). Returns (root index array,
    mass array summing to 1, fields (n, 11) uint64, value of each board in the old tree under
    the played strategies (our win probability; NaN where their node was never expanded)),
    or None without a kept tree."""
    lib = _get()
    if not hasattr(lib, '_carry_ready'):
        lib.ft_gtcfr_carry.restype = ctypes.c_longlong
        lib.ft_gtcfr_carry.argtypes = [ctypes.c_longlong, ctypes.c_longlong, ctypes.POINTER(ctypes.c_longlong),
                                       ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_ulonglong),
                                       ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_longlong)]
        lib._carry_ready = True
    root = np.empty(cap, np.int64); mass = np.empty(cap, np.float64); fields = np.empty((cap, 11), np.uint64)
    val = np.empty(cap, np.float64); node = np.empty(cap, np.int64)
    n = lib.ft_gtcfr_carry(int(move_index), cap, root.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
                           mass.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                           fields.ctypes.data_as(ctypes.POINTER(ctypes.c_ulonglong)),
                           val.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                           node.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)))
    if n < 0:
        return None
    return root[:n].copy(), mass[:n].copy(), fields[:n].copy(), val[:n].copy(), node[:n].copy()
