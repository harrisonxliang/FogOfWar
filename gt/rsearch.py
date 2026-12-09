"""Python side of the kernel's ft_root_search: every move on one board in one call."""
from __future__ import annotations

import ctypes

import numpy as np

ILLEGAL = -1e299
FLAGS_EXACT, FLAGS_FAST = 0, 15          # 1 TT, 2 PVS, 4 null move, 8 LMR

_lib = None


def _get():
    global _lib
    if _lib is None:
        from bot.cpp_search import _get as get_kernel
        lib = get_kernel()
        f = lib.ft_root_search
        P = ctypes.POINTER
        f.argtypes = [P(ctypes.c_ulonglong), ctypes.c_int, P(ctypes.c_byte), ctypes.c_longlong, ctypes.c_int,
                      ctypes.c_longlong, ctypes.c_int, P(ctypes.c_double), P(ctypes.c_double), P(ctypes.c_longlong)]
        f.restype = ctypes.c_int
        _lib = lib
    return _lib


def encode_moves(moves):
    arr = (ctypes.c_byte * (3 * len(moves)))()
    for i, m in enumerate(moves):
        arr[3 * i], arr[3 * i + 1] = m.from_square, m.to_square
        arr[3 * i + 2] = (m.promotion - 1) if m.promotion else -1
    return arr


def root_search(board, persp, moves, depth, max_nodes=0, flags=FLAGS_FAST, enc=None):
    """Values of each move on `board` (side to move plays it), searched `depth` plies
    after the move, from `persp`'s view; (values, static evals, completed depth, nodes).
    values[i] <= ILLEGAL where the move is not pseudo-legal on this board."""
    from tracker.cpp_tracker import fields_from_board
    lib = _get()
    n = len(moves)
    out, st, nodes = (ctypes.c_double * n)(), (ctypes.c_double * n)(), ctypes.c_longlong(0)
    done = lib.ft_root_search(fields_from_board(board), int(bool(persp)), enc if enc is not None else encode_moves(moves),
                              n, int(depth), int(max_nodes), int(flags), out, st, ctypes.byref(nodes))
    return np.frombuffer(out, dtype=np.float64).copy(), np.frombuffer(st, dtype=np.float64).copy(), done, nodes.value


PRUNE_KEYS = ('lmr_depth', 'lmr_moves', 'lmr_base', 'lmr_div', 'nmp_depth', 'nmp_r', 'nmp_div',
              'fut_depth', 'fut_margin', 'lmp_depth', 'lmp_base', 'qsee')
PRUNE_DEFAULT = dict(lmr_depth=3, lmr_moves=3, lmr_base=0.75, lmr_div=2.25, nmp_depth=3, nmp_r=2, nmp_div=6,
                     fut_depth=1, fut_margin=200, lmp_depth=0, lmp_base=3, qsee=0)


def set_prune(**kw):
    """Set the kernel's pruning dials (unspecified ones take PRUNE_DEFAULT)."""
    lib = _get()
    p = dict(PRUNE_DEFAULT, **kw)
    lib.ft_set_prune.argtypes = [ctypes.POINTER(ctypes.c_double)]
    lib.ft_set_prune((ctypes.c_double * len(PRUNE_KEYS))(*[float(p[k]) for k in PRUNE_KEYS]))
