"""ctypes wrapper for the C++ search kernel (tracker/cpp/fowtrack.cpp, the
'search kernel (P3)' section built on Christine's verified movegen).

cpp_search(board, side, depth) -> centipawn score from `side`'s perspective,
alpha-beta + FoW quiescence (no stand-pat while the mover's king is attacked,
which is what sees raid/trap lines). Differential-tested in
bot/test_cpp_search.py: ft_eval == material_eval(fog=True), and
ft_search(use_qsearch=0) == pure Python minimax at depths 1-2.

Fail-open: available() is False when the DLL is missing or predates the
kernel (old build), and callers fall back to the Python paths — the arena
build compiling an older fowtrack.cpp can never crash the bot.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tracker.cpp_tracker import fields_from_board, load

_lib = None
_checked = False


def _get():
    global _lib, _checked
    if _checked:
        return _lib
    _checked = True
    lib = load()
    if lib is None or not hasattr(lib, 'ft_search'):
        _lib = None
        return None
    ptr = ctypes.POINTER(ctypes.c_ulonglong)
    lib.ft_eval.restype = ctypes.c_double
    lib.ft_eval.argtypes = [ptr, ctypes.c_int, ctypes.c_int]
    if hasattr(lib, 'ft_set_endgame'):
        lib.ft_set_endgame.argtypes = [ctypes.c_int]
        lib.ft_set_endgame.restype = None
    if hasattr(lib, 'ft_set_piece_exposure'):
        lib.ft_set_piece_exposure.argtypes = [ctypes.c_double]
        lib.ft_set_piece_exposure.restype = None
    if hasattr(lib, 'ft_set_invisible_attack'):
        lib.ft_set_invisible_attack.argtypes = [ctypes.c_double]
        lib.ft_set_invisible_attack.restype = None
    if hasattr(lib, 'ft_set_kq_exposure'):
        lib.ft_set_kq_exposure.argtypes = [ctypes.c_double]
        lib.ft_set_kq_exposure.restype = None
    if hasattr(lib, 'ft_set_delta'):
        lib.ft_set_delta.argtypes = [ctypes.c_int]
        lib.ft_set_delta.restype = None
    lib.ft_search.restype = ctypes.c_double
    lib.ft_search.argtypes = [ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                              ctypes.POINTER(ctypes.c_longlong)]
    _lib = lib
    return lib


def available() -> bool:
    return _get() is not None


def cpp_eval(board, side, fog=True) -> float:
    lib = _get()
    fields = fields_from_board(board)
    return lib.ft_eval(fields, int(bool(side)), int(bool(fog)))


def cpp_search(board, side, depth, qsearch=True, nodes=None) -> float:
    lib = _get()
    fields = fields_from_board(board)
    out = ctypes.c_longlong(0)
    value = lib.ft_search(fields, int(bool(side)), int(depth), int(bool(qsearch)),
                          ctypes.byref(out))
    if nodes is not None:
        nodes.append(out.value)
    return value


def get_searcher():
    """searcher(board, side, depth) -> score, or None when the DLL lacks the
    kernel. The planner treats None as 'use the Python paths'."""
    if not available():
        return None
    return lambda board, side, depth: cpp_search(board, side, depth)
