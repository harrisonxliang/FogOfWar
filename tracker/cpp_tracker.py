"""ctypes wrapper for the compiled tracker core (tracker/cpp/fowtrack.cpp).

Same interface as tracker.ExactTracker (update / legal_moves / record_move /
worlds / danger / danger_index / size / stats / exact / world_keys), so the
bot and the test harnesses can swap implementations with one flag.

S lives in C++. worlds() returns a lazy sequence: a python-chess FowBoard is
built only for the indices the planner actually touches (~8 per turn).
Recovery policy matches the Python tracker: if S empties, replay the history
inside C++ with a beam (bounded time); if that fails, re-anchor on the stub's
single last-seen world, retrying the full rebuild at most every 8 updates.

`load()` returns None when the library is missing, so callers can fall back
to the pure-Python ExactTracker.
"""
from __future__ import annotations

from collections.abc import Sequence
import ctypes
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess

from referee import FowBoard
from uniform_random import ObservationTracker

LIB_DIR = Path(__file__).resolve().parent / 'cpp'
LIB_NAME = 'fowtrack.dll' if os.name == 'nt' else 'libfowtrack.so'
_U64x11 = ctypes.c_ulonglong * 11
_I64x3 = ctypes.c_longlong * 3
_LIB = None


def load():
    """The compiled library, or None if it isn't built."""
    global _LIB
    if _LIB is not None:
        return _LIB
    # FOW_DLL lets an A/B harness load an alternate build (e.g. an old binary)
    # for one process without touching the committed library.
    override = os.environ.get('FOW_DLL')
    path = Path(override) if override else LIB_DIR / LIB_NAME
    if not path.exists():
        return None
    lib = ctypes.CDLL(str(path))
    vp, ll, dbl, ci = ctypes.c_void_p, ctypes.c_longlong, ctypes.c_double, ctypes.c_int
    lib.ft_new.restype = vp
    lib.ft_new.argtypes = [ci, ctypes.c_ulonglong]
    lib.ft_free.argtypes = [vp]
    lib.ft_set_cap.argtypes = [vp, ll]
    lib.ft_update.restype = ll
    lib.ft_update.argtypes = [vp, ctypes.c_char_p, dbl]
    lib.ft_record_move.restype = ll
    lib.ft_record_move.argtypes = [vp, ci, ci, ci]
    lib.ft_size.restype = ll
    lib.ft_size.argtypes = [vp]
    lib.ft_world.argtypes = [vp, ll, ctypes.POINTER(ctypes.c_ulonglong)]
    lib.ft_dump.restype = ll
    lib.ft_dump.argtypes = [vp, ctypes.POINTER(ctypes.c_ulonglong), ll]
    lib.ft_danger_index.restype = ll
    lib.ft_danger_index.argtypes = [vp]
    lib.ft_rebuild.restype = ll
    lib.ft_rebuild.argtypes = [vp, dbl, ll]
    lib.ft_set_single.argtypes = [vp, ctypes.POINTER(ctypes.c_ulonglong)]
    lib.ft_stats.argtypes = [vp, ctypes.POINTER(ctypes.c_longlong)]
    if hasattr(lib, 'ft_set_prior'):  # older builds lack it: capping stays uniform
        lib.ft_set_prior.argtypes = [vp, ctypes.POINTER(ctypes.c_double), dbl]
    if hasattr(lib, 'ft_score'):
        lib.ft_score.restype = ll
        lib.ft_score.argtypes = [vp, ctypes.POINTER(ctypes.c_double), ctypes.c_ulonglong,
                                 ctypes.POINTER(ctypes.c_double)]
    if hasattr(lib, 'ft_set_cut'):
        lib.ft_set_cut.argtypes = [vp, ll, dbl, dbl, dbl]
    for name in ('ft_set_bnb', 'ft_set_park_merge', 'ft_set_backlog', 'ft_set_weight_mode'):
        if hasattr(lib, name):
            getattr(lib, name).argtypes = [vp, ll]
    if hasattr(lib, 'ft_set_park'):
        lib.ft_set_park.argtypes = [vp, ll]
        lib.ft_park_stats.argtypes = [vp, ctypes.POINTER(ctypes.c_longlong)]
    _LIB = lib
    return lib


NO_EP = (1 << 64) - 1


def board_from_fields(f) -> FowBoard:
    board = FowBoard(None)
    board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings = \
        (int(x) for x in f[:6])
    board.occupied_co[chess.WHITE] = int(f[6])
    board.occupied_co[chess.BLACK] = int(f[7])
    board.occupied = int(f[6]) | int(f[7])
    board.promoted = 0
    board.castling_rights = int(f[8])
    board.ep_square = None if int(f[9]) == NO_EP else int(f[9])
    board.turn = bool(f[10])
    return board


def fields_from_board(board) -> _U64x11:
    return _U64x11(board.pawns, board.knights, board.bishops, board.rooks, board.queens,
                   board.kings, board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK],
                   board.castling_rights,
                   NO_EP if board.ep_square is None else board.ep_square, int(board.turn))


def key_from_fields(f):
    """Same tuple as tracker.world_key(board)."""
    return (int(f[0]), int(f[1]), int(f[2]), int(f[3]), int(f[4]), int(f[5]), int(f[6]),
            int(f[8]), None if int(f[9]) == NO_EP else int(f[9]), bool(f[10]))


class LazyWorlds(Sequence):
    """Read-only view of S; boards are materialized on first access."""

    def __init__(self, tracker, first=None):
        self._t = tracker
        self._n = tracker.size()
        self._first = first  # index swapped into position 0 (danger world)
        self._cache = {}

    @property
    def tracker(self):
        return self._t

    @property
    def danger_raw(self):
        """Raw tracker index of the world shown at position 0."""
        return self._first if self._first else 0

    def lazy_index(self, raw: int) -> int:
        """Position in this view of raw tracker index `raw`."""
        if self._first:
            if raw == self._first:
                return 0
            if raw == 0:
                return self._first
        return raw

    def __len__(self):
        return self._n

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(self._n))]
        if i < 0:
            i += self._n
        if not 0 <= i < self._n:
            raise IndexError(i)
        real = i
        if self._first:
            if i == 0:
                real = self._first
            elif i == self._first:
                real = 0
        if real not in self._cache:
            self._cache[real] = board_from_fields(self._t._fields(real))
        return self._cache[real]


class CppTracker:
    def __init__(self, side: bool, cap: int = 5_000, seed: int = 0,
                 time_budget: float | None = None, rebuild_beam: int = 20_000,
                 park: int = 0):
        self.lib = load()
        if self.lib is None:
            raise RuntimeError(f'{LIB_NAME} not built (python tracker/cpp/build.py)')
        self.side = side
        self.cap = cap
        self.time_budget = time_budget
        self.rebuild_beam = rebuild_beam
        self.handle = self.lib.ft_new(1 if side else 0, seed)
        self.lib.ft_set_cap(self.handle, cap or 0)
        # Parked worlds: the cap's discards survive in a side tier and rejoin S
        # when they catch up and S has room (0 = off; needs a library with ft_set_park).
        self.park = int(park) if hasattr(self.lib, 'ft_set_park') else 0
        if self.park:
            self.lib.ft_set_park(self.handle, self.park)
        self.obs = ObservationTracker(side)
        self.current = None
        self.history_obs = []
        self.stats = {'updates': 0, 'capped': 0, 'truncated': 0, 'emptied': 0,
                      'rebuilt': 0, 'fallback': 0, 'sizes': [], 'times': []}
        self._turn_now = chess.WHITE
        self._expect_expand = False
        self._danger = None
        self._last_failed_rebuild = None

    def __del__(self):
        try:
            self.lib.ft_free(self.handle)
        except Exception:
            pass

    # ------------------------------------------------------------ protocol
    def update(self, obs: str) -> None:
        started = time.perf_counter()
        self.obs.observe(obs)
        self.history_obs.append(obs)
        if self._expect_expand:
            self._turn_now = self.side
        budget = self.time_budget if self.time_budget is not None else 0.0
        n = self.lib.ft_update(self.handle, obs.encode('ascii'), budget)
        self._expect_expand = True
        self.current = obs
        if n <= 0:
            self.stats['emptied'] += 1
            self._recover()
        self._sync_stats()
        self._danger = None
        self.stats['updates'] += 1
        self.stats['sizes'].append(self.size())
        self.stats['times'].append(time.perf_counter() - started)

    def set_enum_knobs(self, bnb: int = 0, park_merge: int = 0, backlog: int = 0,
                       weight_mode: int = 0, weight_lambda: float = 0.0) -> bool:
        """Dec 8 enumeration knobs (tracker/cpp: ft_set_bnb, ft_set_park_merge,
        ft_set_backlog, ft_set_weight_mode, ft_set_cut); False (no-op) when the
        loaded library predates them."""
        if not hasattr(self.lib, 'ft_set_backlog'):
            return False
        self.lib.ft_set_bnb(self.handle, int(bnb))
        self.lib.ft_set_park_merge(self.handle, int(park_merge))
        self.lib.ft_set_backlog(self.handle, int(backlog))
        self.lib.ft_set_weight_mode(self.handle, int(weight_mode))
        self.lib.ft_set_cut(self.handle, 0, 1.0, 0.0, float(weight_lambda))
        return True

    def park_stats(self):
        """(groups parked, groups merged, groups dropped, worlds recovered,
        groups waiting, size of the oldest waiting group); zeros if unsupported."""
        if not self.park:
            return (0, 0, 0, 0, 0, 0)
        raw = (ctypes.c_longlong * 6)()
        self.lib.ft_park_stats(self.handle, raw)
        return tuple(int(x) for x in raw)

    def set_prior(self, log_probs, keep_top: float = 0.7) -> bool:
        """Belief prior for the NEXT update() only: (64, 7) log-probs per
        original square (col 0 = no enemy piece, 1..6 = enemy P..K). When S
        overflows the cap, the C++ core keeps the top keep_top*cap worlds by
        this score plus a uniform sample of the rest, instead of a uniform
        cut, and a time-truncated expansion reaches likely parents first.
        Returns False (no-op) when the loaded library predates the hook."""
        if not hasattr(self.lib, 'ft_set_prior'):
            return False
        import numpy as np
        table = np.ascontiguousarray(log_probs, dtype=np.float64).reshape(64 * 7)
        self.lib.ft_set_prior(self.handle,
                              table.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                              float(keep_top))
        return True

    def legal_moves(self):
        return self.obs.legal_moves()

    def record_move(self, move) -> None:
        self.obs.record_move(move)
        promo = move.promotion - 1 if move.promotion else -1
        self.lib.ft_record_move(self.handle, move.from_square, move.to_square, promo)
        self._expect_expand = False
        self._turn_now = not self.side
        self._danger = None

    def worlds(self):
        return LazyWorlds(self, first=self.danger_index())

    def score_all(self, log_probs, unseen_squares):
        """Capmark log-score of every world in S, in S order (same values as
        CapmarkWeighter.score_fields(dump_fields()) up to float summation
        order), or None when the loaded library lacks ft_score."""
        if not hasattr(self.lib, 'ft_score'):
            return None
        import numpy as np
        table = np.ascontiguousarray(log_probs, dtype=np.float64).reshape(64 * 7)
        mask = 0
        for sq in unseen_squares:
            mask |= 1 << int(sq)
        n = self.size()
        out = np.empty(max(n, 1), dtype=np.float64)
        got = self.lib.ft_score(self.handle, table.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                                mask, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        return out[:int(got)]

    def dump_fields(self):
        """All worlds as an (n, 11) uint64 array in the kernel's field layout
        (pawns, knights, bishops, rooks, queens, kings, occ_w, occ_b, castling,
        ep, turn). One bulk copy; ~9 MB at the 100k cap."""
        import numpy as np
        n = self.size()
        buf = np.empty((max(n, 1), 11), dtype=np.uint64)
        if n:
            got = self.lib.ft_dump(self.handle, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_ulonglong)), n)
            n = int(got)
        return buf[:n]

    def danger_index(self):
        if self._danger is None:
            index = self.lib.ft_danger_index(self.handle)
            self._danger = (index if index >= 0 else None,)
        return self._danger[0]

    def danger(self) -> bool:
        return self.danger_index() is not None

    def size(self) -> int:
        return self.lib.ft_size(self.handle)

    @property
    def exact(self) -> bool:
        s = self.stats
        return not (s['capped'] or s['truncated'] or s['rebuilt'] or s['fallback'])

    def world_keys(self):
        n = self.size()
        buf = (ctypes.c_ulonglong * (11 * n))()
        self.lib.ft_dump(self.handle, buf, n)
        flat = list(buf)
        return {key_from_fields(flat[11 * i:11 * i + 11]) for i in range(n)}

    # ------------------------------------------------------------ internals
    def _fields(self, i):
        out = _U64x11()
        self.lib.ft_world(self.handle, i, out)
        return out

    def _sync_stats(self):
        raw = _I64x3()
        self.lib.ft_stats(self.handle, raw)
        self.stats['capped'], self.stats['truncated'] = raw[0], raw[1]
        self.stats['candidates'] = raw[2]

    def _recover(self):
        recent_failure = self._last_failed_rebuild is not None and \
            self.stats['updates'] - self._last_failed_rebuild < 8
        if not recent_failure:
            self.stats['rebuilt'] += 1
            budget = 2.0 * (self.time_budget or 1.0)
            if self.lib.ft_rebuild(self.handle, budget, self.rebuild_beam) > 0:
                self._last_failed_rebuild = None
                return
            self._last_failed_rebuild = self.stats['updates']
        self.stats['fallback'] += 1
        from bot.stub_tracker import StubTracker
        stub = StubTracker(self.side)
        for obs in self.history_obs:
            stub.update(obs)
        board = stub.worlds()[0]
        board.turn = self._turn_now
        board.ep_square = None
        self.lib.ft_set_single(self.handle, fields_from_board(board))
