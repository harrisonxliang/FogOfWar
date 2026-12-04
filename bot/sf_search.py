"""Stockfish-backed per-world value for the planner (Dec 3).

Why: the 31k-replay scan shows the gap to the top teams is CONVERSION, not
opening tactics — we win the first piece in 67% of our v4+ games (top-tier)
but convert only 50% of those to wins (top teams: 75-85%), and our median
win is 47 plies vs their 85. The handcrafted eval + depth-3..7 search throws
away won middlegames and endgames; an NNUE engine at depth 8-14 does not.

Contract: searcher(board, side, depth) -> centipawns for `side`, identical to
bot.cpp_search.cpp_search. `board` is a full-information world AFTER our move
(opponent to move).

Guard order (boardeval/NOTES.md §1), per call:
  1. terminal_score first — a decided or king-hanging state never reaches the
     engine (those are also chess-ILLEGAL positions: the side not to move in
     check).
  2. A plain chess.Board copy with cleaned castling/ep rights; if its status
     is anything but VALID (FoW produces impossible checks), fall back to the
     C++ kernel for that call.
  3. Engine analyse with a node budget mapped from the planner's depth
     (predictable wall time) plus a depth cap.
  4. Any engine failure -> C++ kernel for that call; a dead engine flips the
     whole searcher to the kernel for the rest of the game. Fail-open: the bot
     never loses a game because Stockfish misbehaved.

Score mapping: cp as-is; mate-in-n for `side` -> +(70000 - 500 n), against ->
-(70000 - 500 n), i.e. at or beyond LOSS_SCORE (-50k) so choose()'s king-loss
veto treats a forced mate like a king capture (method A is clairvoyant: a
forced mate vs a clairvoyant opponent IS a lost king).

Per-turn memo: the widening rounds re-score the same (world, move) pairs at
growing k and m (top-k sampling is nested) — cache by (fen, limit) and clear
at new_turn().
"""
from __future__ import annotations

import atexit
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess
import chess.engine   # module level: a function-local import would shadow `chess`

from boardeval.evaluator import fog_terms, terminal_score

ROOT = Path(__file__).resolve().parent.parent
DEBUG = bool(os.environ.get('FOW_SF_DEBUG'))   # per-call trace to stderr
MATE_BASE = 70_000.0
MATE_STEP = 500.0
MATE_FLOOR = 50_500.0           # never below |LOSS_SCORE| so the veto still fires
CP_CLIP = 30_000.0              # a cp score can never masquerade as a king loss

# Where the binary may live: arena ZIP root first (arena/make_submission.py
# stages it at stockfish/stockfish), then the dev tree, then PATH.
CANDIDATES = (
    'stockfish/stockfish', 'stockfish/stockfish.exe',
    'third_party/stockfish/linux/stockfish',
    'third_party/stockfish/win/stockfish.exe',
)


def find_stockfish(explicit: str | None = None) -> str | None:
    if explicit and explicit not in ('auto', 'off'):
        p = Path(explicit)
        return str(p.resolve()) if p.exists() else None
    windows = os.name == 'nt'
    for rel in CANDIDATES:
        if rel.endswith('.exe') != windows:
            continue  # never hand a Linux ELF to Windows or vice versa
        p = ROOT / rel
        if p.exists() and p.is_file():
            return str(p.resolve())
    found = shutil.which('stockfish')
    return found


def _limit_for(depth: int, nodes_table, depth_cap: int, factor: float = 1.0):
    if depth <= 3:
        n = nodes_table[0]
    elif depth <= 5:
        n = nodes_table[1]
    elif depth <= 6:
        n = nodes_table[2]
    else:
        n = nodes_table[3]
    n = max(500, int(n * factor))
    return chess.engine.Limit(nodes=int(n), depth=int(depth_cap)), int(n)


class SFSearcher:
    """Callable searcher(board, side, depth). See module docstring."""

    def __init__(self, path: str, fallback, threads: int = 1, hash_mb: int = 32,
                 nodes_table=(6000, 20000, 40000, 80000), depth_cap: int = 14,
                 log=None, fog: float = 1.0, target_ms: float = 3.5):
        self.path = path
        # Adaptive node budget (Dec 3, arena stderr bhfup82p): the arena box ran
        # 4000-node calls in 7.9 ms (3 ms here), so only round 1 completed. Track
        # engine nodes/s and scale every budget so a depth-3 call takes ~target_ms
        # of wall time on whatever box we are on (floor 25% of the table).
        self.target_s = float(target_ms) / 1000.0
        self.nps = None
        self.fog = float(fog)                # scale on evaluator.fog_terms
        self.fallback = fallback            # cpp searcher or None
        self.nodes_table = tuple(nodes_table)
        self.depth_cap = depth_cap
        self.log = log or (lambda msg: print(msg, file=sys.stderr, flush=True))
        self.dead = False
        self.calls = 0
        self.hits = 0
        self.fallbacks = 0
        self.seconds = 0.0
        self.cache: dict = {}
        t0 = time.perf_counter()
        self.engine = chess.engine.SimpleEngine.popen_uci(path, timeout=20)
        # The engine's I/O thread is NON-DAEMON and Python joins such threads
        # BEFORE atexit handlers run, so an un-quit engine keeps the process
        # alive forever after main() returns or crashes (Dec 3: every replay
        # 'hung' for exactly this reason). Callers MUST close_sf() in a
        # finally; atexit is registered too as a last resort for the case
        # where the thread has already died.
        atexit.register(self.close)
        try:
            self.engine.configure({'Threads': int(threads), 'Hash': int(hash_mb)})
        except Exception:
            pass
        # Smoke: one tiny analyse proves the engine answers and warms the net.
        info = self.engine.analyse(chess.Board(), chess.engine.Limit(nodes=500))
        self.startup_ms = (time.perf_counter() - t0) * 1000.0
        self.name = self.engine.id.get('name', 'stockfish')

    def speed_factor(self) -> float:
        """Scale on the node table so a base (depth<=3) call costs ~target_s."""
        if not self.nps:
            return 1.0
        want = self.nps * self.target_s
        return max(0.25, min(1.0, want / float(self.nodes_table[0])))

    # -- lifecycle ---------------------------------------------------------
    def new_turn(self):
        self.cache.clear()
        self._turn0 = (self.calls, self.hits, self.fallbacks, self.seconds)

    def close(self):
        try:
            self.engine.quit()
        except Exception:
            pass

    def stats(self) -> str:
        """This turn's engine usage (counters since new_turn)."""
        c0, h0, f0, s0 = getattr(self, '_turn0', (0, 0, 0, 0.0))
        return (f'sf calls={self.calls - c0} hits={self.hits - h0} '
                f'fb={self.fallbacks - f0} {(self.seconds - s0) * 1000:.0f}ms '
                f'nps={int(self.nps / 1000) if self.nps else 0}k x{self.speed_factor():.2f}')

    # -- their move on a board (opponent-view model, bot/opp_view_sf.py) -----
    def best_move(self, board, nodes: int):
        """Engine best move on `board` (any side to move) with a node budget;
        None when the position is chess-invalid or the engine is unavailable."""
        if self.dead:
            return None
        key = ('bm', board.board_fen(), board.turn, board.castling_rights, int(nodes))
        if key in self.cache:
            return self.cache[key]
        b = chess.Board(None)
        b.set_fen(board.fen())
        b.castling_rights = b.clean_castling_rights()
        if b.ep_square is not None and not b.has_legal_en_passant():
            b.ep_square = None
        if b.status() != chess.STATUS_VALID or not any(b.legal_moves):
            self.cache[key] = None
            return None
        t0 = time.perf_counter()
        try:
            result = self.engine.play(b, chess.engine.Limit(nodes=int(nodes)))
            move = result.move
        except chess.engine.EngineTerminatedError as error:
            self.dead = True
            self.log(f'[bot] stockfish died ({error}); C++ kernel for the rest of the game')
            return None
        except Exception:
            return None
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        self.cache[key] = move
        return move

    # -- the value ---------------------------------------------------------
    def _fallback(self, board, side, depth):
        self.fallbacks += 1
        if self.fallback is not None:
            return self.fallback(board, side, depth)
        from boardeval.evaluator import material_eval
        return material_eval(board, side, fog=True)

    def __call__(self, board, side, depth) -> float:
        t = terminal_score(board, side)
        if t is not None:
            return t
        if self.dead:
            return self._fallback(board, side, depth)
        limit, n = _limit_for(depth, self.nodes_table, self.depth_cap,
                              self.speed_factor())
        key = (board.board_fen(), board.turn, board.castling_rights,
               board.ep_square, n, side)
        hit = self.cache.get(key)
        if hit is not None:
            self.hits += 1
            return hit
        # Plain chess.Board copy: our FowBoard subclass must never reach the
        # engine protocol, and rights must be chess-consistent.
        b = chess.Board(None)
        b.set_fen(board.fen())
        b.castling_rights = b.clean_castling_rights()
        if b.ep_square is not None and not b.has_legal_en_passant():
            b.ep_square = None
        if b.status() != chess.STATUS_VALID:
            return self._fallback(board, side, depth)
        # No legal moves for the mover (opponent): checkmate in chess terms
        # means every FoW move leaves their king capturable -> we win next
        # move. Stalemate has no FoW analogue -> kernel decides.
        if not any(b.legal_moves):
            if b.is_check():
                v = MATE_BASE if b.turn != side else -MATE_BASE
                self.cache[key] = v
                return v
            return self._fallback(board, side, depth)
        t0 = time.perf_counter()
        if DEBUG:
            self.log(f'[sf] call {self.calls} nodes={n} fen={b.fen()}')
        try:
            info = self.engine.analyse(b, limit)
        except chess.engine.EngineTerminatedError as error:
            self.dead = True
            self.log(f'[bot] stockfish died ({error}); C++ kernel for the rest '
                     f'of the game')
            return self._fallback(board, side, depth)
        except Exception as error:
            self.log(f'[bot] stockfish analyse failed ({str(error)[:80]}); '
                     f'kernel for this call')
            return self._fallback(board, side, depth)
        dt = time.perf_counter() - t0
        self.seconds += dt
        self.calls += 1
        done = info.get('nodes') or n
        if dt > 0.0005 and done >= 500:
            obs = done / dt
            self.nps = obs if self.nps is None else 0.7 * self.nps + 0.3 * obs
        if DEBUG:
            self.log(f'[sf]   -> {(time.perf_counter() - t0) * 1000:.0f}ms '
                     f'{info.get("score")} d{info.get("depth")}')
        score = info.get('score')
        if score is None:
            return self._fallback(board, side, depth)
        pov = score.pov(bool(side))
        if pov.is_mate():
            n_mate = pov.mate()
            if n_mate is None or n_mate == 0:
                # MateGiven for `side` / checkmated — the mover is the
                # opponent, so a 0 here means THEY are mated.
                v = MATE_BASE if b.turn != side else -MATE_BASE
            else:
                mag = max(MATE_FLOOR, MATE_BASE - MATE_STEP * abs(n_mate))
                v = mag if n_mate > 0 else -mag
        else:
            cp = pov.score()
            v = float(max(-CP_CLIP, min(CP_CLIP, cp if cp is not None else 0)))
            if self.fog:
                # Hybrid: the engine knows chess, not fog. Charge/credit the
                # kernel's two FoW terms on this world (unseen attackers on a
                # king, key pieces inside enemy vision) so SF-valued moves
                # still build unseen king attacks and stay out of sight.
                v += self.fog * fog_terms(board, side)
        self.cache[key] = v
        return v


_SEARCHER = None
_TRIED = False


def close_sf():
    """Quit the engine so the process can exit. Call from a finally block in
    every entry point that may have started it (entry.py, replay_debug.py)."""
    global _SEARCHER
    if _SEARCHER is not None:
        _SEARCHER.close()
        _SEARCHER = None


def get_sf_searcher(path: str | None = 'auto', fallback=None, threads: int = 1,
                    nodes_table=None, depth_cap: int = 14, log=None,
                    fog: float = 1.0, target_ms: float = 3.5):
    """Process-wide singleton (one engine per bot process). None when the
    engine is unavailable or disabled — callers keep the C++ kernel."""
    global _SEARCHER, _TRIED
    if _SEARCHER is not None:
        return _SEARCHER
    if _TRIED or path == 'off':
        return None
    _TRIED = True
    binary = find_stockfish(path)
    _log = log or (lambda msg: print(msg, file=sys.stderr, flush=True))
    if binary is None:
        _log('[bot] eval: handcrafted (stockfish not found)')
        return None
    try:
        kwargs = {}
        if nodes_table is not None:
            kwargs['nodes_table'] = nodes_table
        _SEARCHER = SFSearcher(binary, fallback, threads=threads,
                               depth_cap=depth_cap, log=_log, fog=fog,
                               target_ms=target_ms, **kwargs)
    except Exception as error:
        _log(f'[bot] eval: handcrafted (stockfish failed to start: '
             f'{str(error)[:100]})')
        return None
    _log(f'[bot] eval: stockfish ({_SEARCHER.name}, {_SEARCHER.startup_ms:.0f}ms '
         f'start, nodes {_SEARCHER.nodes_table}, threads {threads}, '
         f'fog x{fog:g})')
    return _SEARCHER
