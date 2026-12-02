"""Position evaluators: given a fully-specified board, how good is it for `side`?

Centipawn scale, positive = good for `side`. Mode registry (NOTES.md §0):

- handcrafted:  material_eval everywhere; fog terms on the truth side.
- sf-hybrid:    material_eval for reply scoring ("their head" — smoothed by
                tau/beta/averaging, errors wash out), Stockfish depth-1 for
                true-board scoring ("our ledger" — unsmoothed, picks the move).
                Depth 1 includes qsearch, so hanging pieces are resolved.
- sf-full:      Stockfish everywhere. Offline ablation only — too slow live.

Guard order is a hard rule (NOTES.md §1): terminal_score (king capture) runs
BEFORE anything else, including before any Stockfish call. FoW positions are
routinely illegal under orthodox rules; Stockfish never sees them.

Fog-term semantics (NOTES.md §1): the evaluator receives a FULL-INFORMATION
board, so both fog terms are exact per-world computations — never worst-case
assumptions. Uncertainty lives above this layer (K-world sampling, delta-mass
veto), not inside it.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess

WIN = 100_000.0
PIECE_VALUES = {chess.PAWN: 100, chess.KNIGHT: 300, chess.BISHOP: 310,
                chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
# Pawn advancement bonus by rank from the pawn owner's perspective.
PAWN_RANK_BONUS = [0, 0, 2, 5, 10, 20, 40, 0]
# Development terms (v4, Dec 2): mirrored EXACTLY in the C++ kernel's s_eval
# (tracker/cpp/fowtrack.cpp) — bot/test_cpp_search.py proves the equality.
CENTER_SQUARES = frozenset((chess.D4, chess.E4, chess.D5, chess.E5))
CENTER_PAWN_BONUS = 14
UNDEVELOPED_PENALTY = 18
# Passed pawns (v5): no enemy pawn ahead on own or adjacent files. Promotion
# races decide fog endgames; 40 cp at rank 7 was far too timid.
PASSED_BONUS = [0, 0, 10, 20, 35, 60, 100, 0]


def _passed_masks():
    masks = [[0] * 64, [0] * 64]  # [BLACK], [WHITE] — indexable by chess color
    for square in range(64):
        f, r = square % 8, square // 8
        white_span = black_span = 0
        for ff in (f - 1, f, f + 1):
            if 0 <= ff <= 7:
                for rr in range(r + 1, 8):
                    white_span |= 1 << (rr * 8 + ff)
                for rr in range(r):
                    black_span |= 1 << (rr * 8 + ff)
        masks[chess.WHITE][square] = white_span
        masks[chess.BLACK][square] = black_span
    return masks


PASSED_MASKS = _passed_masks()

# Minor-piece centralization (tiny PST): bonus by Chebyshev ring from center.
_RING_BONUS = (12, 8, 4, 0)  # center 2x2, next ring, next, rim
CENTRALITY = [
    _RING_BONUS[int(max(abs(chess.square_file(sq) - 3.5),
                        abs(chess.square_rank(sq) - 3.5)) - 0.5)]
    for sq in range(64)
]

# Fog-term weights (cp). Hidden attacker on our king is the FoW death mode;
# a key piece inside their view is plannable-against (the hiding-move signal).
HIDDEN_ATTACKER_CP = 40
SEEN_KEY_PIECE_CP = 8
KEY_PIECES = {chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING}


def terminal_score(board: chess.Board, side: chess.Color) -> float | None:
    """+-WIN if the position is already decided by king capture/absence, else None.

    MUST be the first check in every evaluator (precedence is unit-tested).
    King capture dynamics: whoever moves next can take a hanging king.
    """
    our_king = board.king(side)
    their_king = board.king(not side)
    if our_king is None:
        return -WIN
    if their_king is None:
        return WIN
    mover = board.turn
    if mover == side and board.is_attacked_by(side, their_king):
        return WIN
    if mover != side and board.is_attacked_by(not side, our_king):
        return -WIN
    return None


def fog_terms(board: chess.Board, side: chess.Color) -> float:
    """The two FoW terms, exact per world, symmetric in the two colors.

    - hidden attackers: enemy pieces attacking a king from squares OUTSIDE the
      king owner's vision (threats they would not see coming in this world);
    - visibility: key pieces standing inside the enemy's vision mask.

    Vision masks come from tracker.fastvision (bitboards, ~14 us, verified
    identical to referee.observation) — the string version cost ~400 us per
    view and made truth-side evals ~1 ms, which is why the planner used to
    finish zero rounds on most moves.
    """
    from tracker.fastvision import board_vision
    vis = {color: board_vision(board, color) for color in (True, False)}
    total = 0.0
    for color, sign in ((side, 1.0), (not side, -1.0)):
        own_mask = vis[color]
        enemy_mask = vis[not color]
        king = board.king(color)
        hidden = sum(1 for sq in board.attackers(not color, king)
                     if not (own_mask >> sq) & 1)
        key_bb = ((board.knights | board.bishops | board.rooks | board.queens
                   | board.kings) & board.occupied_co[color])
        seen = (key_bb & enemy_mask).bit_count()
        total += sign * (-HIDDEN_ATTACKER_CP * hidden - SEEN_KEY_PIECE_CP * seen)
    return total


def material_eval(board: chess.Board, side: chess.Color, fog: bool = False) -> float:
    """Material + PST + king safety (+ optional fog terms), from `side`'s view.

    fog=False is the reply-side default (microseconds, called ~2,400x/move);
    fog=True is the truth-side handcrafted mode (pays two observation() calls).
    """
    terminal = terminal_score(board, side)
    if terminal is not None:
        return terminal
    score = 0.0
    for square, piece in board.piece_map().items():
        value = PIECE_VALUES[piece.piece_type]
        if piece.piece_type == chess.PAWN:
            rank = chess.square_rank(square)
            relative = rank if piece.color else 7 - rank
            value += PAWN_RANK_BONUS[relative]
            if square in CENTER_SQUARES:
                value += CENTER_PAWN_BONUS
            if not (PASSED_MASKS[piece.color][square]
                    & int(board.pieces(chess.PAWN, not piece.color))):
                value += PASSED_BONUS[relative]
        elif piece.piece_type in (chess.KNIGHT, chess.BISHOP):
            value += CENTRALITY[square]
            if chess.square_rank(square) == (0 if piece.color else 7):
                # Development: arena v3 (Dec 2) reached middlegames with
                # minors at home behind a2a4/h2h4 drift — 1700-pool bots
                # develop and punish that before tactics matter.
                value -= UNDEVELOPED_PENALTY
        score += value if piece.color == side else -value
    # Light king safety: shelter pawns in front of the king.
    for color, sign in ((side, 1), (not side, -1)):
        king = board.king(color)
        shield = 0
        rank = chess.square_rank(king)
        step = 1 if color else -1
        if 0 <= rank + step <= 7:
            for df in (-1, 0, 1):
                file = chess.square_file(king) + df
                if 0 <= file <= 7:
                    piece = board.piece_at(chess.square(file, rank + step))
                    if piece == chess.Piece(chess.PAWN, color):
                        shield += 1
        score += sign * 12 * shield
    # Latent danger: enemy attackers bearing on our king's square (and ours on theirs).
    score -= 25 * len(board.attackers(not side, board.king(side)))
    score += 25 * len(board.attackers(side, board.king(not side)))
    if fog:
        score += fog_terms(board, side)
    return score


# --- Threat accumulation (the min-masking fix, arena post-mortem Dec 1) ----
# A 1-ply min-over-replies charges only the single BIGGEST threat: the
# opponent spends their one reply on it, so any ADDITIONAL hanging piece is
# invisible to the min (observed: the bot shuffled pieces while its g5 knight
# hung, because a larger phantom threat dominated every min — value spread 9cp
# across all 24 moves). threat_overhang(x2, side) is charged by the CALLERS of
# the min (shortlist.eval_after_best_reply, planner.score_pair) at the
# position where the opponent is to move: en-prise value beyond the largest,
# at a discount (they cannot take everything at once, but they will over the
# next moves; we get one move to save one piece). N/B/R/Q only — pawn
# skirmishes are the min's job.
THREAT_DISCOUNT = 0.5
_THREAT_TYPES = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)


def _en_prise(board, color):
    """Values of color's N/B/R/Q that are attacked and inadequately defended
    (undefended, or the cheapest attacker is worth less than the piece)."""
    hanging = []
    for piece_type in _THREAT_TYPES:
        value = PIECE_VALUES[piece_type]
        bb = int(board.pieces_mask(piece_type, color))
        while bb:
            lsb = bb & -bb
            square = lsb.bit_length() - 1
            bb ^= lsb
            attackers = board.attackers_mask(not color, square)
            if not attackers:
                continue
            cheapest = min(PIECE_VALUES[board.piece_type_at(sq)]
                           for sq in chess.scan_forward(attackers))
            if cheapest < value or not board.attackers_mask(color, square):
                hanging.append(value)
    return hanging


def threat_overhang(board: chess.Board, side: chess.Color) -> float:
    """Centipawns of side's en-prise material BEYOND the largest piece, at a
    discount. Subtract from a min-over-replies score of this position."""
    hanging = _en_prise(board, side)
    if len(hanging) <= 1:
        return 0.0
    return THREAT_DISCOUNT * (sum(hanging) - max(hanging))


def tanh_eval(board: chess.Board, side: chess.Color, scale: float = 600.0,
              fog: bool = True) -> float:
    """Normalized [-1, 1] evaluator per the proposal: +-1 on king capture,
    otherwise tanh(cp / scale). Sweep scale over {300, 600, 1200} (NOTES.md §1).
    """
    terminal = terminal_score(board, side)
    if terminal is not None:
        return 1.0 if terminal > 0 else -1.0
    return math.tanh(material_eval(board, side, fog=fog) / scale)


class StockfishEvaluator:
    """Depth-1 Stockfish evaluation with the NOTES.md §1 guards, in order:

    1. terminal_score first — Stockfish never sees a decided/king-hanging state;
    2. orthodox-illegal or engine error -> material_eval fallback, cost one eval;
    3. engine process death -> permanent mode flip to material_eval (self.dead),
       the game continues;
    4. per-turn FEN cache so anytime-loop re-visits are free (call new_turn()).
    """

    def __init__(self, engine_path='stockfish'):
        import chess.engine
        self.engine = chess.engine.SimpleEngine.popen_uci(engine_path)
        self.limit = chess.engine.Limit(depth=1)
        self.cache: dict = {}
        self.dead = False
        self.fallbacks = 0
        self.calls = 0

    def new_turn(self):
        """Clear the per-turn eval cache (planner calls this on each clock line)."""
        self.cache.clear()

    def evaluate(self, board: chess.Board, side: chess.Color) -> float:
        import chess.engine
        self.calls += 1
        terminal = terminal_score(board, side)  # guard 1: before the engine, always
        if terminal is not None:
            return terminal
        if self.dead:
            self.fallbacks += 1
            return material_eval(board, side)
        key = (board.fen(), side)
        if key in self.cache:
            return self.cache[key]
        if not board.is_valid():  # guard 2: orthodox-illegal FoW states
            self.fallbacks += 1
            return material_eval(board, side)
        try:
            info = self.engine.analyse(board, self.limit)
            value = float(info['score'].pov(side).score(mate_score=int(WIN)))
        except chess.engine.EngineTerminatedError:
            self.dead = True  # guard 3: mode flip, never crash the move
            self.fallbacks += 1
            value = material_eval(board, side)
        except chess.engine.EngineError:
            self.fallbacks += 1
            value = material_eval(board, side)
        self.cache[key] = value
        return value

    def close(self):
        try:
            self.engine.quit()
        except Exception:
            pass  # a dead engine has nothing to quit


def get_evaluator(kind='material', engine_path='stockfish'):
    """Returns (evaluate_fn, close_fn). Single-evaluator interface (X1 etc.)."""
    if kind == 'material':
        return material_eval, lambda: None
    if kind == 'stockfish':
        sf = StockfishEvaluator(engine_path)
        return sf.evaluate, sf.close
    raise ValueError(f'unknown evaluator: {kind}')


def get_eval_config(mode='handcrafted', engine_path='stockfish'):
    """The two-sided evaluator seam for the planner (mode registry, NOTES.md §0).

    Returns {'mode', 'reply', 'truth', 'new_turn', 'close'}:
      reply(board, side) — scores opponent replies on believed boards;
      truth(board, side) — scores V(x, a) outcomes on the true board.
    The time manager may rebuild this with mode='handcrafted' under clock
    pressure (sf-hybrid -> handcrafted is a degradation rung).
    """
    if mode == 'handcrafted':
        return {'mode': mode,
                'reply': material_eval,
                'truth': lambda b, s: material_eval(b, s, fog=True),
                'new_turn': lambda: None,
                'close': lambda: None}
    if mode in ('sf-hybrid', 'sf-full'):
        sf = StockfishEvaluator(engine_path)
        return {'mode': mode,
                'reply': material_eval if mode == 'sf-hybrid' else sf.evaluate,
                'truth': sf.evaluate,
                'new_turn': sf.new_turn,
                'close': sf.close}
    raise ValueError(f'unknown eval mode: {mode}')
