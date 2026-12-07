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
# Endgame terms (v6, after y5denfa4: a won K+N+2P vs K+R+2P was thrown away by
# aimless king shuffles — the eval scored every quiet king move the same).
# These activate as the enemy's non-pawn material falls, so the opening and
# middlegame are untouched. Mirrored EXACTLY in the C++ kernel (s_eval);
# bot/test_cpp_search.py proves the mirror.
ENDGAME_PHASE_CP = 1300          # enemy non-pawn material below this -> full weight
# Runtime switch (Dec 3): the terms shipped only in arena v9 (0-8; v8 without
# them 9-5) and Stockfish now handles endgames in the planner. Mirrored in the
# C++ kernel via ft_set_endgame; set from configs.endgame_terms by entry.py.
ENDGAME_ON = False
KING_CENTER_CP = 9               # per unit of centrality, scaled by phase
KING_PROXIMITY_CP = 6            # per step closer to the enemy king (attacker)
KING_EXPOSED_CP = 6              # per open-ish square around our king, few pieces
ROOK_OPEN_FILE_CP = 16          # rook on a file with no friendly pawn
ROOK_KING_CUT_CP = 20           # rook shares rank/file with the enemy king
# King centrality: distance to the nearest centre square (d/e 4/5), 0 at a
# centre square up to 6 in a corner, NEGATED so centre is best. file/rank in
# {0..7}; centre is 3 or 4, so min-distance-to-{3,4} is in {0..3}.
def _center_dist(coord):
    return min(abs(coord - 3), abs(coord - 4))
KING_CENTER = [-(_center_dist(s & 7) + _center_dist(s >> 3)) for s in range(64)]


def _nonpawn_material(board, color):
    occ = board.occupied_co[color]
    return (PIECE_VALUES[chess.KNIGHT] * (board.knights & occ).bit_count()
            + PIECE_VALUES[chess.BISHOP] * (board.bishops & occ).bit_count()
            + PIECE_VALUES[chess.ROOK] * (board.rooks & occ).bit_count()
            + PIECE_VALUES[chess.QUEEN] * (board.queens & occ).bit_count())


def _chebyshev(a, b):
    return max(abs((a & 7) - (b & 7)), abs((a >> 3) - (b >> 3)))


def endgame_terms(board, side):
    """King activity + rook activity, weighted by how deep into the endgame we
    are. Symmetric in the two colors; from `side`'s perspective."""
    # Cheap gate (v7.1): if BOTH sides are still above the phase threshold the
    # result is 0 — skip the machinery (it was ~doubling eval cost at every
    # middlegame leaf, starving the search to rounds=1 on the arena box).
    if not ENDGAME_ON:
        return 0.0
    np_w = _nonpawn_material(board, chess.WHITE)
    np_b = _nonpawn_material(board, chess.BLACK)
    if np_w >= ENDGAME_PHASE_CP and np_b >= ENDGAME_PHASE_CP:
        return 0.0
    total = 0.0
    for color, sign in ((side, 1.0), (not side, -1.0)):
        enemy = not color
        enemy_np = np_w if enemy == chess.WHITE else np_b
        phase = max(0.0, min(1.0, (ENDGAME_PHASE_CP - enemy_np) / ENDGAME_PHASE_CP))
        if phase <= 0.0:
            continue
        king = board.king(color)
        ek = board.king(enemy)
        # Centralize our king, and march it toward the enemy king (the engine
        # of every K+major mate). Proximity only when WE are the heavier side.
        act = KING_CENTER_CP * KING_CENTER[king]
        if _nonpawn_material(board, color) > enemy_np:
            act += KING_PROXIMITY_CP * (7 - _chebyshev(king, ek))
        total += sign * phase * act
        # Rook activity: open files and cutting off the enemy king.
        rooks = board.rooks & board.occupied_co[color]
        own_pawns = board.pawns & board.occupied_co[color]
        r = rooks
        while r:
            sq = (r & -r).bit_length() - 1
            r &= r - 1
            file_mask = 0x0101010101010101 << (sq & 7)
            if not (own_pawns & file_mask):
                total += sign * phase * ROOK_OPEN_FILE_CP
            if (sq & 7) == (ek & 7) or (sq >> 3) == (ek >> 3):
                total += sign * phase * ROOK_KING_CUT_CP
    return total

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
# King exposure (Dec 3): unseen squares from which an enemy piece could attack
# the king now or next move (knight squares; open ray squares up to and including
# the first blocker), gated on the enemy owning that piece type. Fitted on 1406
# arena games: P(king captured within 6 plies) 1.6% at 0-2 squares, 7.6% at 3-5,
# 16.6% at 6-8, 30% at 9-12 (even material: 0.9% -> 3.3% -> 6.0% -> 9.0%);
# logistic odds x1.18 per square after controlling for material.
EXPOSURE_CP = 12
# Same measure on the QUEEN's square (a slider sees its own rays, so this is
# mostly unseen knight squares): corpus P(queen taken by a HIDDEN piece within 6
# plies) 0.44% at 0 squares -> 1.5-2.0% at 1-6 (odds x1.185/square). Half weight.
QUEEN_EXPOSURE_CP = 6
# Piece exposure (Dec 4; corpus fit scratchpad pexposure.py, 2712 games / 752k
# piece-positions): P(N/B/R taken by a HIDDEN, non-recapturing attacker within
# 4 plies) rises from 0.3% at 0 unseen attack squares to 5-8% at 7+ for an
# undefended piece; a DEFENDED piece's free-loss rate is 5-10x lower (the
# sniper is recaptured). v10 lost 5.5 pts/game to such snipes vs 1.7 for the
# 1900+ bots and 3.2 for its own Elo band — the single largest material leak.
# Per unseen attack square (knight squares, open rays, and the two pawn-attack
# squares, each gated on the enemy owning that piece type); x0.35 if defended.
PIECE_EXPOSURE_CP = {chess.KNIGHT: 4.0, chess.BISHOP: 4.0, chess.ROOK: 3.0}
PIECE_EXPOSURE_DEFENDED = 0.35
# Invisible attacks (Dec 7, corpus 1500 games / 42k attacked pieces): a non-pawn
# piece attacked from a square its owner cannot see is captured next move 27% of
# the time and only 35% of those are recaptured (seen-square attacks: 53% taken,
# 52% recaptured = trades). Credit the standing option at ~8% of the target's
# value; symmetric, so it also charges hidden attacks on OUR pieces (the
# generalisation of HIDDEN_ATTACKER_CP from the king to every piece).
INVISIBLE_ATTACK = 0.08
INVISIBLE_ATTACK_SCALE = 0.0   # runtime toggle (configs.invisible_attack); 0 = off until A/B
KQ_EXPOSURE_SCALE = 1.0      # runtime toggle for the king/queen exposure terms (configs.kq_exposure)
# Dec 7 residual fit: game result ~ Stockfish eval of the TRUE board + fog features on 46k
# corpus positions (1500+ vs 1500+). cp per unit ON TOP of the engine: key piece inside enemy
# vision -33 (we charge 8), king exposure -12 (validated), vision difference +8 per square
# (z=12; +4/+5/+11 by phase), pawn -19 + 92 x endgame phase beyond engine value, queen exposure
# +13 (sign conflict with the mechanism-level fit: not flipped, made tunable).
QUEEN_EXPOSURE_SCALE = 1.0   # configs.queen_exposure (queen part only; kq_exposure scales both)
SEEN_KEY_SCALE = 1.0         # configs.seen_key
VISION_CP = 7.0              # per square of our vision minus theirs
VISION_SCALE = 0.0           # configs.vision_term
PAWN_FOG_CP = 60.0           # per pawn x endgame phase (1 - non-pawn material / start)
PAWN_FOG_SCALE = 0.0         # configs.pawn_fog
START_NPM = 2 * (2 * PIECE_VALUES[chess.KNIGHT] + 2 * PIECE_VALUES[chess.BISHOP]
                 + 2 * PIECE_VALUES[chess.ROOK] + PIECE_VALUES[chess.QUEEN])
PIECE_EXPOSURE_SCALE = 1.0   # runtime toggle (configs.piece_exposure); mirrored by ft_set_piece_exposure
_PAWN_SRC = ~(chess.BB_RANK_1 | chess.BB_RANK_8) & chess.BB_ALL   # pawns never stand on ranks 1/8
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


def _exposure(board, sq, unseen, them, occ):
    """Unseen squares from which an enemy piece could attack `sq` now or next
    move: knight squares, and ray squares up to and including the first blocker,
    each gated on the enemy owning that piece type. Mirrored in C++ s_eval."""
    exposure = 0
    if board.knights & them:
        exposure += (chess.BB_KNIGHT_ATTACKS[sq] & unseen).bit_count()
    if (board.rooks | board.queens) & them:
        ortho = (chess.BB_RANK_ATTACKS[sq][occ & chess.BB_RANK_MASKS[sq]]
                 | chess.BB_FILE_ATTACKS[sq][occ & chess.BB_FILE_MASKS[sq]])
        exposure += (ortho & unseen).bit_count()
    if (board.bishops | board.queens) & them:
        diag = chess.BB_DIAG_ATTACKS[sq][occ & chess.BB_DIAG_MASKS[sq]]
        exposure += (diag & unseen).bit_count()
    return exposure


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
    fog_phase = 0.0
    if PAWN_FOG_SCALE:
        npm = sum(PIECE_VALUES[t] * len(board.pieces(t, c)) for c in (True, False)
                  for t in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN))
        fog_phase = min(1.0, max(0.0, 1.0 - npm / START_NPM))
    for color, sign in ((side, 1.0), (not side, -1.0)):
        own_mask = vis[color]
        enemy_mask = vis[not color]
        king = board.king(color)
        hidden = sum(1 for sq in board.attackers(not color, king)
                     if not (own_mask >> sq) & 1)
        key_bb = ((board.knights | board.bishops | board.rooks | board.queens
                   | board.kings) & board.occupied_co[color])
        seen = (key_bb & enemy_mask).bit_count()
        # exposure: squares we do not see from which they could hit the king
        unseen = ~own_mask & chess.BB_ALL
        them = board.occupied_co[not color]
        occ = board.occupied
        exposure = _exposure(board, king, unseen, them, occ)
        q_exposure = 0
        queens = board.queens & board.occupied_co[color]
        while queens:
            q = (queens & -queens).bit_length() - 1
            q_exposure += _exposure(board, q, unseen, them, occ)
            queens &= queens - 1
        inv_attack = 0.0
        if INVISIBLE_ATTACK_SCALE:
            # our pieces attacking THEIR non-pawn pieces from squares outside THEIR vision
            targets = board.occupied_co[not color] & ~board.pawns & ~board.kings
            while targets:
                t = (targets & -targets).bit_length() - 1
                if board.attackers_mask(color, t) & ~enemy_mask:
                    inv_attack += INVISIBLE_ATTACK * PIECE_VALUES[board.piece_type_at(t)]
                targets &= targets - 1
        p_exposure = 0.0
        if PIECE_EXPOSURE_SCALE:
            has_pawns = bool(board.pawns & them)
            for ptype, cp in PIECE_EXPOSURE_CP.items():
                bb = board.pieces_mask(ptype, color)
                while bb:
                    sq = (bb & -bb).bit_length() - 1
                    ex = _exposure(board, sq, unseen, them, occ)
                    if has_pawns:
                        ex += (chess.BB_PAWN_ATTACKS[color][sq] & unseen & _PAWN_SRC).bit_count()
                    if ex:
                        p_exposure += cp * ex * (PIECE_EXPOSURE_DEFENDED
                                                 if board.is_attacked_by(color, sq) else 1.0)
                    bb &= bb - 1
        total += sign * (-HIDDEN_ATTACKER_CP * hidden - SEEN_KEY_SCALE * SEEN_KEY_PIECE_CP * seen
                         - KQ_EXPOSURE_SCALE * (EXPOSURE_CP * exposure
                                                + QUEEN_EXPOSURE_SCALE * QUEEN_EXPOSURE_CP * q_exposure)
                         - PIECE_EXPOSURE_SCALE * p_exposure
                         + INVISIBLE_ATTACK_SCALE * inv_attack
                         + VISION_SCALE * VISION_CP * own_mask.bit_count()
                         + PAWN_FOG_SCALE * PAWN_FOG_CP * fog_phase
                           * (board.pawns & board.occupied_co[color]).bit_count())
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
    score += endgame_terms(board, side)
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
