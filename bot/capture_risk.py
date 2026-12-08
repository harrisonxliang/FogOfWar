"""Fog static-exchange hedge for CAPTURES (Dec 4).

Corpus fit (scratchpad capturerisk.py, 3000 arena games, 33k captures by
N/B/R/Q onto squares with NO visible enemy attacker): the chance that the
capturing piece is taken back next ply by a piece the capturer could NOT see
rises steeply with the destination's exposure in the capturer's own
observation (unseen squares from which an enemy piece could attack it):
    Q x minor   ex 0: 2.5%   3-4: 11%   5-7: 16%   8+: 30%   (E[net] +1.7 of +3)
    Q x pawn    ex 0: 2%     3-4:  9%   5-7: 12%   8+: 27%   (E[net] -0.65!)
    R x minor              3-4: 15%   5-7: 26%   8+: 56%
    B/N x minor            3-4: 8-20% 5-7: 23-31% 8+: 63-66%
The per-world search prices a recapture only in sampled worlds that contain
the defender; v10 lost 2.45 pts/game to such poisoned captures (40 queens in
166 games). This module charges every capture move P(hidden recapture) x
value(capturer) x (1 - REGAIN), scaled by configs.capture_risk, as an
extra penalty in the planner (same channel as the repetition discourager).
"""
from __future__ import annotations

import itertools
import chess

VALUE = {chess.PAWN: 100, chess.KNIGHT: 300, chess.BISHOP: 300, chess.ROOK: 500, chess.QUEEN: 900}
REGAIN = 0.2          # share of the capturer's value we win back by re-recapturing
BUCKETS = (0, 1, 3, 5, 8)   # exposure >= these -> bucket index 0..4
# P(hidden recapture) by capturer, victim class (pawn / minor-or-rook / queen), bucket
P_HIDDEN = {
    chess.QUEEN:  {'p': (0.022, 0.109, 0.087, 0.115, 0.267), 'm': (0.025, 0.051, 0.109, 0.156, 0.300), 'q': (0.30, 0.35, 0.419, 0.496, 0.712)},
    chess.ROOK:   {'p': (0.046, 0.082, 0.126, 0.191, 0.340), 'm': (0.050, 0.078, 0.150, 0.262, 0.556), 'q': (0.05, 0.06, 0.067, 0.173, 0.345)},
    chess.BISHOP: {'p': (0.016, 0.054, 0.168, 0.209, 0.350), 'm': (0.020, 0.022, 0.200, 0.309, 0.659), 'q': (0.05, 0.08, 0.10, 0.140, 0.264)},
    chess.KNIGHT: {'p': (0.023, 0.060, 0.120, 0.168, 0.394), 'm': (0.000, 0.000, 0.077, 0.226, 0.628), 'q': (0.00, 0.00, 0.01, 0.018, 0.198)},
}
_PIECE = {'n': chess.KNIGHT, 'b': chess.BISHOP, 'r': chess.ROOK, 'q': chess.QUEEN, 'p': chess.PAWN, 'k': chess.KING}


def _bucket(ex: int) -> int:
    b = 0
    for i, lo in enumerate(BUCKETS):
        if ex >= lo:
            b = i
    return b


def exposure_from_obs(obs: str, white: bool, t: int, has: set) -> int:
    """Unseen squares of `obs` (64 chars, '?' = unseen, a1 = index 0) from which
    an enemy piece type in `has` ({'N','B','R','Q','P'}) could attack square t.
    Rays run through unseen squares (the blocker is unknown) and stop at the
    first SEEN occupied square."""
    ex = 0
    if 'N' in has:
        for s in chess.SquareSet(chess.BB_KNIGHT_ATTACKS[t]):
            if obs[s] == '?':
                ex += 1
    tf, tr = t % 8, t // 8
    for df, dr, kinds in ((1, 0, 'RQ'), (-1, 0, 'RQ'), (0, 1, 'RQ'), (0, -1, 'RQ'),
                          (1, 1, 'BQ'), (1, -1, 'BQ'), (-1, 1, 'BQ'), (-1, -1, 'BQ')):
        if not any(k in has for k in kinds):
            continue
        f, r = tf + df, tr + dr
        while 0 <= f < 8 and 0 <= r < 8:
            s = r * 8 + f
            if obs[s] == '?':
                ex += 1
            elif obs[s] != '-':
                break
            f += df
            r += dr
    if 'P' in has:
        pr = tr + (1 if white else -1)
        if 0 <= pr < 8:
            for pf in (tf - 1, tf + 1):
                if 0 <= pf < 8 and obs[pr * 8 + pf] == '?':
                    ex += 1
    return ex


def _visible_attacker(obs: str, white: bool, t: int) -> bool:
    board = chess.Board(None)
    for i, c in enumerate(obs):
        if c not in '-?':
            board.set_piece_at(i, chess.Piece.from_symbol(c))
    return bool(board.attackers(not white, t))


def enemy_inventory(worlds, side: bool, limit: int = 32) -> set:
    """Enemy piece types present in any of the first `limit` worlds."""
    has = set()
    try:
        for w in itertools.islice(worlds, limit):
            them = w.occupied_co[not side]
            if w.knights & them: has.add('N')
            if w.bishops & them: has.add('B')
            if w.rooks & them: has.add('R')
            if w.queens & them: has.add('Q')
            if w.pawns & them: has.add('P')
    except Exception:
        return {'N', 'B', 'R', 'Q', 'P'}
    return has or {'N', 'B', 'R', 'Q', 'P'}


def capture_risk_penalties(obs: str, side: bool, legal_moves, worlds, scale: float) -> dict:
    """{move: cp penalty} for capture moves by N/B/R/Q whose destination has
    no visible enemy attacker (the search prices visible recaptures itself)."""
    out = {}
    if scale <= 0 or not obs or len(obs) != 64:
        return out
    has = None
    for mv in legal_moves:
        a, t = mv.from_square, mv.to_square
        pc, tgt = obs[a], obs[t]
        if pc in '-?' or tgt in '-?':
            continue
        cap_type = _PIECE.get(pc.lower())
        vic_type = _PIECE.get(tgt.lower())
        if cap_type not in P_HIDDEN or vic_type in (None, chess.KING):
            continue
        if _visible_attacker(obs, side, t):
            continue
        if has is None:
            has = enemy_inventory(worlds, side)
        ex = exposure_from_obs(obs, side, t, has)
        vclass = 'p' if vic_type == chess.PAWN else 'q' if vic_type == chess.QUEEN else 'm'
        p = P_HIDDEN[cap_type][vclass][_bucket(ex)]
        cp = scale * p * VALUE[cap_type] * (1.0 - REGAIN)
        if cp >= 1.0:
            out[mv] = cp
    return out


# ---------------------------------------------------------------------------
# Dec 8, CANDIDATES.md #1: exact belief-based recapture risk.
#
# Lanes A+E showed the corpus table above carries no information in our own
# games (68-106 cp in every exposure bucket) while the bot's OWN belief mass
# that the landing square is attacked by a hidden piece predicts the realised
# recapture (6% below 10% mass, 57-77% above). exact_recapture_penalties()
# prices a move by that mass: over the top `max_worlds` scored worlds, the
# (softmax) weight of the worlds in which an enemy piece standing on a square
# that is '?' in our observation attacks the landing square after the move.
# Classes: captures by N/B/R/Q, quiet queen landings and promotions (the two
# non-capture classes are scaled by queen_risk). Everything is bitboard /
# numpy vectorised over worlds (no per-world Board.copy or push).
# ---------------------------------------------------------------------------
import sys
import numpy as np

_U64 = np.uint64
_RAYS = ((1, 0, 'o'), (-1, 0, 'o'), (0, 1, 'o'), (0, -1, 'o'),
         (1, 1, 'd'), (1, -1, 'd'), (-1, 1, 'd'), (-1, -1, 'd'))
_RAY_SQUARES = {}   # t -> ((kind, (s1, s2, ...)), ...) squares along each ray from t, outward
_WARNED_MODES = set()


def _rays(t: int):
    rays = _RAY_SQUARES.get(t)
    if rays is None:
        tf, tr = t % 8, t // 8
        rays = []
        for df, dr, kind in _RAYS:
            sq = []
            f, r = tf + df, tr + dr
            while 0 <= f < 8 and 0 <= r < 8:
                sq.append(r * 8 + f)
                f += df
                r += dr
            if sq:
                rays.append((kind, tuple(sq)))
        rays = tuple(rays)
        _RAY_SQUARES[t] = rays
    return rays


def _visible_board(obs: str) -> chess.Board:
    board = chess.Board(None)
    for i, c in enumerate(obs):
        if c not in '-?':
            board.set_piece_at(i, chess.Piece.from_symbol(c))
    return board


def _risk_candidates(obs: str, side: bool, legal_moves, queen_risk: float):
    """[(move, value of the mover AFTER the move, class multiplier)] for the
    three priced classes. A landing square with a VISIBLE enemy attacker is
    skipped for every class: the per-world search prices that recapture itself."""
    vis = None
    out = []
    for mv in legal_moves:
        a, t = mv.from_square, mv.to_square
        pc, tgt = obs[a], obs[t]
        if pc in '-?' or tgt == '?' or pc.isupper() != side:
            continue
        if tgt != '-' and (tgt.isupper() == side or tgt.lower() == 'k'):
            continue   # own piece / king on the landing square: not a priced class
        if mv.promotion:
            value, mult = VALUE.get(mv.promotion, 900), queen_risk
        else:
            mover = _PIECE.get(pc.lower())
            if mover not in P_HIDDEN:          # N/B/R/Q only
                continue
            value = VALUE[mover]
            if tgt == '-':
                if mover != chess.QUEEN:
                    continue                   # quiet landings: queens only
                mult = queen_risk
            else:
                mult = 1.0
        if mult <= 0:
            continue
        if vis is None:
            vis = _visible_board(obs)
        if vis.attackers_mask(not side, t):
            continue
        out.append((mv, value, mult))
    return out


def _select_worlds(worlds, log_weights, max_worlds: int):
    """(indices, normalised weights) of the top `max_worlds` worlds by log weight."""
    n = len(worlds)
    if log_weights is None:
        k = n if max_worlds <= 0 else min(n, max_worlds)
        return np.arange(k), np.full(k, 1.0 / k)
    lw = np.asarray(log_weights, dtype=float).ravel()
    n = min(n, lw.shape[0])
    lw = lw[:n]
    if max_worlds > 0 and n > max_worlds:
        idx = np.argpartition(-lw, max_worlds - 1)[:max_worlds]
    else:
        idx = np.arange(n)
    sub = lw[idx]
    top = sub.max() if sub.size else 0.0
    if not np.isfinite(top):
        w = np.full(idx.size, 1.0 / max(1, idx.size))
    else:
        w = np.exp(sub - top)
        w /= w.sum()
    return idx, w


def _world_bitboards(worlds, idx, side: bool) -> dict:
    sel = [worlds[int(i)] for i in idx]
    col = lambda f: np.array([f(b) for b in sel], dtype=np.uint64)
    return {
        'occ': col(lambda b: b.occupied),
        'own': col(lambda b: b.occupied_co[side]),
        'them': col(lambda b: b.occupied_co[not side]),
        'p': col(lambda b: b.pawns), 'n': col(lambda b: b.knights), 'b': col(lambda b: b.bishops),
        'r': col(lambda b: b.rooks), 'q': col(lambda b: b.queens), 'k': col(lambda b: b.kings),
    }


def _hidden_attack_mask(bb: dict, occ2, hidden, t: int, side: bool):
    """bool per world: an enemy piece in `hidden` attacks t under occupancy occ2."""
    zero = _U64(0)
    hit = (bb['n'] & hidden & _U64(chess.BB_KNIGHT_ATTACKS[t])) != zero
    hit |= (bb['k'] & hidden & _U64(chess.BB_KING_ATTACKS[t])) != zero
    hit |= (bb['p'] & hidden & _U64(chess.BB_PAWN_ATTACKS[side][t])) != zero
    rq = (bb['r'] | bb['q']) & hidden
    bq = (bb['b'] | bb['q']) & hidden
    for kind, squares in _rays(t):
        sliders = rq if kind == 'o' else bq
        if not sliders.any():
            continue
        blocked = np.zeros(hit.shape, dtype=bool)
        for s in squares:
            m = _U64(1 << s)
            hit |= ((sliders & m) != zero) & ~blocked
            blocked |= (occ2 & m) != zero
            if blocked.all():
                break
    return hit


def exact_recapture_penalties(obs: str, side: bool, legal_moves, worlds, log_weights, scale: float,
                              max_worlds: int = 512, queen_risk: float = 1.0) -> dict:
    """{move: cp penalty} = scale x mass x VALUE[mover after the move] x (1 - REGAIN)
    [x queen_risk for quiet queen landings and promotions], where mass is the
    belief weight (softmax of log_weights over the top max_worlds worlds, renormalised
    over the worlds in which the move is pseudo-legal) of worlds where an enemy piece
    on a square unseen in `obs` attacks the landing square after the move (king included).
    `worlds`: chess.Board list consistent with obs, our side to move; log_weights:
    aligned array or None (uniform). Penalties below 1 cp are dropped."""
    out = {}
    if scale <= 0 or not obs or len(obs) != 64 or not worlds:
        return out
    cands = _risk_candidates(obs, side, legal_moves, queen_risk)
    if not cands:
        return out
    idx, w = _select_worlds(worlds, log_weights, int(max_worlds))
    if idx.size == 0:
        return out
    bb = _world_bitboards(worlds, idx, side)
    unseen = _U64(sum(1 << i for i, c in enumerate(obs) if c == '?'))
    hidden_all = bb['them'] & unseen
    zero = _U64(0)
    for mv, value, mult in cands:
        a, t = mv.from_square, mv.to_square
        bb_a, bb_t = _U64(1 << a), _U64(1 << t)
        legal = (bb['own'] & bb_a) != zero
        between = chess.between(a, t)
        if between:
            legal &= (bb['occ'] & _U64(between)) == zero
        if obs[t] == '-':
            legal &= (bb['occ'] & bb_t) == zero
        else:
            legal &= (bb['them'] & bb_t) != zero
        wl = w * legal
        denom = wl.sum()
        if denom <= 0:
            continue
        occ2 = (bb['occ'] & ~bb_a) | bb_t
        hidden = hidden_all & ~bb_t
        hit = _hidden_attack_mask(bb, occ2, hidden, t, side)
        mass = float((wl * hit).sum() / denom)
        cp = scale * mass * value * (1.0 - REGAIN) * mult
        if cp >= 1.0:
            out[mv] = float(cp)
    return out


def risk_penalties(obs: str, side: bool, legal_moves, worlds, log_weights, cfg) -> dict:
    """Dispatcher on cfg.capture_risk_mode: 'table' -> capture_risk_penalties,
    'exact' -> exact_recapture_penalties, 'mix' -> 0.5/0.5 per move (union of
    keys). Never raises: {} on any error (one stderr line)."""
    try:
        scale = float(getattr(cfg, 'capture_risk', 0.0) or 0.0)
        if scale <= 0:
            return {}
        mode = str(getattr(cfg, 'capture_risk_mode', 'table') or 'table').lower()
        legal_moves = list(legal_moves)
        if mode == 'table':
            return capture_risk_penalties(obs, side, legal_moves, worlds, scale)
        max_worlds = int(getattr(cfg, 'crisk_worlds', 512) or 0)
        queen_risk = float(getattr(cfg, 'queen_risk', 1.0))
        exact = exact_recapture_penalties(obs, side, legal_moves, worlds, log_weights, scale,
                                          max_worlds=max_worlds, queen_risk=queen_risk)
        if mode == 'exact':
            return exact
        if mode != 'mix':
            if mode not in _WARNED_MODES:
                _WARNED_MODES.add(mode)
                print(f'[bot] capture risk: unknown mode {mode!r}; using table', file=sys.stderr, flush=True)
            return capture_risk_penalties(obs, side, legal_moves, worlds, scale)
        table = capture_risk_penalties(obs, side, legal_moves, worlds, scale)
        out = {}
        for mv in set(table) | set(exact):
            cp = 0.5 * table.get(mv, 0.0) + 0.5 * exact.get(mv, 0.0)
            if cp >= 1.0:
                out[mv] = cp
        return out
    except Exception as error:
        print(f'[bot] capture risk failed ({error})', file=sys.stderr, flush=True)
        return {}
