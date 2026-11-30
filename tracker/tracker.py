"""Exact world tracker (P2): the set S of every true board consistent with
everything we have observed this game.

Protocol timing (referee.py run_match): BOTH players receive an observation
before EVERY ply. So, from our side, observations alternate between two kinds:

  - the one right after OUR move  -> FILTER: S already holds the post-move
    boards (record_move pushed our move into every world); drop worlds whose
    observation differs (our moved piece now sees new squares).
  - the one right after THEIR move -> EXPAND + FILTER: every world spawns one
    child per opponent pseudo-legal move; keep children whose observation
    equals what we were sent; deduplicate.

The very first observation is a filter (a no-op on the start position).

Representation: each world is a full FowBoard, and moves are pushed through
python-chess, so castling rights / en passant / promotion evolve exactly as in
the referee. Our own pieces are identical in every world (we always see them);
worlds differ only in the opponent's pieces and rights.

Speed (see PROGRESS.md for numbers): the referee's observation() costs ~400 us,
so candidates are checked on integer bitboards first (fastvision.py, verified
equal to the referee on every replay position), and a FowBoard is only built
for children that pass every check and are not duplicates:
  1. move generation restricted by the new observation (python-chess masks):
     - one of our pieces vanished -> their move captured exactly there;
     - a visible square they occupied is now empty -> the move starts there;
     - a visible square shows a new enemy piece -> the move ends there;
     - otherwise the move may not land on a visible empty square.
  2. content check on the child's bitboards (visible squares match);
  3. vision check: our visible-square mask equals the observation's.

Budgets: `cap` limits |S| (uniform random subset when exceeded) and
`time_budget` stops an expansion early (parents are visited in random order,
so a partial expansion is a uniform sample of the parents' children). Either
makes S approximate: the true board may be missing. If S empties, rebuild by
replaying the history with a beam; if that fails too, fall back to the stub's
single last-seen world so the bot never crashes. All of these are counted in
`stats` and reported by check_replays.py.

Drop-in for bot/stub_tracker.StubTracker: update / legal_moves / record_move /
worlds / danger, plus danger_index() and size().
"""
from __future__ import annotations

from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess

from referee import FowBoard
from uniform_random import ObservationTracker
from tracker.fastvision import (PIECE_TYPES, ObsMasks, pawn_sensitive, slider_rays,
                                static_vision, vision)

DEFAULT_CAP = 20_000
TYPE_ATTR = {chess.PAWN: 'pawns', chess.KNIGHT: 'knights', chess.BISHOP: 'bishops',
             chess.ROOK: 'rooks', chess.QUEEN: 'queens', chess.KING: 'kings'}


def world_key(board):
    """Cheap exact identity of a world (board_fen() costs ~170 us)."""
    return (board.pawns, board.knights, board.bishops, board.rooks, board.queens,
            board.kings, board.occupied_co[chess.WHITE], board.castling_rights,
            board.ep_square, board.turn)


class _Ours:
    """Our piece bitboards — identical in every world, so computed once."""

    def __init__(self, board, side):
        ours = board.occupied_co[side]
        self.side = side
        self.occ = ours
        self.pawns = board.pawns & ours
        self.diag = (board.bishops | board.queens) & ours
        self.ortho = (board.rooks | board.queens) & ours
        self.static = static_vision(board.knights & ours, board.kings & ours, ours)

    def without(self, square):
        """Copy with the piece on `square` captured."""
        clone = object.__new__(_Ours)
        bit = ~(1 << square)
        clone.side = self.side
        clone.occ = self.occ & bit
        clone.pawns = self.pawns & bit
        clone.diag = self.diag & bit
        clone.ortho = self.ortho & bit
        # static vision only covers knights/king; recompute lazily by caller
        clone.static = None
        return clone


class ExactTracker:
    def __init__(self, side: bool, cap: int = DEFAULT_CAP, seed: int = 0,
                 time_budget: float | None = None, rebuild_beam: int = 2_000,
                 debug: bool = False):
        self.side = side
        self.debug = debug   # assert bitboard predictions == pushed boards (tests)
        self.cap = cap
        self.time_budget = time_budget
        self.rebuild_beam = rebuild_beam
        self.rng = random.Random(seed)
        self.obs = ObservationTracker(side)      # exact legal moves (tested code)
        self.worlds_ = [FowBoard()]
        self.expect = 'filter'                   # kind of the NEXT observation
        self.current = None
        self.history = []                        # ('obs', str) | ('move', uci)
        self.stats = {'updates': 0, 'capped': 0, 'truncated': 0, 'emptied': 0,
                      'rebuilt': 0, 'fallback': 0, 'sizes': [], 'times': []}
        self._danger_cache = None
        self._last_failed_rebuild = None
        self._turn_now = chess.WHITE   # side to move in every world of S

    @property
    def exact(self) -> bool:
        """True while S is provably the complete consistent set."""
        s = self.stats
        return not (s['capped'] or s['truncated'] or s['rebuilt'])

    # ------------------------------------------------------------ protocol
    def update(self, obs: str) -> None:
        started = time.perf_counter()
        self.obs.observe(obs)
        self.history.append(('obs', obs))
        # Side to move once this observation is absorbed: a filter never
        # changes it; an expansion (their move) makes it ours. Fallback worlds
        # must carry the same turn.
        if self.expect == 'expand':
            self._turn_now = self.side
        if self.expect == 'filter':
            new = self._filter(self.worlds_, obs)
            self.expect = 'expand'
        else:
            new = self._expand(self.worlds_, obs, deadline=None if self.time_budget is None
                               else started + self.time_budget)
        self.current = obs
        if not new:
            self.stats['emptied'] += 1
            # After a failed rebuild, retry the (expensive) history replay only
            # every few updates; in between, re-anchor on the stub world.
            if self._last_failed_rebuild is not None and \
                    self.stats['updates'] - self._last_failed_rebuild < 8:
                self.stats['fallback'] += 1
                new = [self._stub_world()]
            else:
                new = self._rebuild()
        if self.cap and len(new) > self.cap:
            self.stats['capped'] += 1
            new = self.rng.sample(new, self.cap)
        self.worlds_ = new
        self.stats['updates'] += 1
        self.stats['sizes'].append(len(new))
        self.stats['times'].append(time.perf_counter() - started)

    def legal_moves(self):
        return self.obs.legal_moves()

    def record_move(self, move) -> None:
        self.obs.record_move(move)
        self.history.append(('move', move.uci()))
        self.worlds_ = self._apply_ours(self.worlds_, move)
        self.expect = 'filter'
        self._turn_now = not self.side

    def worlds(self):
        """All of S with us to move (shared objects: callers must copy before
        pushing). A danger world, if any, is placed first so the planner's
        existing danger_index=0 convention force-includes it."""
        index = self.danger_index()
        out = list(self.worlds_)
        if index:
            out[0], out[index] = out[index], out[0]
        return out

    def danger_index(self):
        """Index into S of a world where our king is attacked right now
        (they threatened it last ply and we must respond), else None.
        Cached until S changes."""
        if self._danger_cache is not None and self._danger_cache[0] is self.worlds_:
            return self._danger_cache[1]
        found = None
        for i, world in enumerate(self.worlds_):
            king = world.king(self.side)
            if king is not None and world.attackers_mask(not self.side, king):
                found = i
                break
        self._danger_cache = (self.worlds_, found)
        return found

    def danger(self) -> bool:
        return self.danger_index() is not None

    def size(self) -> int:
        return len(self.worlds_)

    def world_keys(self):
        return {world_key(w) for w in self.worlds_}

    # ------------------------------------------------------------ steps
    def _apply_ours(self, worlds, move):
        out = []
        for world in worlds:
            # Our legal set is identical in every consistent world (all our
            # destinations are visible); the check only guards inconsistent
            # fallback worlds.
            if not world.is_pseudo_legal(move):
                continue
            child = world.copy(stack=False)
            child.push(move)
            out.append(child)
        if not out and worlds:
            # Fallback/stub world that cannot play our move: rebuild later.
            self.stats['emptied'] += 1
        return out

    def _content_ok(self, m, their_type, their_occ):
        visible = m.visible
        if their_occ & m.empty:
            return False
        for t in PIECE_TYPES:
            if their_type[t] & visible != m.their_type[t]:
                return False
        return True

    def _filter(self, worlds, obs):
        if not worlds:
            return []
        side = self.side
        m = ObsMasks(obs, side)
        ours = _Ours(worlds[0], side)
        if ours.occ != m.ours:
            return []
        out = []
        for w in worlds:
            theirs = w.occupied_co[not side]
            types = {t: getattr(w, TYPE_ATTR[t]) & theirs for t in PIECE_TYPES}
            if not self._content_ok(m, types, theirs):
                continue
            ep = w.ep_square if w.turn == side else None
            if vision(side, ours.pawns, ours.diag, ours.ortho, ours.occ, theirs,
                      ours.static, ep) == m.visible:
                out.append(w)
        return out

    def _expand(self, worlds, obs, deadline=None):
        if not worlds:
            return []
        side, them = self.side, not self.side
        m = ObsMasks(obs, side)
        base = _Ours(worlds[0], side)
        lost = base.occ & ~m.ours
        if m.ours & ~base.occ or bin(lost).count('1') > 1:
            return []  # our pieces cannot appear; at most one can be captured
        if lost:
            lost_sq = lost.bit_length() - 1
            ours_after = base.without(lost_sq)
            b = worlds[0]
            ours_after.static = static_vision(b.knights & ours_after.occ,
                                              b.kings & ours_after.occ, ours_after.occ)
            # Normal capture lands on lost_sq; en passant lands one rank behind it.
            ep_target = lost_sq - 8 if side else lost_sq + 8
            to_mask = (1 << lost_sq) | ((1 << ep_target) if 0 <= ep_target < 64 else 0)
        else:
            lost_sq, ours_after = None, base
            # Cannot land on a visible empty square, nor capture one of ours.
            to_mask = chess.BB_ALL & ~m.empty & ~base.occ

        # Squares where a change in THEIR occupancy can change what we see
        # (pawn part is occupancy-independent; slider rays are per parent).
        pawn_sens = pawn_sensitive(side, ours_after.pawns)
        a = ours_after

        order = list(range(len(worlds)))
        if deadline is not None:
            self.rng.shuffle(order)
        pending = {}   # key -> (parent, move[, debug prediction]); boards built lazily
        for count, wi in enumerate(order):
            if deadline is not None and count % 32 == 0 and time.perf_counter() > deadline:
                self.stats['truncated'] += 1
                break
            w = worlds[wi]
            theirs = w.occupied_co[them]
            types = {t: getattr(w, TYPE_ATTR[t]) & theirs for t in PIECE_TYPES}
            # Fast path: a move whose from/to squares are neither visible nor
            # sensitive leaves our vision and every visible square unchanged, so
            # its child passes iff the parent itself (unchanged) would pass.
            rays = slider_rays(a.diag, a.ortho, a.occ | theirs)
            insensitive = ~(rays | pawn_sens | m.visible)
            parent_ok = lost_sq is None and self._content_ok(m, types, theirs) and \
                vision(side, a.pawns, a.diag, a.ortho, a.occ, theirs, a.static,
                       None, rays) == m.visible
            # Necessary conditions from squares where this parent disagrees with
            # the new observation (safe over-approximations; checks below are exact):
            #  vacated: their visible piece is gone -> the move starts there
            #           (or it is a castling rook -> the king moves);
            #  appear:  a visible square shows an enemy piece the parent lacks
            #           -> the move ends there (or castling: rook lands there).
            vacated = 0
            appear = 0
            for t in PIECE_TYPES:
                vacated |= types[t] & m.visible & ~m.their_type[t]
                appear |= m.their_type[t] & ~types[t]
            king_bb = w.kings & theirs
            from_mask = chess.BB_ALL
            if vacated:
                from_mask = vacated
                if vacated & ROOK_HOMES[them]:
                    from_mask |= king_bb
            local_to = to_mask
            if appear:
                local_to &= appear | (CASTLE_KING_TARGETS[them]
                                      if appear & ROOK_CASTLE_TARGETS[them] else 0)
            for move in w.generate_pseudo_legal_moves(from_mask, local_to):
                if lost_sq is None:
                    if w.is_en_passant(move):
                        continue
                elif move.to_square != lost_sq and not w.is_en_passant(move):
                    continue  # landed on the ep target without capturing our pawn
                touched = (1 << move.from_square) | (1 << move.to_square)
                fast = lost_sq is None and touched & insensitive == touched
                if fast and not parent_ok:
                    # Unless the move is special (castling / double push changes
                    # more squares or sets ep), it inherits the parent's failure.
                    if not _special(move, types):
                        continue
                    fast = False
                child_types, child_theirs, child_ep, pt = _apply_theirs(
                    w, move, types, theirs, side)
                if not (fast and child_ep is None and not _is_castle(move, pt)):
                    if not self._content_ok(m, child_types, child_theirs):
                        continue
                    if vision(side, a.pawns, a.diag, a.ortho, a.occ, child_theirs,
                              a.static, child_ep) != m.visible:
                        continue
                # Mirrors python-chess push(): touched squares lose rights; a
                # king move clears the mover's whole back rank.
                castling = w.castling_rights & ~touched
                if pt == chess.KING:
                    castling &= ~(chess.BB_RANK_1 if them else chess.BB_RANK_8)
                key = (tuple(child_types[t] for t in PIECE_TYPES), castling, child_ep)
                if key in pending:
                    continue
                pending[key] = (w, move, (child_types, child_theirs, castling, child_ep)
                                if self.debug else None)

        # Build boards only for worlds that survive the cap (copy+push ~36 us each).
        keys = list(pending)
        if self.cap and len(keys) > self.cap:
            self.stats['capped'] += 1
            keys = self.rng.sample(keys, self.cap)
        out = []
        for key in keys:
            w, move, predicted = pending[key]
            child = w.copy(stack=False)
            child.push(move)
            if predicted is not None:
                self._assert_prediction(child, *predicted, ours_after)
            out.append(child)
        return out

    def _assert_prediction(self, child, types, theirs, castling, ep, ours):
        them = not self.side
        actual = {t: getattr(child, TYPE_ATTR[t]) & child.occupied_co[them]
                  for t in PIECE_TYPES}
        problems = []
        if actual != types:
            problems.append('types')
        if child.occupied_co[them] != theirs:
            problems.append('their occupancy')
        if child.occupied_co[self.side] != ours.occ:
            problems.append('our occupancy')
        if child.castling_rights != castling:
            problems.append(f'castling {child.castling_rights:x} vs {castling:x}')
        if child.ep_square != ep:
            problems.append(f'ep {child.ep_square} vs {ep}')
        if problems:
            raise AssertionError(f'bitboard prediction wrong ({", ".join(problems)}): '
                                 f'{child.fen()} after {child.peek()}')

    # ------------------------------------------------------------ recovery
    def _rebuild(self):
        """Replay the full history from the start position with a beam cap.
        Returns the surviving worlds, or the stub's single world as a last
        resort (never empty)."""
        self.stats['rebuilt'] += 1
        # Bounded: a rebuild must never cost the game on time.
        budget = 2.0 * (self.time_budget or 1.0)
        deadline = time.perf_counter() + budget
        saved_cap, self.cap = self.cap, self.rebuild_beam
        worlds, expect = [FowBoard()], 'filter'
        try:
            for kind, value in self.history:
                if time.perf_counter() > deadline:
                    worlds = []
                    break
                if kind == 'move':
                    worlds = self._apply_ours(worlds, chess.Move.from_uci(value))
                    expect = 'filter'
                    continue
                if expect == 'filter':
                    worlds = self._filter(worlds, value)
                    expect = 'expand'
                else:
                    worlds = self._expand(worlds, value, deadline=deadline)
                if not worlds:
                    break
        finally:
            self.cap = saved_cap
        if worlds:
            self._last_failed_rebuild = None
            return worlds
        self._last_failed_rebuild = self.stats['updates']
        self.stats['fallback'] += 1
        return [self._stub_world()]

    def _stub_world(self):
        from bot.stub_tracker import StubTracker
        stub = StubTracker(self.side)
        for kind, value in self.history:
            if kind == 'obs':
                stub.update(value)
        board = stub.worlds()[0]
        board.turn = self._turn_now
        board.ep_square = None
        return board


def _rank_squares(rank, files):
    return sum(1 << chess.square(f, rank) for f in files)


ROOK_HOMES = {chess.WHITE: _rank_squares(0, (0, 7)), chess.BLACK: _rank_squares(7, (0, 7))}
ROOK_CASTLE_TARGETS = {chess.WHITE: _rank_squares(0, (3, 5)),
                       chess.BLACK: _rank_squares(7, (3, 5))}
CASTLE_KING_TARGETS = {chess.WHITE: _rank_squares(0, (2, 6)),
                       chess.BLACK: _rank_squares(7, (2, 6))}


def _is_castle(move, pt):
    return pt == chess.KING and abs(move.to_square - move.from_square) == 2


def _special(move, types):
    """Castling or a pawn double push: changes squares beyond from/to, or sets
    an en passant square that can change our vision."""
    from_bb = 1 << move.from_square
    diff = abs(move.to_square - move.from_square)
    return (diff == 2 and types[chess.KING] & from_bb) or \
        (diff == 16 and types[chess.PAWN] & from_bb)


def _apply_theirs(board, move, types, theirs, side):
    """Their move on bitboards only. Returns (types, their_occ, ep_for_us,
    moved piece type). Our pieces are handled by the caller (capture inference)."""
    from_bb, to_bb = 1 << move.from_square, 1 << move.to_square
    pt = board.piece_type_at(move.from_square)
    child = dict(types)
    child[pt] &= ~from_bb
    child[move.promotion or pt] |= to_bb
    occ = (theirs & ~from_bb) | to_bb
    ep = None
    if pt == chess.KING and abs(move.to_square - move.from_square) == 2:
        rank = chess.square_rank(move.from_square)
        if move.to_square > move.from_square:
            rook_from, rook_to = chess.square(7, rank), chess.square(5, rank)
        else:
            rook_from, rook_to = chess.square(0, rank), chess.square(3, rank)
        child[chess.ROOK] = (child[chess.ROOK] & ~(1 << rook_from)) | (1 << rook_to)
        occ = (occ & ~(1 << rook_from)) | (1 << rook_to)
    elif pt == chess.PAWN and abs(move.to_square - move.from_square) == 16:
        ep = (move.from_square + move.to_square) // 2
    return child, occ, ep, pt
