"""Relaxed per-piece tracker: a description of the opponent's position that never
excludes the truth (sound over-approximation), unlike the capped exact set.

Each hidden opponent piece is a token (possible types, possible squares).
  opponent's unseen move:
     one of OUR pieces vanished at X -> exactly one token moved, onto X: the tokens that
       could capture on X get X added; every other token stays put
     otherwise -> every token's squares grow by its quiet moves (one piece moved, but
       we do not know which: the union is the safe relaxation)
     opponent blockers are ignored when sliding (safe); our pieces block
  our move: if it captures on X (a piece we could see), one token of that type on X is
     removed; if several could be there, the rest absorb its squares (safe)
  every observation: squares seen empty or holding our pieces are removed from every
     token; a seen opponent piece of type t on s removes s from tokens that cannot be t,
     and pins the token if only one candidate remains
  a pawn token that can reach its last rank also becomes N/B/R/Q
"""
from __future__ import annotations

import chess

TYPES = 'pnbrqk'


def _rays(sq, dirs, ours, allow_capture):
    out = set()
    f0, r0 = sq & 7, sq >> 3
    for df, dr in dirs:
        f, r = f0 + df, r0 + dr
        while 0 <= f < 8 and 0 <= r < 8:
            s = r * 8 + f
            if s in ours:
                if allow_capture:
                    out.add(s)
                break
            out.add(s)
            f += df; r += dr
    return out


DIAG = ((1, 1), (1, -1), (-1, 1), (-1, -1))
ORTH = ((1, 0), (-1, 0), (0, 1), (0, -1))
KNIGHT = ((1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1))
KINGD = DIAG + ORTH


def _steps(sq, deltas):
    f0, r0 = sq & 7, sq >> 3
    return {(r0 + dr) * 8 + f0 + df for df, dr in deltas if 0 <= f0 + df < 8 and 0 <= r0 + dr < 8}


class RelaxTracker:
    def __init__(self, side: bool):
        self.side = side                      # our colour
        self.opp = not side
        b = chess.Board()
        self.tokens = []
        for sq, pc in b.piece_map().items():
            if pc.color == self.opp:
                self.tokens.append([{pc.symbol().lower()}, {sq}])
        self.ours = {sq for sq, pc in b.piece_map().items() if pc.color == side}
        self.prev_obs = None

    # ---- move generation for an opponent token (relaxed) ----
    def _quiet(self, t, sq):
        ours = self.ours
        if t == 'n':
            return _steps(sq, KNIGHT) - ours
        if t == 'k':
            out = _steps(sq, KINGD) - ours
            home = 60 if self.opp == chess.BLACK else 4
            if sq == home:
                out |= {home + 2, home - 2} - ours
            return out
        if t == 'b':
            return _rays(sq, DIAG, ours, False)
        if t == 'r':
            out = _rays(sq, ORTH, ours, False)
            home = 56 if self.opp == chess.BLACK else 0
            if sq in (home, home + 7):        # castling moves the rook too
                out |= {home + 3 if sq == home else home + 5} - ours
            return out
        if t == 'q':
            return _rays(sq, DIAG + ORTH, ours, False)
        if t == 'p':
            d = -8 if self.opp == chess.BLACK else 8
            start = 6 if self.opp == chess.BLACK else 1
            out = set()
            if 0 <= sq + d < 64 and sq + d not in ours:
                out.add(sq + d)
                if sq >> 3 == start and sq + 2 * d not in ours:
                    out.add(sq + 2 * d)
            return out
        return set()

    def _captures_onto(self, t, sq, x):
        """Can a piece of type t on sq capture on x (our pieces block sliders)?"""
        ours = self.ours | {x}
        if t == 'n':
            return x in _steps(sq, KNIGHT)
        if t == 'k':
            return x in _steps(sq, KINGD)
        if t in 'brq':
            dirs = DIAG if t == 'b' else ORTH if t == 'r' else DIAG + ORTH
            return x in _rays(sq, dirs, ours, True)
        if t == 'p':
            d = -8 if self.opp == chess.BLACK else 8
            f = sq & 7
            return any(x == sq + d + df for df in (-1, 1) if 0 <= f + df < 8)
        return False

    def _promote(self, tok):
        last = range(0, 8) if self.opp == chess.BLACK else range(56, 64)
        if 'p' in tok[0] and tok[1] & set(last):
            tok[0] |= set('nbrq')

    # ---- updates ----
    def opponent_moved(self, captured_at=None, ep_land=None):
        """captured_at: square where one of our pieces vanished; ep_land: landing square
        when it was taken en passant. Returns False if no token could explain a capture
        (then every token is allowed onto the square, which stays safe)."""
        explained = True
        if captured_at is not None:
            # a normal capture lands on the square; when our pawn had just made a
            # two-square push, an en passant capture landing behind it is possible too
            any_cand = False
            for tok in self.tokens:
                add = set()
                for t in tok[0]:
                    for s in tok[1]:
                        if self._captures_onto(t, s, captured_at):
                            add.add(captured_at)
                        if ep_land is not None and t == 'p' and self._ep_ok(s, ep_land):
                            add.add(ep_land)
                if add:
                    tok[1] = tok[1] | add
                    any_cand = True
            if not any_cand:
                explained = False
                for tok in self.tokens:
                    tok[1] = tok[1] | {captured_at} | ({ep_land} if ep_land is not None else set())
        else:
            for tok in self.tokens:
                add = set()
                for t in tok[0]:
                    for s in tok[1]:
                        add |= self._quiet(t, s)
                tok[1] = tok[1] | add
        for tok in self.tokens:
            self._promote(tok)
        return explained

    def _ep_ok(self, s, land):
        d = -8 if self.opp == chess.BLACK else 8
        return (s & 7) in ((land & 7) - 1, (land & 7) + 1) and land == s + d + (land & 7) - (s & 7)

    def we_captured(self, x, typ):
        cand = [tok for tok in self.tokens if typ in tok[0] and x in tok[1]]
        if not cand:
            cand = [tok for tok in self.tokens if x in tok[1]] or self.tokens[:1]
        if len(cand) == 1:
            self.tokens.remove(cand[0])
            return
        squares = set().union(*(tok[1] for tok in cand)) - {x}
        types = set().union(*(tok[0] for tok in cand))
        self.tokens.remove(cand[0])
        for tok in cand[1:]:                  # any of them may be the survivor of any candidate
            tok[0], tok[1] = set(types), set(squares)

    def observe(self, obs: str):
        ours, seen_opp, seen_free = set(), {}, set()
        for sq, ch in enumerate(obs):
            if ch == '?':
                continue
            if ch == '-':
                seen_free.add(sq)
            elif ch.isupper() == self.side:       # our piece
                ours.add(sq)
            else:
                seen_opp[sq] = ch.lower()
        self.ours = ours
        for tok in self.tokens:
            tok[1] -= seen_free | ours
            tok[1] -= {s for s, t in seen_opp.items() if t not in tok[0]}
        for s, t in seen_opp.items():
            cand = [tok for tok in self.tokens if t in tok[0] and s in tok[1]]
            if len(cand) == 1:
                cand[0][1] = {s}
                cand[0][0] = {t}
        self.prev_obs = obs

    # ---- queries ----
    def contains(self, board: chess.Board) -> bool:
        """Can the true opponent pieces be matched one-to-one to tokens?"""
        pieces = [(sq, pc.symbol().lower()) for sq, pc in board.piece_map().items() if pc.color == self.opp]
        if len(pieces) > len(self.tokens):
            return False
        match = {}

        def try_assign(i, seen):
            sq, t = pieces[i]
            for j, tok in enumerate(self.tokens):
                if j in seen or t not in tok[0] or sq not in tok[1]:
                    continue
                seen.add(j)
                if j not in match or try_assign(match[j], seen):
                    match[j] = i
                    return True
            return False

        return all(try_assign(i, set()) for i in range(len(pieces)))

    def possible_squares(self):
        return set().union(*(tok[1] for tok in self.tokens)) if self.tokens else set()
