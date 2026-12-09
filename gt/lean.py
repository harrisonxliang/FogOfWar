#!/usr/bin/env python3
"""Lean fog-of-war bot: many possible boards, exact capture outcomes, one explicit
attitude to risk.

Each move:
  1. possible boards: the exact tracker's consistent set; draw --roots boards, half
     weighted by the belief model, half uniform over the whole set (guards the
     belief model's blind spots); once that set has been capped (the true board may
     have been dropped), --relax of the boards come from the relaxed tracker, which
     never excludes the truth; duplicates merged into weights
  2. for every legal move, on every board: the position after our move with the
     opponent to move, scored by the C++ capture search + evaluation and converted
     to win probability (our king capturable = 0, their king captured = 1)
  3. score each move by CVaR_q over boards: the weighted mean of its worst q share
     of outcomes. q = 1 is the plain expectation (risk-neutral); small q judges a
     move by its bad cases (pessimistic). Ties broken by the expectation.
  4. a move that would repeat a position for the third time is worth a draw (0.5)
  5. the top --deep-top moves are re-checked on --deep-boards boards with a 2-ply
     opponent search: boards where the move lets our king be taken by force (a quiet
     check with no escape) count as lost; if any board is marked, every move is
     re-checked (4 s cap) and the best on those boards is played

Protocol: the arena's (fow / colour base inc / ready / observations / clock).

    python gt/lean.py --risk 0.2 --roots 256
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chess  # noqa: E402
import numpy as np  # noqa: E402

OBS_CHARS = frozenset('?-PNBRQKpnbrqk')


def cvar(values, weights, q):
    """Weighted mean of the worst q share of values."""
    order = np.argsort(values, kind='stable')
    v, w = values[order], weights[order] / weights.sum()
    if q >= 1.0:
        return float(v @ w)
    cum = np.cumsum(w)
    take = np.clip(q - (cum - w), 0, w)            # weight of each value inside the tail
    return float(v @ take / q)


def leaf(z, me):
    """(win probability for us, opponent's best capture gain in pawns) after our move."""
    from gt.solver import wp, KING
    from bot.cpp_search import cpp_search, cpp_eval
    if z.king(not me) is None:
        return 1.0, 0.0
    if z.king(me) is None:
        return 0.0, 15.0
    q = cpp_search(z, not me, 0)
    if q >= KING:
        return 0.0, 15.0
    return float(wp(-q)), max(0.0, (q - cpp_eval(z, not me, False)) / 100.0)


def choose(roots, weights, me, legal, q, repeat_draws):
    """Best move by (CVaR_q, mean). table[uci] = (cvar, mean, share of boards where the
    opponent then wins >= 2 pawns or our king)."""
    weights = np.asarray(weights, float)
    best, best_key, table = None, None, {}
    for m in legal:
        vals, gains, ws = [], [], []
        for b, w in zip(roots, weights):
            if not b.is_pseudo_legal(m):
                continue
            b.push(m)
            v, g = leaf(b, me)
            b.pop()
            vals.append(v); gains.append(g); ws.append(w)
        if not vals:
            continue
        vals, ws = np.asarray(vals), np.asarray(ws)
        mean = float(vals @ ws / ws.sum())
        risk = cvar(vals, ws, q)
        danger = float((np.asarray(gains) >= 2) @ ws / ws.sum())
        if m in repeat_draws:
            mean = risk = 0.5
        key = (round(risk, 6), round(mean, 6), m.uci())
        table[m.uci()] = (round(risk, 4), round(mean, 4), round(danger, 3))
        if best_key is None or key > best_key:
            best, best_key = m, key
    return best, table


def visible_check(obs, side):
    """Does an opponent piece we can see check our king? Unknown squares count as blockers."""
    b = chess.Board(None)
    for sq, ch in enumerate(obs):
        if ch == '?':
            b.set_piece_at(sq, chess.Piece(chess.PAWN, side))
        elif ch != '-':
            b.set_piece_at(sq, chess.Piece.from_symbol(ch))
    k = b.king(side)
    return k is not None and b.is_attacked_by(not side, k)


def template_from_obs(obs, side, ref):
    """A board holding exactly our pieces as observed (the tracker's board may be a wrong
    guess after a fallback); our castling rights from `ref` if trusted, else from home squares."""
    from referee import FowBoard
    b = FowBoard(); b.clear()
    for sq, ch in enumerate(obs):
        if ch not in '?-' and ch.isupper() == side:
            b.set_piece_at(sq, chess.Piece.from_symbol(ch))
    b.turn = side
    if ref is not None:
        b.castling_rights = ref.castling_rights & b.occupied_co[side]
    else:
        b.castling_rights = chess.BB_CORNERS
        b.castling_rights = b.clean_castling_rights() & b.occupied_co[side]
    return b


def in_check(board, side):
    k = board.king(side)
    return k is not None and board.is_attacked_by(not side, k)


def _deep_pass(sub, me, q, repeat_draws, ranked, deadline):
    """(flags, keys) for the moves in `ranked` on boards `sub`; None if past deadline."""
    from gt.solver import KING
    from bot.cpp_search import cpp_search
    flags, keys = {}, {}
    for u in ranked:
        if time.monotonic() > deadline:
            return None
        m = chess.Move.from_uci(u)
        vals, ws, hit = [], [], 0.0
        for b, c in sub:
            if not b.is_pseudo_legal(m):
                continue
            b.push(m)
            v, _ = leaf(b, me)
            if v > 0 and b.king(not me) is not None and cpp_search(b, not me, 2) >= KING:
                v = 0.0; hit += c
            b.pop()
            vals.append(v); ws.append(c)
        if not vals:
            continue
        vals, ws = np.asarray(vals), np.asarray(ws, float)
        mean, risk = float(vals @ ws / ws.sum()), cvar(vals, ws, q)
        if m in repeat_draws:
            mean = risk = 0.5
        flags[u] = round(hit / ws.sum(), 3)
        keys[u] = (round(risk, 6), round(mean, 6), u)
    return flags, keys


def deep_check(roots, weights, me, legal, q, repeat_draws, table, best, rng, top=6, n_boards=64, budget=4.0):
    """Second pass against forced king loss the capture-only leaf cannot see (e.g. a
    quiet check with no escape). On `n_boards` boards drawn by weight, a 2-ply opponent
    search (they move, we reply, they capture) marks boards where a move loses the king
    by force; those count as 0. The `top` moves by (CVaR, mean) are checked first; if
    none is marked the first pass's choice stands; otherwise every move is checked
    (time permitting) and the best by (CVaR, mean) on these boards is played."""
    t0 = time.monotonic()
    ranked = sorted(table, key=lambda u: (table[u][0], table[u][1], u), reverse=True)
    w = np.asarray(weights, float)
    cnt = {}
    for i in rng.choice(len(roots), size=n_boards, p=w / w.sum()):
        cnt[int(i)] = cnt.get(int(i), 0) + 1
    sub = [(roots[i], c) for i, c in cnt.items()]
    first = _deep_pass(sub, me, q, repeat_draws, ranked[:top], t0 + budget)
    info = {'deep_secs': 0.0, 'deep_ext': False}
    if first is None or not any(first[0].values()):
        info['deep_secs'] = round(time.monotonic() - t0, 2)
        return best, info
    flags, keys = first
    rest = _deep_pass(sub, me, q, repeat_draws, ranked[top:], t0 + budget)
    if rest is not None:
        flags.update(rest[0]); keys.update(rest[1]); info['deep_ext'] = True
    info.update({'deep_flags': {u: f for u, f in flags.items() if f}, 'deep_secs': round(time.monotonic() - t0, 2)})
    pick = max(keys, key=lambda u: keys[u])
    return chess.Move.from_uci(pick), info


def make_roots(tracker, weighter, relax, side, obs, n_roots, uniform, relax_share, rng, score_cap=1536,
               check_mult=1.0):
    """Possible boards to evaluate, merged into (boards, weights).
    From the exact tracker's set: belief-weighted and uniform draws. Once that set has
    ever been capped or truncated (the true board may be gone), a relax_share of the
    boards is drawn from the relaxed tracker instead, which always allows the truth."""
    from bot.breadth import mixture_boards
    from referee import FowBoard
    allw = tracker.worlds()
    worlds, lw = allw, None
    if weighter is not None and len(allw) > 1:
        try:
            worlds, lw, _ = weighter.score_worlds(allw, rng, max_scored=score_cap)
        except Exception as error:      # noqa: BLE001
            print(f'[lean] scoring failed ({error})', file=sys.stderr, flush=True)
            worlds, lw = allw, None
    from referee import observation
    w0 = FowBoard(allw[0].fen()); w0.turn = side
    junk = observation(w0, side) != obs     # tracker fell back to a guessed board that contradicts what we see
    n_rel = 0
    if relax is not None:
        n_rel = n_roots if junk else (int(round(relax_share * n_roots)) if not tracker.exact else 0)
    rel = []
    if n_rel:
        rel = relax.sample(n_rel, rng, template_from_obs(obs, side, None if junk else w0), obs)
    if junk and rel:
        draws = []
        n_ex = 0
    else:
        n_ex = n_roots - len(rel)
        draws = mixture_boards(worlds, lw, allw, n_ex, uniform, rng) if len(allw) > 1 else [allw[0]] * max(1, n_ex)
    cnt = {}
    for b in list(draws) + rel:
        cnt.setdefault(b.board_fen(), [b, 0])[1] += 1
    roots, ws, n_chk = [], [], 0
    for b, c in cnt.values():
        x = FowBoard(b.fen()); x.turn = side
        if in_check(x, side):              # the opponent's last move gave check on this board
            c *= check_mult; n_chk += 1
        roots.append(x); ws.append(c)
    return roots, ws, {'relaxed': len(rel), 'check_boards': n_chk, 'junk': junk}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--risk', type=float, default=1.0, help='CVaR share q in (0, 1]; 1 = risk-neutral')
    ap.add_argument('--roots', type=int, default=256, help='boards drawn per move')
    ap.add_argument('--uniform', type=float, default=0.5, help='share of boards drawn uniformly')
    ap.add_argument('--relax', type=float, default=0.25,
                    help='share of boards from the relaxed tracker once the exact set was capped (0 = off)')
    ap.add_argument('--check-mult', type=float, default=3.0,
                    help='weight of boards where the opponent just gave check (arena players play an available '
                         'hidden check 16%% of the time vs 5%% for a random move)')
    ap.add_argument('--check-mult-after', type=float, default=8.0,
                    help='the same right after a check we could see (40%% played)')
    ap.add_argument('--deep-top', type=int, default=6, help='moves re-checked by the 2-ply king-threat pass (0 = off)')
    ap.add_argument('--deep-boards', type=int, default=64)
    ap.add_argument('--belief', default=str(ROOT / 'belief/B_capmark_int8.onnx'))
    ap.add_argument('--score-cap', type=int, default=1536)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    if sys.stdin.readline().strip().lower() != 'fow':
        return
    header = sys.stdin.readline().split()
    side = header[0].lower() == 'w'
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import make_weighter
    from bot.breadth import mixture_boards
    from referee import FowBoard
    import gt.solver  # noqa: F401  (load the C++ kernel during init)
    from gt.relax_tracker import RelaxStream
    tracker = CppTracker(side, cap=100_000, seed=args.seed, time_budget=1.5)
    relax = RelaxStream(side) if args.relax > 0 else None
    weighter = make_weighter(args.belief, side)
    weighter.topk, weighter.topk_random = True, 128
    rng = np.random.default_rng(args.seed)
    print('ready', flush=True)

    seen = {}            # (observation, uci) -> times played under that observation
    prev_vis_check = False
    last_obs = ''
    for raw in sys.stdin:
        line = raw.strip()
        if len(line) == 64 and set(line) <= OBS_CHARS:
            last_obs = line
            tracker.update(line)
            if relax is not None:
                relax.update(line)
            try:
                weighter.observe(line)
            except Exception as error:      # noqa: BLE001  fail open
                print(f'[lean] belief failed ({error}); uniform from now', file=sys.stderr, flush=True)
                weighter = None
            continue
        try:
            remaining = float(line)
        except ValueError:
            continue
        t0 = time.monotonic()
        legal = [m if isinstance(m, chess.Move) else chess.Move.from_uci(str(m)) for m in tracker.legal_moves()]
        if not legal:
            return
        n_roots = args.roots if remaining > 30 else max(16, args.roots // 4)
        mult = args.check_mult_after if prev_vis_check else args.check_mult
        roots, ws, info = make_roots(tracker, weighter, relax, side, last_obs, n_roots, args.uniform,
                                     args.relax, rng, args.score_cap, check_mult=mult)
        prev_vis_check = visible_check(last_obs, side)
        repeat_draws = {m for m in legal if seen.get((last_obs, m.uci()), 0) >= 2}
        move, table = choose(roots, ws, side, legal, args.risk, repeat_draws)
        deep = {}
        if move is not None and args.deep_top > 0 and remaining > 20:
            move, deep = deep_check(roots, ws, side, legal, args.risk, repeat_draws, table, move, rng,
                                    args.deep_top, args.deep_boards)
        if move is None:
            move = legal[0]
        seen[(last_obs, move.uci())] = seen.get((last_obs, move.uci()), 0) + 1
        tracker.record_move(move)
        if relax is not None:
            relax.record_move(move)
        if weighter is not None:
            weighter.record_move(move.uci())
        print('move ' + move.uci(), flush=True)
        print('[lean-json] ' + json.dumps({'move': move.uci(), 'roots': len(roots), 'S': tracker.size(),
                                           'secs': round(time.monotonic() - t0, 2), 'relaxed': info['relaxed'], 'check_boards': info['check_boards'], 'mult': mult, **deep, 'table': table}),
              file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
