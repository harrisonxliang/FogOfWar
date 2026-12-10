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


PRUNE = dict(lmr_moves=2, lmr_base=1.0, lmr_div=1.75)     # 'LMR strong': regret 0.0016 vs exact at depth 5


def parse_stages(spec):
    """'0:all:all,3:12:128,5:4:64' -> [(depth, top moves or None, boards or None), ...]."""
    out = []
    for part in spec.split(','):
        d, k, n = part.split(':')
        out.append((int(d), None if k == 'all' else int(k), None if n == 'all' else int(n)))
    return out


def stage_values(boards, me, moves, depth, max_nodes=0):
    """Per board: (win prob for us, opponent gain in pawns) of each move after a `depth`-ply
    search (kernel root search, opponent's perspective as in leaf()); NaN where illegal."""
    from gt.solver import wp, KING
    from gt.rsearch import root_search, encode_moves, FLAGS_FAST
    enc = encode_moves(moves)
    V = np.full((len(boards), len(moves)), np.nan); G = np.zeros_like(V)
    for i, b in enumerate(boards):
        v, st, _, _ = root_search(b, not me, moves, depth, max_nodes=max_nodes, flags=FLAGS_FAST, enc=enc)
        ok = v > -1e299
        val = np.where(v >= KING, 0.0, np.where(v <= -KING, 1.0, wp(-v)))
        # gt.solver.wp(-q) = 1 / (1 + exp(q / CP_SCALE)) with CP_SCALE 250 (checked in stage_check)
        V[i, ok] = val[ok]
        G[i, ok] = np.where(v[ok] >= KING, 15.0, np.maximum(0.0, (v[ok] - st[ok]) / 100.0))
    return V, G


def rank_moves(V, G, w, moves, q, repeat_draws):
    """table[uci] = (cvar, mean, danger) over the boards where the move is legal."""
    table = {}
    for j, m in enumerate(moves):
        ok = ~np.isnan(V[:, j])
        if not ok.any():
            continue
        vals, ws = V[ok, j], w[ok]
        mean = float(vals @ ws / ws.sum()); risk = cvar(vals, ws, q)
        danger = float((G[ok, j] >= 2) @ ws / ws.sum())
        if m in repeat_draws:
            mean = risk = 0.5
        table[m.uci()] = (round(risk, 4), round(mean, 4), round(danger, 3))
    return table


def choose_staged(roots, weights, me, legal, q, repeat_draws, stages, rng, max_nodes=0):
    """Decision-level deepening: stage after stage, the best `top` moves so far (by CVaR,
    then mean) are searched `depth` plies deep on `boards` boards drawn by weight; the
    deepest stage decides. Returns (move, first-stage table, per-stage info)."""
    w_all = np.asarray(weights, float)
    cand = list(legal); first = None; info = []; table = {}
    for depth, top, n_boards in stages:
        if table:
            ranked = sorted(table, key=lambda u: (table[u][0], table[u][1], u), reverse=True)
            keep = set(ranked[:top]) if top else set(ranked)
            cand = [m for m in cand if m.uci() in keep]
        if n_boards and n_boards < len(roots):
            cnt = {}
            for i in rng.choice(len(roots), size=n_boards, p=w_all / w_all.sum()):
                cnt[int(i)] = cnt.get(int(i), 0) + 1
            idx = sorted(cnt); boards = [roots[i] for i in idx]; w = np.asarray([cnt[i] for i in idx], float)
        else:
            boards, w = roots, w_all
        t0 = time.monotonic()
        V, G = stage_values(boards, me, cand, depth, max_nodes)
        table = rank_moves(V, G, w, cand, q, repeat_draws)
        if first is None:
            first = table
        info.append({'depth': depth, 'moves': len(cand), 'boards': len(boards), 'secs': round(time.monotonic() - t0, 2),
                     'top': sorted(table.items(), key=lambda kv: (kv[1][0], kv[1][1]), reverse=True)[:3]})
    if not table:
        return None, first or {}, info
    best = max(table, key=lambda u: (table[u][0], table[u][1], u))
    return chess.Move.from_uci(best), first, info


def diverse_subset(boards, weights, side, k):
    """k representative boards (scenario reduction / weighted facility location).
    Similarity of two boards = number of opponent pieces on the same square with the same type.
    Greedily picks the board that most raises sum_j w_j * max_{i in S} sim(i, j), then gives each
    pick the weight of the boards closest to it, so total belief mass is kept and rare piece
    placements are still represented (with their own small weight)."""
    n = len(boards)
    w = np.asarray(weights, float)
    if n <= k:
        return list(range(n)), list(w)
    X = np.zeros((n, 64 * 6), np.float32)
    for i, b in enumerate(boards):
        for s, pc in b.piece_map().items():
            if pc.color != side:
                X[i, s * 6 + pc.piece_type - 1] = 1.0
    sim = X @ X.T                                       # n x n shared placements
    cur = np.full(n, -1.0)
    picks = []
    for _ in range(k):
        gain = (np.maximum(sim - cur[None, :], 0.0) * w[None, :]).sum(axis=1)
        gain[picks] = -1.0
        c = int(np.argmax(gain))
        picks.append(c)
        cur = np.maximum(cur, sim[c])
    assign = np.argmax(sim[picks], axis=0)               # nearest pick for every board (picks win ties to themselves)
    assign[picks] = np.arange(len(picks))
    mass = np.bincount(assign, weights=w, minlength=len(picks))
    return picks, list(mass)


def value_subset(boards, weights, side, moves, k, q=0.2, worst_top=8):
    """k representative boards chosen by what they mean for the decision: each board's vector of
    move values (depth-1 kernel root search) is clustered by weighted k-medoids (greedy facility
    location, L1 distance), then the worst board of each of the `worst_top` best moves (by CVaR)
    is added so a rare board where a good-looking move fails cannot be averaged away. Each pick
    gets the weight of the boards nearest to it. Returns (indices, weights)."""
    n = len(boards)
    w = np.asarray(weights, float)
    if n <= k:
        return list(range(n)), list(w)
    V, G = stage_values(boards, side, moves, 1)
    table = rank_moves(V, G, w, moves, q, set())
    Vf = np.where(np.isnan(V), np.nanmean(V, axis=0, keepdims=True), V)
    Vf = np.where(np.isnan(Vf), 0.5, Vf)
    D = np.abs(Vf[:, None, :] - Vf[None, :, :]).mean(axis=2)          # n x n
    cur = np.full(n, D.max() + 1.0)
    picks = []
    for _ in range(k):
        gain = (np.maximum(cur[None, :] - D, 0.0) * w[None, :]).sum(axis=1)
        gain[picks] = -1.0
        c = int(np.argmax(gain)); picks.append(c); cur = np.minimum(cur, D[c])
    ucis = [m.uci() for m in moves]
    for u in sorted(table, key=lambda u: (table[u][0], table[u][1]), reverse=True)[:worst_top]:
        col = V[:, ucis.index(u)]
        if np.all(np.isnan(col)):
            continue
        c = int(np.nanargmin(col))
        if c not in picks:
            picks.append(c)
    assign = np.argmin(D[picks], axis=0)
    assign[picks] = np.arange(len(picks))
    mass = np.bincount(assign, weights=w, minlength=len(picks))
    return picks, list(mass)


SHORTLIST_SF = [None]      # Stockfish process for --gt-shortlist union (gt.shortlist_check.SF)


def sf_mean_rank(roots, weights, me, legal, seed, n=16, depth=4):
    """Moves ranked by mean Stockfish win probability (depth-`depth` MultiPV, full board) over `n`
    boards drawn by weight; boards Stockfish cannot take (a king capturable) are skipped."""
    import math
    from gt.shortlist_check import ok_fen
    sf = SHORTLIST_SF[0]
    wa = np.asarray(weights, float)
    tot, cnt = {}, {}
    for i in np.random.default_rng(seed).choice(len(roots), size=n, p=wa / wa.sum()):
        f = ok_fen(roots[int(i)], me)
        if not f:
            continue
        for u, cp in sf.scores(f, depth).items():
            tot[u] = tot.get(u, 0.0) + 1.0 / (1.0 + math.exp(-max(-3000, min(3000, cp)) / 300.0))
            cnt[u] = cnt.get(u, 0) + 1
    ucis = {m.uci() for m in legal}
    return sorted((u for u in tot if u in ucis), key=lambda u: tot[u] / cnt[u], reverse=True)


LAST_GTCFR = None
TIMES = {}                 # per-stage seconds of the current move (logged in [lean-json] as 't')


def choose_gtcfr(roots, weights, me, legal, repeat_draws, seconds, leaf_depth, explore, seed, top=8, n_boards=64, diverse=False,
                 rng=None, q=1.0, leaf='kernel', sched=None, gadget=False, alt=None, v_prev=0.0, reuse=None,
                 blend=0.0, deadline=None, sf_shortlist=True, value_cap=0):
    """Obscuro-style decision (gt/gtcfr.py): a growing game tree over the boards, our moves
    shared across boards we cannot tell apart, theirs chosen knowing the board, solved by
    predictive CFR+. Each root move is worth its subgame's value against their best
    response; ties by the value against their average strategy, then by uci.
    Moves are ranked like the staged bot: CVaR_q over boards of the per-board value
    (against their best response), then the mean, then uci. The tree gets the `top` moves
    of the one-pass ranking (all boards, same CVaR rule) and `n_boards` boards drawn by
    weight (0 = all moves / all boards); tree growth is shared equally among them.
    table[uci] = (cvar, mean, root strategy, initial leaf)."""
    from gt.gtcfr import gtcfr
    cand, boards, w = list(legal), roots, list(weights)
    t_s = time.monotonic()
    if top and len(cand) > top:
        _, first = choose(roots, weights, me, legal, q, repeat_draws)
        safety = sorted(first, key=lambda u: (first[u][0], first[u][1], u), reverse=True)
        keep = safety[:top]
        if SHORTLIST_SF[0] is not None and sf_shortlist:   # union: half by mean Stockfish value, half by capture safety
            try:
                sfm = sf_mean_rank(roots, weights, me, legal, seed)
                keep = list(dict.fromkeys(sfm[:top // 2] + safety[:top - top // 2]))
                for u in sfm[top // 2:] + safety[top - top // 2:]:
                    if len(keep) >= top:
                        break
                    if u not in keep:
                        keep.append(u)
            except Exception as error:      # noqa: BLE001  fail open: safety shortlist
                print(f'[lean] Stockfish shortlist failed ({error})', file=sys.stderr, flush=True)
        keep = set(keep)
        cand = [m for m in cand if m.uci() in keep]
    TIMES['shortlist'] = round(time.monotonic() - t_s, 2); t_s = time.monotonic()
    if gadget:                                # Stage C: the given boards and prior, as they are
        n_boards = 0
        sched = dict(sched or {}, gadget=int(gadget), alt=alt, v_prev=v_prev, reuse=reuse)
    if n_boards and n_boards < len(roots):
        rng = rng or np.random.default_rng(seed)
        if diverse == 'value' and value_cap and len(roots) > value_cap:   # bounded cost: value-pick among value_cap draws
            wa = np.asarray(weights, float); cnt = {}
            for i in rng.choice(len(roots), size=value_cap, p=wa / wa.sum()):
                cnt[int(i)] = cnt.get(int(i), 0) + 1
            uniq = sorted(cnt)
            sub, w = value_subset([roots[i] for i in uniq], [float(cnt[i]) for i in uniq], me, list(legal), n_boards, q)
            idx = [uniq[j] for j in sub]; boards = [roots[i] for i in idx]
        elif diverse == 'value':
            idx, w = value_subset(roots, weights, me, list(legal), n_boards, q); boards = [roots[i] for i in idx]
        elif diverse:
            idx, w = diverse_subset(roots, weights, me, n_boards); boards = [roots[i] for i in idx]
        else:
            wa = np.asarray(weights, float)
            cnt = {}
            for i in rng.choice(len(roots), size=n_boards, p=wa / wa.sum()):
                cnt[int(i)] = cnt.get(int(i), 0) + 1
            idx = sorted(cnt); boards = [roots[i] for i in idx]; w = [float(cnt[i]) for i in idx]
    fixed = {m.uci(): 0.5 for m in repeat_draws}
    TIMES['boards'] = round(time.monotonic() - t_s, 2); t_s = time.monotonic()
    if deadline is not None:                  # the tree gets what is left of the move's budget
        seconds = max(0.3, deadline - time.monotonic())
    r = gtcfr(boards, w, me, cand, root_fixed=fixed, seconds=seconds, leaf_depth=leaf_depth,
              explore=explore, seed=seed, leaf=leaf, **(sched or {}))
    global LAST_GTCFR
    TIMES['tree'] = round(time.monotonic() - t_s, 2)
    LAST_GTCFR = (r, cand, list(w))           # diagnostics (gt/solver_check.py)
    V = r['board']; wv = np.asarray(w, float)
    table = {}
    for j, m in enumerate(cand):
        ok = ~np.isnan(V[:, j])
        if not ok.any():
            continue
        u = m.uci()
        vals, ws = V[ok, j], wv[ok]
        table[u] = (round(cvar(vals, ws, q), 4), round(float(vals @ ws / ws.sum()), 4), round(r['sigma'][u], 3),
                    round(r['leaf'][u], 4))
    if gadget:                                # Obscuro: play the top move of the gadget-solved strategy
        best = max(table, key=lambda u: (table[u][2], table[u][0], table[u][1], u))
    else:                                     # blend * mean + (1 - blend) * CVaR (blend 0 = CVaR, then mean)
        best = max(table, key=lambda u: (blend * table[u][1] + (1 - blend) * table[u][0], table[u][0], table[u][1], u))
    return chess.Move.from_uci(best), table, r['stats']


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


def carry_state(move, side):
    """Stage B: after playing `move` out of the last gtcfr tree (kept with keep=True), the boards
    after each of their possible replies, weighted by the tree's chance x their equilibrium
    probability of the reply. Returns {board key: [fields, mass]} or None."""
    from gt.gtcfr import carry
    if LAST_GTCFR is None:
        return None
    r, cand, _ = LAST_GTCFR
    ucis = [m.uci() for m in cand]
    if move.uci() not in ucis:
        return None
    got = carry(ucis.index(move.uci()))
    if got is None or not len(got[1]):
        return None
    _, mass, fields, val, node = got
    out = {}
    for f, m, v, nd in zip(fields, mass, val, node):
        k = f[:9].tobytes()                   # pieces, colours, castling (turn / ep ignored)
        e = out.setdefault(k, [f, 0.0, 0.0, 0.0, -1, -1.0])
        e[1] += float(m)
        if nd >= 0 and float(m) > e[5]:        # old-tree node to reuse: the most probable one
            e[4], e[5] = int(nd), float(m)
        if not np.isnan(v):                    # mass-weighted old-tree value (Stage C alternate value)
            e[2] += (float(m) + 1e-12) * float(v); e[3] += float(m) + 1e-12
    CARRY_VPREV[0] = float(r['q'].get(move.uci(), 0.0))
    return out


CARRY_VPREV = [0.0]


def gadget_roots(roots, ws, carried, tracker, side, obs, min_boards=256, max_carried=512):
    """Stage C root (Obscuro §C.1): the boards carried from the last tree that are still
    possible (largest carried mass first, at most max_carried), topped up with the usual roots
    (largest weight first) to min_boards. Prior = 1/2 carried mass + 1/2 uniform; alternate value
    = the board's value in the old tree (NaN = new board: the kernel uses max(eval, v_prev)).
    Returns (boards, prior, alt, v_prev, info)."""
    from tracker.cpp_tracker import board_from_fields
    from referee import observation
    keep = []
    if carried:
        keys = {row[:9].tobytes() for row in tracker.dump_fields()} if tracker.exact else None
        for k, (f, m, vm, mm, nd, _) in carried.items():
            if keys is not None and k not in keys:
                continue
            b = board_from_fields(f); b.turn = side
            if keys is None and observation(b, side) != obs:
                continue
            keep.append((b, m, vm / mm if mm > 0 else float('nan'), nd))
        keep.sort(key=lambda t: -t[1])
        keep = keep[:max_carried]
    out_b, mass, alt, nodes, seen = [], [], [], [], set()
    for b, m, a, nd in keep:
        if b.board_fen() in seen:
            continue
        seen.add(b.board_fen()); out_b.append(b); mass.append(m); alt.append(a); nodes.append(nd)
    for i in np.argsort(-np.asarray(ws, float), kind='stable'):
        if len(out_b) >= min_boards and keep:
            break
        b = roots[int(i)]
        if b.board_fen() in seen:
            continue
        seen.add(b.board_fen()); out_b.append(b); mass.append(0.0); alt.append(float('nan')); nodes.append(-1)
    mass = np.asarray(mass, float); n = len(out_b)
    if mass.sum() > 0:
        prior = 0.5 * mass / mass.sum() + 0.5 / n
    else:
        prior = np.full(n, 1.0 / n)
    v_prev = CARRY_VPREV[0] if keep else 0.0
    GADGET_REUSE[0] = nodes if keep else None
    return out_b, list(prior), alt, v_prev, {'carried': len(keep), 'gadget_boards': n}


GADGET_REUSE = [None]      # old-tree node per gadget root (tree reuse), set by gadget_roots


def apply_carry(roots, ws, carried, tracker, side, obs, mix):
    """Stage B root weights: the carried boards that the tracker still allows (or, once the
    tracker is inexact, that match what we see), weighted by their carried mass, take 1 - mix
    of the weight; the usual roots (belief / uniform / relaxed, check multiplier) take mix.
    Returns (roots, weights, info)."""
    from tracker.cpp_tracker import board_from_fields
    from referee import observation
    from gt.gtcfr import STATS  # noqa: F401
    keys = {row[:9].tobytes() for row in tracker.dump_fields()} if tracker.exact else None
    keep = []
    for k, (f, m) in carried.items():
        if keys is not None:
            if k not in keys:
                continue
            b = board_from_fields(f); b.turn = side
        else:
            b = board_from_fields(f); b.turn = side
            if observation(b, side) != obs:
                continue
        keep.append((b, m))
    if not keep:
        return roots, ws, {'carried': 0}
    tot_c = sum(m for _, m in keep)
    tot_b = float(sum(ws))
    merged = {}
    for b, m in keep:
        merged[b.board_fen()] = [b, (1.0 - mix) * m / tot_c]
    for b, w in zip(roots, ws):
        e = merged.setdefault(b.board_fen(), [b, 0.0])
        e[1] += mix * w / tot_b
    out_b = [e[0] for e in merged.values()]
    out_w = [e[1] * 512.0 for e in merged.values()]            # same scale as draw counts
    return out_b, out_w, {'carried': len(keep), 'carried_mass': round(tot_c, 4)}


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
    ap.add_argument('--stages', default='',
                    help="decision-level deepening, e.g. '0:all:all,3:12:128,5:4:64' (depth:top moves:boards); "
                         "empty = the one-pass leaf below")
    ap.add_argument('--max-nodes', type=int, default=0, help='node cap per board and stage (0 = none)')
    ap.add_argument('--prior-cap', type=float, default=0.0,
                    help='share of the tracker cap kept by belief score, the rest uniform (0 = uniform cap, old rule)')
    ap.add_argument('--solver', default='', help="'gtcfr' = growing-tree equilibrium search (gt/gtcfr.py)")
    ap.add_argument('--gt-secs', type=float, default=6.0, help='gtcfr: most seconds per move')
    ap.add_argument('--gt-leaf-depth', type=int, default=2, help='gtcfr: kernel search depth at the leaves')
    ap.add_argument('--gt-explore', type=float, default=0.25, help='gtcfr: exploration share of tree growth')
    ap.add_argument('--gt-top', type=int, default=8, help='gtcfr: moves given to the tree (0 = all)')
    ap.add_argument('--gt-leaf', default='kernel', choices=('kernel', 'sf'),
                    help='gtcfr leaves: kernel search (--gt-leaf-depth) or Stockfish depth-1 MultiPV per expansion')
    ap.add_argument('--stockfish', default=str(ROOT / 'third_party/stockfish/linux/stockfish'),
                    help='Stockfish binary for --gt-leaf sf')
    ap.add_argument('--gt-sched', default='', choices=('', 'obscuro'),
                    help="gtcfr schedule: '' = one thread, 80%% growth / 20%% CFR, averaged strategy; 'obscuro' = CFR "
                         "and growth in two threads, last 25%% of the budget CFR only, last iterate")
    ap.add_argument('--gt-explore-rule', default='rr', choices=('rr', 'obscuro'),
                    help="gtcfr growth: 'rr' = --gt-top shortlist grown round robin + eps exploration; 'obscuro' = all "
                         "legal moves, Obscuro's exploring rule (1/2 support-uniform + 1/2 PUCT with variance), pure init")
    ap.add_argument('--gt-carry', type=float, default=-1.0,
                    help='Stage B: weight the root by the last tree (chance x their equilibrium reply '
                         'probabilities); the value is the share left to the usual weights (-1 = off)')
    ap.add_argument('--gt-opp-sets', action='store_true', help='gtcfr Stage A: opponent information sets')
    ap.add_argument('--gt-reuse', action='store_true', help='gtcfr: start from the old subtree of each carried board (with --gt-gadget)')
    ap.add_argument('--gt-gadget', action='store_true',
                    help='gtcfr Stage C: root = carried boards (+ top-up), Resolve/Maxmargin gadget, play the top move')
    ap.add_argument('--gt-clock', action='store_true',
                    help='gtcfr: whole-move budget min(gt_secs + 2, (remaining + 30 inc) / 40, remaining / 8); '
                         'Stockfish shortlist only when the budget is >= 3 s; value boards picked among 128 draws; '
                         'tree search down to 8 s on the clock')
    ap.add_argument('--gt-blend', type=float, default=0.0,
                    help='gtcfr move choice: rank by blend * mean + (1 - blend) * CVaR over boards (0 = CVaR first)')
    ap.add_argument('--gt-shortlist', default='safety', choices=('safety', 'union'),
                    help="gtcfr moves: 'safety' = top --gt-top by capture-only CVaR; 'union' = half by mean Stockfish "
                         "value over 16 boards (depth 4) + half by capture safety")
    ap.add_argument('--gt-value-boards', action='store_true',
                    help='gtcfr: pick the tree boards by their move values (k-medoids) + each top move\'s worst board')
    ap.add_argument('--gt-sf-depth', type=int, default=1, help='gtcfr: Stockfish MultiPV depth at the leaves')
    ap.add_argument('--gt-diverse', action='store_true',
                    help='gtcfr: pick the tree boards by weighted coverage of opponent placements (else draw by weight)')
    ap.add_argument('--gt-boards', type=int, default=64, help='gtcfr: boards in the tree, drawn by weight (0 = all)')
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
    try:
        inc = float(header[2])
    except (IndexError, ValueError):
        inc = 2.0
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import make_weighter
    from bot.breadth import mixture_boards
    from referee import FowBoard
    import gt.solver  # noqa: F401  (load the C++ kernel during init)
    from gt.relax_tracker import RelaxStream
    tracker = CppTracker(side, cap=100_000, seed=args.seed, time_budget=1.5)
    stages = parse_stages(args.stages) if args.stages else None
    if stages:
        from gt.rsearch import set_prune
        set_prune(**PRUNE)
    relax = RelaxStream(side) if args.relax > 0 else None
    weighter = make_weighter(args.belief, side)
    weighter.topk, weighter.topk_random = True, 128
    rng = np.random.default_rng(args.seed)
    if args.solver == 'gtcfr' and args.gt_leaf == 'sf':
        from gt.gtcfr import sf_start
        if not sf_start(args.stockfish):                 # fail open: kernel leaves
            print(f'[lean] Stockfish failed to start ({args.stockfish}); kernel leaves', file=sys.stderr, flush=True)
            args.gt_leaf = 'kernel'
    if args.solver == 'gtcfr' and args.gt_shortlist == 'union':
        try:
            from gt.shortlist_check import SF
            SHORTLIST_SF[0] = SF(args.stockfish)
        except Exception as error:              # noqa: BLE001  fail open: safety shortlist
            print(f'[lean] shortlist Stockfish failed to start ({error})', file=sys.stderr, flush=True)
    print('ready', flush=True)

    seen = {}            # (observation, uci) -> times played under that observation
    carried = None       # Stage B: {board key: [fields, mass]} from the last tree
    prev_vis_check = False
    last_obs = ''
    t_obs = 0.0
    for raw in sys.stdin:
        line = raw.strip()
        if len(line) == 64 and set(line) <= OBS_CHARS:
            t_o = time.monotonic()
            last_obs = line
            if weighter is not None:
                try:
                    weighter.observe(line)
                    if args.prior_cap > 0:      # the tracker's cap keeps the most believed boards
                        tracker.set_prior(weighter.log_marginals(), 1.0 - args.prior_cap)
                except Exception as error:      # noqa: BLE001  fail open
                    print(f'[lean] belief failed ({error}); uniform from now', file=sys.stderr, flush=True)
                    weighter = None
                    tracker.set_prior(None)
            tracker.update(line)
            if relax is not None:
                relax.update(line)
            t_obs += time.monotonic() - t_o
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
        budget = None
        if args.gt_clock:                     # whole-move budget from clock and increment
            budget = min(args.gt_secs + 2.0, (remaining + 30.0 * inc) / 40.0, remaining / 8.0)
        mult = args.check_mult_after if prev_vis_check else args.check_mult
        TIMES.clear(); TIMES['obs'] = round(t_obs, 2); t_obs = 0.0
        roots, ws, info = make_roots(tracker, weighter, relax, side, last_obs, n_roots, args.uniform,
                                     args.relax, rng, args.score_cap, check_mult=mult)
        TIMES['roots'] = round(time.monotonic() - t0, 2)
        galt, gvprev = None, 0.0
        if args.gt_gadget and args.solver == 'gtcfr':
            try:
                roots, ws, galt, gvprev, cinfo = gadget_roots(roots, ws, carried, tracker, side, last_obs)
                info.update(cinfo)
            except Exception as error:          # noqa: BLE001  fail open: usual roots, no alternate values
                print(f'[lean] gadget roots failed ({error})', file=sys.stderr, flush=True)
            carried = None
        if carried is not None:
            try:
                roots, ws, cinfo = apply_carry(roots, ws, carried, tracker, side, last_obs, args.gt_carry)
                info.update(cinfo)
            except Exception as error:          # noqa: BLE001  fail open: usual weights
                print(f'[lean] carry failed ({error})', file=sys.stderr, flush=True)
            carried = None
        prev_vis_check = visible_check(last_obs, side)
        repeat_draws = {m for m in legal if seen.get((last_obs, m.uci()), 0) >= 2}
        deep = {}
        if args.solver == 'gtcfr' and (remaining > 20 or (budget is not None and remaining > 8)):
            secs = min(args.gt_secs, max(0.3, remaining / 25.0))
            ckw = {}
            if budget is not None:
                ckw = dict(deadline=t0 + budget - 0.15, sf_shortlist=budget >= 3.0, value_cap=128)
                secs = budget
            sched = dict(threads=True, final_frac=0.25, last_iterate=True) if args.gt_sched == 'obscuro' else {}
            if args.gt_explore_rule == 'obscuro':
                sched['explore_mode'] = 1
            if args.gt_sf_depth != 1:
                sched['sf_depth'] = args.gt_sf_depth
            if args.gt_opp_sets:
                sched['opp_sets'] = True
            if args.gt_carry >= 0 or args.gt_gadget:
                sched['keep'] = True
            move, table, st = choose_gtcfr(roots, ws, side, legal, repeat_draws, secs, args.gt_leaf_depth,
                                           args.gt_explore, int(rng.integers(1 << 31)),
                                           top=0 if args.gt_explore_rule == 'obscuro' else args.gt_top,
                                           n_boards=args.gt_boards,
                                           diverse='value' if args.gt_value_boards else args.gt_diverse, rng=rng, q=args.risk,
                                           leaf=args.gt_leaf, sched=sched or None,
                                           gadget=args.gt_gadget and galt is not None, alt=galt, v_prev=gvprev,
                                           reuse=GADGET_REUSE[0] if args.gt_reuse else None, blend=args.gt_blend,
                                           **ckw)
            table = dict(sorted(table.items(), key=lambda kv: -kv[1][0])[:8])
            deep = {'gtcfr': st, 'gt_secs': round(secs, 2)}
        elif args.solver == 'gtcfr':
            move, table = choose(roots, ws, side, legal, args.risk, repeat_draws)
            deep = {'low_clock': True}
        elif stages and remaining > 60:       # low clock: fall back to the one-pass stage
            move, table, deep_info = choose_staged(roots, ws, side, legal, args.risk, repeat_draws, stages, rng, args.max_nodes)
            deep = {'stages': deep_info}
        elif stages:
            move, table, deep_info = choose_staged(roots, ws, side, legal, args.risk, repeat_draws, stages[:1], rng)
            deep = {'stages': deep_info, 'low_clock': True}
        else:
            move, table = choose(roots, ws, side, legal, args.risk, repeat_draws)
        if move is not None and not stages and not args.solver and args.deep_top > 0 and remaining > 20:
            move, deep = deep_check(roots, ws, side, legal, args.risk, repeat_draws, table, move, rng,
                                    args.deep_top, args.deep_boards)
        if move is None:
            move = legal[0]
        seen[(last_obs, move.uci())] = seen.get((last_obs, move.uci()), 0) + 1
        if (args.gt_carry >= 0 or args.gt_gadget) and 'gtcfr' in deep:
            try:
                carried = carry_state(move, side)
            except Exception as error:          # noqa: BLE001
                print(f'[lean] carry state failed ({error})', file=sys.stderr, flush=True)
                carried = None
        tracker.record_move(move)
        if relax is not None:
            relax.record_move(move)
        if weighter is not None:
            weighter.record_move(move.uci())
        print('move ' + move.uci(), flush=True)
        print('[lean-json] ' + json.dumps({'move': move.uci(), 'roots': len(roots), 'S': tracker.size(),
                                           'secs': round(time.monotonic() - t0, 2), 'relaxed': info['relaxed'], 'check_boards': info['check_boards'], 'mult': mult, 't': dict(TIMES), **deep, 'table': table}),
              file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
