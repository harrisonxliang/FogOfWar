"""Stage 1 information-set solver for fog-of-war chess (new structure, not v14's planner).

One decision = a small two-player zero-sum game solved for equilibrium:

  root states s (our possible boards, weight w_s: half belief-weighted, half uniform)
    -> our move a1 (one choice for all states: we cannot tell them apart)
    -> opponent reply r (chosen knowing s: the "assume they know" default)
    -> our move a2, shared across every (s, r) that gives us the SAME observation
       (referee.observation): we cannot react to what we cannot see
    -> leaf: opponent to move; kernel capture search, converted to win probability
       (king capturable by the opponent = 0, our king capture = 1)

For each candidate a1 the subgame (opponent per state, our observation infosets) is
solved by CFR+ (alternating, linear averaging); its value is the average strategy's
value against the opponent's exact best response (a guaranteed value). Also returned
for comparison: the PIMC value of the same tree, where a2 may differ per state
(strategy fusion), and the 2-ply screen value used to shortlist a1.
No penalties, no tuned risk constants, no wall clock (deterministic given the seed).
"""
from __future__ import annotations

import numpy as np
import chess

from bot.cpp_search import cpp_search
from referee import observation

CP_SCALE = 250.0          # 0.40 logit per pawn: the corpus fit of material lead -> result
KING = 50_000.0


def wp(cp):
    return 1.0 / (1.0 + np.exp(-np.clip(cp, -3000, 3000) / CP_SCALE))


def leaf_after_our_move(z, me):
    """z: position after our move (opponent to move). Win probability for us."""
    if z.king(not me) is None:
        return 1.0
    if z.king(me) is None:
        return 0.0
    q = cpp_search(z, not me, 0)
    if q >= KING:
        return 0.0
    return float(wp(-q))


def screen(roots, w, me, moves):
    """2-ply value per move: opponent's best capture sequence on every root."""
    out = {}
    for m in moves:
        v, tw = 0.0, 0.0
        for b, ws in zip(roots, w):
            if not b.is_pseudo_legal(m):
                continue
            b.push(m)
            v += ws * leaf_after_our_move(b, me)
            b.pop()
            tw += ws
        out[m] = v / tw if tw > 0 else -1.0
    return out


def build(roots, w, me, a1):
    """Nodes (s, r) of the subgame after our move a1."""
    nodes = []          # dicts: s, key, moves(list uci), L(np.array) or fixed value
    fixed = {}          # root index -> value when the state ends before the reply
    for si, (b, ws) in enumerate(zip(roots, w)):
        if not b.is_pseudo_legal(a1):
            continue
        b.push(a1)
        try:
            if b.king(not me) is None:
                fixed[si] = 1.0
                continue
            ok = b.king(me)
            if ok is not None and b.is_attacked_by(not me, ok):
                fixed[si] = 0.0
                continue
            for r in list(b.pseudo_legal_moves):
                b.push(r)
                try:
                    tk = b.king(not me)
                    if tk is not None and b.is_attacked_by(me, tk):
                        nodes.append({'s': si, 'fixed': 1.0})
                        continue
                    key = observation(b, me)
                    mv, L = [], []
                    for a2 in list(b.pseudo_legal_moves):
                        b.push(a2)
                        L.append(leaf_after_our_move(b, me))
                        b.pop()
                        mv.append(a2.uci())
                    nodes.append({'s': si, 'key': key, 'moves': mv, 'L': np.asarray(L)})
                finally:
                    b.pop()
        finally:
            b.pop()
    return nodes, fixed


def solve(nodes, fixed, w, iters=400):
    """CFR+ on one a1 subgame. Returns (guaranteed value, pimc value, n infosets, exploitability gap:
    upper value from our best response to the opponent's average strategy minus the guaranteed value)."""
    w = np.asarray(w, float)
    # our infosets: intersection of legal a2 across their nodes
    inf_moves = {}
    for n in nodes:
        if 'key' in n:
            s = set(n['moves'])
            inf_moves[n['key']] = s if n['key'] not in inf_moves else inf_moves[n['key']] & s
    keys = sorted(inf_moves)
    kid = {k: i for i, k in enumerate(keys)}
    cols = [sorted(inf_moves[k]) for k in keys]
    A = max([len(c) for c in cols] + [1])
    N = len(nodes)
    Lm = np.zeros((N, A)); mask = np.zeros((N, A), bool); inf = np.full(N, -1)
    fixv = np.full(N, np.nan); sidx = np.array([n['s'] for n in nodes], int) if N else np.zeros(0, int)
    for i, n in enumerate(nodes):
        if 'key' not in n:
            fixv[i] = n['fixed']
            continue
        k = kid[n['key']]; inf[i] = k
        pos = {u: j for j, u in enumerate(n['moves'])}
        c = cols[k]
        if not c:                       # no common legal move: treat as pass-like worst case
            fixv[i] = float(n['L'].min()); inf[i] = -1
            continue
        Lm[i, :len(c)] = n['L'][[pos[u] for u in c]]
        mask[i, :len(c)] = True
    K = len(keys)
    imask = np.zeros((K, A), bool)
    for k, c in enumerate(cols):
        imask[k, :len(c)] = True
    R = np.zeros((K, A)); Sbar = np.zeros((K, A))
    Ro = np.zeros(N); Tbar = np.zeros(N); roots_with_nodes = np.unique(sidx)
    live = inf >= 0

    def our_sigma(Rk):
        pos = np.where(imask, np.maximum(Rk, 0), 0)
        tot = pos.sum(1, keepdims=True)
        uni = imask / np.maximum(imask.sum(1, keepdims=True), 1)
        return np.where(tot > 0, pos / np.where(tot > 0, tot, 1), uni)

    def node_values(sig):
        v = fixv.copy()
        if live.any():
            v[live] = (sig[inf[live]] * Lm[live]).sum(1)
        return v

    def opp_tau(Rn):
        pos = np.maximum(Rn, 0)
        tot = np.bincount(sidx, pos, minlength=len(w))
        cnt = np.bincount(sidx, minlength=len(w))
        return np.where(tot[sidx] > 0, pos / np.where(tot[sidx] > 0, tot[sidx], 1), 1.0 / np.maximum(cnt[sidx], 1))

    for t in range(1, iters + 1):
        sig = our_sigma(R)
        v = node_values(sig)
        tau = opp_tau(Ro)
        # opponent (minimiser) update
        u = np.bincount(sidx, tau * v, minlength=len(w))
        Ro = np.maximum(Ro + (u[sidx] - v), 0)
        tau = opp_tau(Ro)
        Tbar += t * tau
        # our update with the new opponent strategy
        if live.any():
            reach = (w[sidx] * tau)[live]
            inc = np.zeros((K, A))
            np.add.at(inc, inf[live], reach[:, None] * (Lm[live] - v[live][:, None]) * mask[live])
            R = np.maximum(R + inc, 0)
            Sbar += t * our_sigma(R)
    sig_bar = np.where(Sbar.sum(1, keepdims=True) > 0, Sbar / np.maximum(Sbar.sum(1, keepdims=True), 1e-12),
                       imask / np.maximum(imask.sum(1, keepdims=True), 1))
    v = node_values(sig_bar)
    # PIMC: a2 chosen per node with full knowledge
    vp = fixv.copy()
    if live.any():
        vp[live] = np.where(mask[live], Lm[live], -1).max(1)
    # upper value: our best response to the opponent's average strategy
    tb = Tbar / np.maximum(np.bincount(sidx, Tbar, minlength=len(w))[sidx], 1e-12) if N else Tbar
    up_nodes = 0.0
    if live.any():
        q = np.zeros((K, A))
        np.add.at(q, inf[live], (w[sidx] * tb)[live][:, None] * np.where(mask[live], Lm[live], 0))
        up_nodes = float(np.where(imask, q, -np.inf).max(1).clip(min=0).sum())
    fixed_nodes = ~live
    up_nodes += float((w[sidx] * tb * np.nan_to_num(fixv))[fixed_nodes].sum()) if N else 0.0
    tot_w, g, p, up = 0.0, 0.0, 0.0, up_nodes
    for si in set(fixed) | set(roots_with_nodes.tolist()):
        if si in fixed:
            g += w[si] * fixed[si]; p += w[si] * fixed[si]; up += w[si] * fixed[si]
        else:
            m = sidx == si
            g += w[si] * v[m].min(); p += w[si] * vp[m].min()
        tot_w += w[si]
    if tot_w == 0:
        return -1.0, -1.0, K, 0.0
    return g / tot_w, p / tot_w, K, up / tot_w - g / tot_w


def decide(roots, w, me, legal, k=8, iters=400, short=None):
    """Returns dict: move (equilibrium choice), pimc (same tree, fusion), screen, values."""
    moves = list(legal) if legal is not None else []
    if short is None:
        sc = screen(roots, w, me, moves)
        short = sorted(moves, key=lambda m: -sc[m])[:k]
    vals = {}
    for a1 in short:
        nodes, fixed = build(roots, w, me, a1)
        vals[a1.uci()] = solve(nodes, fixed, w, iters)
    gt = max(vals, key=lambda u: vals[u][0])
    pimc = max(vals, key=lambda u: vals[u][1])
    return {'move': gt, 'pimc': pimc, 'screen': short[0].uci() if short else None, 'vals': vals,
            'shortlist': [m.uci() for m in short]}
