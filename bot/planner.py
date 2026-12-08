"""The planner: the one component that sees a whole turn.

Per-move flow (proposal steps 2-7; NOTES.md §5 anytime rules):

  1. Compute the PIMC fallback FIRST — a move is always ready from here on.
  2. Anytime rounds over the widening schedule: sample worlds (weighting),
     shortlist moves, score every (world, move) pair, veto + aggregate.
  3. The incumbent move is replaced only at COMPLETED-round boundaries; a
     deadline mid-round discards the partial round (a partial V matrix
     compares moves over different world sets — biased). Scores are never
     compared ACROSS rounds; the widest completed round supersedes.

Scoring one (world x, move a) pair:
  x2 = x + a. Terminal -> +-WIN. beta >= 1 is the clairvoyant fast path
  (method A: their best reply on x2, no belief machinery). Otherwise:
  believed boards from the belief source, replies enumerated on x2 (they
  always know their own moves), scored on the believed boards from THEIR
  side, softmax at tau + smoothing floor, beta-mix, then
  V = sum p(r) * truth_eval(x2 + r) — predicted on what they believe,
  settled on what's true.
"""
from __future__ import annotations

import inspect
import time
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess

from referee import fow_moves
from boardeval.decide import choose
from boardeval.evaluator import (PIECE_VALUES, get_eval_config, terminal_score,
                                 threat_overhang)
from boardeval.reply import mix_with_clairvoyant, rank_moves, to_distribution
from boardeval.weighting import mixed_probabilities, sample_worlds, veto_weights
from bot.belief_sources import get_belief_source
from bot.shortlist import build_shortlist, eval_after_best_reply

# Candidate #2 plumbing (Dec 8): decide.aggregate/choose grow a terminal_value
# keyword. Detected once so planner.py imports cleanly either side of that
# landing; with the keyword present cfg.terminal_value always reaches decide.
_DECIDE_HAS_TERMINAL = 'terminal_value' in inspect.signature(choose).parameters


def _decide_kwargs(cfg):
    """win_cap (+ terminal_value when decide accepts it) for aggregate/choose."""
    kw = {'win_cap': getattr(cfg, 'win_cap', 0.0)}
    if _DECIDE_HAS_TERMINAL:
        kw['terminal_value'] = getattr(cfg, 'terminal_value', 0.0)
    return kw


def format_audit(diag) -> str:
    """One stderr line from diag['audit'] (candidate #12); '' when absent."""
    audit = (diag or {}).get('audit') if isinstance(diag, dict) else None
    if not audit:
        return ''
    if 'error' in audit:
        return f"audit_error={audit['error']}"
    top = ','.join(f'{uci}:{score}' for uci, score in audit.get('top', []))
    return (f"top={top} pairs={audit.get('pairs')} deep={audit.get('deep')} "
            f"k={audit.get('k')} m={audit.get('m')} "
            f"term={audit.get('term_worlds')}/{audit.get('term_mass')} "
            f"lw={audit.get('lw')} agglw={audit.get('agglw')}")


def _board_key(board):
    """Hashable position identity (public python-chess fields only)."""
    return (board.pawns, board.knights, board.bishops, board.rooks,
            board.queens, board.kings, board.occupied_co[chess.WHITE],
            board.turn, board.castling_rights, board.ep_square)


def _memoized(evaluate):
    """Per-turn eval cache. The anytime loop re-scores round 1's (world, move)
    pairs in round 2, and the shortlist/fallback overlap both — identical
    positions should pay for one eval, not four."""
    cache = {}

    def wrapped(board, side):
        key = (_board_key(board), side)
        value = cache.get(key)
        if value is None:
            value = evaluate(board, side)
            cache[key] = value
        return value

    return wrapped


def move_risk(worlds, legal_moves, side, log_weights=None, epsilon_veto=0.5,
              max_worlds=256, rng=None, deadline=None, now=time.monotonic):
    """King-loss mass for EVERY legal move over an epsilon_veto-weighted world
    sample — the risk-filter-first veto (NOTES.md §2/§3 + arena loss analysis:
    the old veto looked at 8 of up to 100k boards).

    Returns (mass, info): mass[i] = share of sampled-world weight in which
    legal_moves[i] leaves our king capturable. Seam for P2's exact full-S C++
    sweep: replace this function, keep the signature.
    """
    n = len(worlds)
    if n == 0:
        return np.zeros(len(legal_moves)), {'risk_worlds': 0}
    if log_weights is not None:
        wv = veto_weights(log_weights, epsilon_veto)
    else:
        wv = np.full(n, 1.0 / n)
    if n > max_worlds and rng is not None:
        tail = rng.choice(np.arange(1, n), size=max_worlds - 1, replace=False,
                          p=wv[1:] / wv[1:].sum())
        indices = [0] + [int(i) for i in tail]  # index 0 = danger world
    else:
        indices = list(range(n))

    flags = np.zeros((len(legal_moves), len(indices)))
    used = []
    for column, wi in enumerate(indices):
        if deadline is not None and now() >= deadline:
            break
        board = worlds[wi].copy(stack=False)
        for row, move in enumerate(legal_moves):
            if not board.is_pseudo_legal(move):
                continue
            board.push(move)
            king = board.king(side)
            if king is None or board.is_attacked_by(not side, king):
                flags[row, column] = 1.0
            board.pop()
        used.append(column)

    if not used:
        return np.zeros(len(legal_moves)), {'risk_worlds': 0}
    weights = wv[np.array(indices)[used]]
    weights = weights / weights.sum()
    mass = flags[:, used] @ weights
    # Killer bookkeeping (regression vclbq6fj ply 51, round 2): for each
    # risky move remember ONE world where it dies, so the deep stages can
    # evaluate the move against its documented killer even when the K=8
    # sample happens to miss it — a detected danger must never be
    # statistically forgotten by a deeper, narrower re-search.
    killers = {}
    for row, move in enumerate(legal_moves):
        hits = np.nonzero(flags[row, used])[0]
        if len(hits):
            killers[move] = int(indices[used[int(hits[0])]])
    return mass, {'risk_worlds': len(used), 'killers': killers}


def score_pair(world, move, side, cfg, source, reply_eval, truth_eval, rng,
               searcher=None, ply=0):
    """V(x, a) for one world and one candidate move."""
    x2 = world.copy(stack=False)
    x2.push(move)
    terminal = terminal_score(x2, side)
    if terminal is not None:
        return terminal

    if searcher is not None and cfg.belief == 'diffusion':
        # Method C (the thesis): the opponent reasons over diffusion-sampled
        # belief boards of x2 (P1's model), not the true board. Fail-open to
        # the clairvoyant search. bot/opp_view_diffusion.py.
        from bot.opp_view_diffusion import diffusion_opp_value
        return diffusion_opp_value(x2, side, cfg, searcher, cfg.belief_onnx,
                                   rng, ply)

    if searcher is not None and cfg.belief == 'naive':
        # Method N (ghost-board opponent): their replies ranked on what THEY
        # can see, beta-mixed with the clairvoyant min. bot/opp_view.py.
        from bot.cpp_search import cpp_eval
        from bot.opp_view import naive_mixed_value
        return naive_mixed_value(x2, side, cfg, searcher, cpp_eval)

    if cfg.beta >= 1.0:
        # Clairvoyant opponent (method A / fallback): their best reply on the
        # true x2. With the C++ kernel this is a real alpha-beta search; the
        # Python 1-ply min is the fail-open fallback.
        if searcher is not None:
            if getattr(cfg, 'opp_view_beta', 0.0) > 0 and hasattr(searcher, 'best_move'):
                from bot.opp_view_sf import sf_opp_view_value
                return sf_opp_view_value(x2, side, cfg, searcher, cfg.search_depth)
            return searcher(x2, side, cfg.search_depth)
        return eval_after_best_reply(x2, truth_eval, side)

    replies = fow_moves(x2)  # they always know their own moves (on this world)
    if not replies:
        return truth_eval(x2, side)
    legal_ucis = [reply.uci() for reply in replies]

    # Rank replies on the boards THEY might believe in, from THEIR side.
    try:
        boards = source.boards_for_reply(x2, side, cfg.J, rng)
    except NotImplementedError:
        # Unarmed belief source (e.g. method N without the C++ kernel, or
        # method C before the diffusion sampler lands): degrade to the
        # clairvoyant reply instead of crashing the process (audit #2 —
        # an escaped exception here is a forfeit).
        return eval_after_best_reply(x2, truth_eval, side)
    totals, counts = {}, {}
    for believed in boards:
        for reply in replies:
            if not believed.is_pseudo_legal(reply):
                continue  # impossible under this belief; the floor keeps it alive
            believed.push(reply)
            value = reply_eval(believed, not side)
            believed.pop()
            uci = reply.uci()
            totals[uci] = totals.get(uci, 0.0) + value
            counts[uci] = counts.get(uci, 0) + 1
    ranked = sorted(((uci, totals[uci] / counts[uci]) for uci in totals),
                    key=lambda pair: -pair[1])

    p = to_distribution(ranked, legal_ucis, tau=cfg.tau, floor=cfg.floor)
    if cfg.beta > 0.0:
        clair = rank_moves(x2, reply_eval, not side)
        p = mix_with_clairvoyant(p, clair, cfg.beta)

    # Settle on the true board; charge the threats their one reply can't
    # spend (min-masking fix, evaluator.threat_overhang docstring).
    value = 0.0
    for reply in replies:
        prob = p.get(reply.uci(), 0.0)
        if prob <= 0.0:
            continue
        x2.push(reply)
        value += prob * truth_eval(x2, side)
        x2.pop()
    return value - threat_overhang(x2, side)


def score_pair_depth2(world, move, side, truth_eval):
    """2-ply min-max for one (world, move): our move -> their best reply ->
    our best response -> eval. Beta cutoff: a reply branch is abandoned once
    our best response already beats the running min (that reply cannot be
    their best). Replies are searched captures-first so cutoffs come early.

    This is what sees the fog-raid/trap class one move before the 1-ply risk
    filter hits floor=1.0: a quiet move whose EVERY continuation loses scores
    -WIN here while still scoring "fine" at depth 1.
    """
    x2 = world.copy(stack=False)
    if not world.is_pseudo_legal(move):
        return 0.0
    x2.push(move)
    terminal = terminal_score(x2, side)
    if terminal is not None:
        return terminal
    replies = list(fow_moves(x2))
    if not replies:
        return truth_eval(x2, side)
    replies.sort(key=lambda r: -(PIECE_VALUES.get(x2.piece_type_at(r.to_square) or 0, 0)))
    best_min = None
    for reply in replies:
        x2.push(reply)
        t2 = terminal_score(x2, side)
        if t2 is not None:
            value = t2
        else:
            best_max = None
            for response in fow_moves(x2):
                x2.push(response)
                t3 = terminal_score(x2, side)
                v = t3 if t3 is not None else truth_eval(x2, side)
                x2.pop()
                if best_max is None or v > best_max:
                    best_max = v
                if best_min is not None and best_max >= best_min:
                    break  # beta cutoff: this reply can't be their best
            value = best_max if best_max is not None else truth_eval(x2, side)
        x2.pop()
        if best_min is None or value < best_min:
            best_min = value
    return best_min


def pimc_fallback(worlds, legal_moves, side, cfg, truth_eval, rng,
                  log_weights=None, penalties=None, deadline=None,
                  now=time.monotonic):
    """Proposal step 2: the always-ready safe move. A handful of worlds x
    every candidate move x eval-after-their-best-reply, with the risk penalty.

    Callers pass the risk-capped move set and per-move penalties, so the
    fallback trades survival against material exactly like the full rounds
    (arena loss analysis: 'the fallback ignores the danger board'). With
    weights, prefer the most plausible worlds (index 0 = danger world)."""
    if len(worlds) <= cfg.fallback_worlds:
        picked = list(worlds)
    elif log_weights is not None:
        order = np.argsort(-np.asarray(log_weights[1:])) + 1
        picked = [worlds[0]] + [worlds[int(i)] for i in order[:cfg.fallback_worlds - 1]]
    else:
        picked = [worlds[int(i)] for i in rng.choice(len(worlds),
                                                     size=cfg.fallback_worlds,
                                                     replace=False)]
    values = np.zeros((len(legal_moves), len(picked)))
    done_worlds = 0
    for wi, world in enumerate(picked):
        # Audit fix (Dec 3): the fallback used to run to completion past the
        # deadline — at low clock that is the difference between a weak move
        # and a time forfeit. Partial world columns are discarded.
        if deadline is not None and now() >= deadline and done_worlds:
            break
        for mi, move in enumerate(legal_moves):
            x2 = world.copy(stack=False)
            if not world.is_pseudo_legal(move):
                values[mi, wi] = 0.0
                continue
            x2.push(move)
            values[mi, wi] = eval_after_best_reply(x2, truth_eval, side)
        done_worlds = wi + 1
    values = values[:, :max(done_worlds, 1)]
    if penalties is not None:
        values -= np.array([penalties.get(mv, 0.0)
                            for mv in legal_moves])[:, None]
    if done_worlds == 0:
        # Out of time before a single column: least-penalized move.
        if penalties:
            return min(legal_moves, key=lambda mv: penalties.get(mv, 0.0)).uci()
        return legal_moves[0].uci()
    move, _ = choose([mv.uci() for mv in legal_moves], values,
                     lam=cfg.lam, veto_threshold=cfg.risk_cap,
                     wp_scale=cfg.wp_scale, **_decide_kwargs(cfg))
    return move


def wp_scale_for(base, ply):
    """Phase-aware cp-per-logit scale (CORPUS fit, configs.wp_scale): the
    same material lead decides more of the game as it goes on."""
    if not base or base <= 0:
        return 0.0
    if ply < 30:
        return base * 1.55
    if ply < 60:
        return base
    return base * 0.68


def plan_move(worlds, legal_moves, side, cfg, budget_s, rng,
              predictor=None, state=None, danger_index=None,
              eval_config=None, belief_source=None, now=time.monotonic,
              log_weights=None, extra_penalties=None, ply=0,
              agg_log_weights=None):
    """Run one turn. Returns (uci, diagnostics). Never raises for lack of time.

    worlds: candidate world boards (the tracker's scored slice, or the stub's
    single reconstruction). legal_moves: the EXACT legal set from the
    observation tracker — worlds are for scoring, never for legality.
    log_weights: belief-model scores aligned with `worlds` (bot/beliefs.py);
    they drive selection, aggregation, the fallback's world picks, and the
    risk filter. `now` is injectable for the anytime tests.
    agg_log_weights (candidate #4, Dec 8): optional second belief temperature,
    aligned with log_weights. When given, the K-world SAMPLE and the fallback
    ordering still use log_weights, but the aggregation weights (sample_worlds'
    agg output and everything derived from it: killers augmentation, deep-stage
    stage_w), the move_risk veto and the BreadthPass use these instead. None ->
    bit-identical to the single-temperature path.
    """
    weight_lw = agg_log_weights if agg_log_weights is not None else log_weights
    if cfg.own_worlds != 'tracker':
        raise NotImplementedError(
            f"method {cfg.method}: own_worlds='{cfg.own_worlds}' needs P1's "
            "own_worlds(view, K) (Dec 3-5); only tracker worlds run today.")
    deadline = now() + budget_s
    # 'stockfish' replaces the per-world SEARCHER, not the cheap reply/truth
    # evaluators (shortlist + fallback stay handcrafted and instant).
    evals = eval_config or get_eval_config(
        'handcrafted' if cfg.eval_mode == 'stockfish' else cfg.eval_mode)
    evals['new_turn']()
    evals = dict(evals, reply=_memoized(evals['reply']),
                 truth=_memoized(evals['truth']))
    source = belief_source or get_belief_source(cfg, predictor=predictor)
    searcher = None
    if cfg.use_cpp_search:
        try:
            from bot.cpp_search import get_searcher
            searcher = get_searcher()
        except Exception:
            searcher = None  # fail-open: Python paths carry the move
    # |S|-gated Stockfish (Dec 4): the engine when few worlds remain (tactics
    # decide), the fog-aware kernel otherwise. sf_max_worlds = 0 -> always.
    use_sf = cfg.eval_mode == 'stockfish' and (
        cfg.sf_max_worlds <= 0 or len(worlds) <= cfg.sf_max_worlds)
    if use_sf:
        try:
            from bot.sf_search import get_sf_searcher
            sf = get_sf_searcher(cfg.sf_path, fallback=searcher,
                                 threads=cfg.sf_threads, nodes_table=cfg.sf_nodes,
                                 depth_cap=cfg.sf_depth_cap, fog=cfg.sf_fog,
                                 target_ms=cfg.sf_target_ms)
            if sf is not None:
                sf.new_turn()
                searcher = sf
        except Exception:
            pass  # fail-open: the kernel (or Python) carries the move

    # Risk first: king-loss mass for EVERY legal move over a weighted world
    # sample. Post-mortem Dec 1: mass is a VALUE PENALTY (a 2% death chance
    # costs mass x risk_penalty = 400 cp), not a hard filter — the old delta
    # filter both admitted the fog-queen mass that killed us AND banned good
    # moves over spurious slivers. Only clearly-suicidal moves (> risk_cap)
    # are excluded outright, unless everything is (then keep the least bad).
    if not worlds:
        # Tracker desync edge: no boards to score — any legal move, instantly
        # (audit #7: an empty world list used to ZeroDivisionError -> forfeit).
        return legal_moves[0].uci(), {
            'fallback': legal_moves[0].uci(), 'completed_rounds': 0,
            'rounds': [], 'cpp': searcher is not None,
            'risk': {'floor': 0.0, 'allowed': len(legal_moves),
                     'legal': len(legal_moves)}}
    risk_mass, risk_info = move_risk(worlds, legal_moves, side,
                                     log_weights=weight_lw,
                                     epsilon_veto=cfg.epsilon_veto, rng=rng,
                                     deadline=deadline, now=now)
    killers = risk_info.pop('killers', {})
    floor = float(risk_mass.min()) if len(risk_mass) else 0.0
    allowed_mask = risk_mass <= max(floor + 1e-9, cfg.risk_cap)
    if len(risk_mass):
        # Rank floor: the 3 least-risky moves are ALWAYS candidates. Arena
        # logs (Dec 2) showed the cap narrowing to allowed=1 under
        # phantom-heavy fog — forced king shuffles, repetition drift in
        # playable positions. The value penalty still makes risk pay rent.
        for i in np.argsort(risk_mass)[:3]:
            allowed_mask[int(i)] = True
    allowed = [mv for mv, ok in zip(legal_moves, allowed_mask) if ok]
    if not allowed:
        allowed = list(legal_moves)
    if len(legal_moves) == 1:
        # Only-move: don't burn clock proving it.
        return legal_moves[0].uci(), {
            'fallback': legal_moves[0].uci(), 'completed_rounds': 0,
            'rounds': [], 'cpp': searcher is not None,
            'risk': {'floor': floor, 'allowed': 1, 'legal': 1, **risk_info}}
    wp_scale_eff = wp_scale_for(cfg.wp_scale, ply)
    penalties = {mv: float(m) * cfg.risk_penalty
                 for mv, m in zip(legal_moves, risk_mass)}
    if extra_penalties:
        # e.g. the entry point's reversal discourager — the bot was observed
        # oscillating pieces (f3<->g1, e4<->c3, king shuffles) because each
        # turn re-evaluates from scratch and ties break arbitrarily.
        for mv, cp in extra_penalties.items():
            if mv in penalties:
                penalties[mv] += cp

    fallback = pimc_fallback(worlds, allowed, side, cfg, evals['truth'], rng,
                             log_weights=log_weights, penalties=penalties,
                             deadline=deadline, now=now)

    # Breadth control variate (bot/breadth.py, Dec 3): price the 1-ply material
    # picture over the FULL scored world set once per move, then correct every
    # round's K-world sample by (B_full - B_sample). Cap the pass by budget.
    bp = None
    if cfg.breadth > 0.0 and searcher is not None and len(worlds) > 1:
        try:
            from bot.breadth import BreadthPass, sec_per_pair
            cap = int(cfg.breadth_budget_frac * budget_s
                      / (sec_per_pair() * max(1, len(allowed))))
            cap = min(cfg.breadth_worlds, cap)
            if cap >= 32 and now() < deadline:
                clip = float(getattr(cfg, 'breadth_clip', 0.0) or 0.0) > 0
                bp = BreadthPass(worlds, weight_lw, allowed, side, max_worlds=cap,
                                 win_cap=getattr(cfg, 'win_cap', 0.0) if clip else 0.0,
                                 terminal_value=getattr(cfg, 'terminal_value', 0.0) if clip else 0.0,
                                 epsilon=cfg.epsilon if float(getattr(cfg, 'breadth_mixed', 0.0) or 0.0) > 0 else 0.0)
                if not bp.ok:
                    bp = None
        except Exception:
            bp = None  # fail-open: the planner is unchanged

    def breadth_correct(matrix, moves, boards, weights):
        if bp is None:
            return matrix
        try:
            corr = cfg.breadth * bp.correction(moves, boards, weights)
        except Exception:
            return matrix
        # never touch king-loss/king-win entries (the veto reads them)
        mask = np.abs(matrix) < 40000.0
        return matrix + np.where(mask, corr[:, None], 0.0)
    incumbent = fallback
    last_round = None
    # Dec 8 (CANDIDATES #10, bot/round_admission.py): predict a round's cost
    # from this turn's measured ms per pair and shrink/skip rounds that cannot
    # finish before the deadline; 0 = off (every round admitted as scheduled).
    admission = float(getattr(cfg, 'round_admission', 0.0) or 0.0)
    pclock, last_k_full = None, None
    if admission > 0:
        try:
            from bot.round_admission import PairClock, admit_round, MIN_WORLDS
            pclock = PairClock()
        except Exception:
            admission = 0.0
    diag = {'fallback': fallback, 'completed_rounds': 0, 'rounds': [],
            'cpp': searcher is not None,
            'risk': {'floor': floor, 'allowed': len(allowed),
                     'legal': len(legal_moves), **risk_info}}

    def augment_with_killers(moves, boards, weights, idx_set):
        """Every scored candidate faces its documented killer world (the
        move_risk sample where it loses the king), at weight 0.05 — a
        detected danger must never be statistically forgotten just because
        the K-sample missed it (regression vclbq6fj ply 51, rounds 2 AND 3:
        the deeper the search, the more material outshouts a mispriced
        4.5% death)."""
        extra = list(dict.fromkeys(
            killers[mv] for mv in moves
            if mv in killers and killers[mv] not in idx_set))
        if not extra:
            return boards, weights, idx_set
        new_boards = list(boards) + [worlds[i] for i in extra]
        new_weights = np.concatenate([
            np.asarray(weights) * (1.0 - 0.05 * len(extra)),
            np.full(len(extra), 0.05)])
        return new_boards, new_weights, idx_set | set(extra)

    diag['breadth'] = ({'worlds': bp.n_full, 'ms': round(bp.seconds * 1000)}
                       if bp is not None else None)

    # Candidate #12 audit bookkeeping: (world, move) pairs scored, deep stages
    # completed, and the FINAL ranking (moves, aggregate scores, V matrix,
    # weights) that produced the incumbent.
    counters = {'pairs': 0, 'deep': 0}
    final = None

    for k, m in cfg.widening:
        if now() >= deadline:
            break
        if admission > 0 and pclock is not None:
            try:
                floor = (last_k_full + 1) if (last_k_full is not None and m is None) else MIN_WORLDS
                dec = admit_round(k, m, len(allowed), pclock.sec_per_pair(0.0057),
                                  deadline - now(), cfg, k_floor=floor)
            except Exception:
                dec = (k, m)
            if dec is None:
                diag['rounds'].append({'k': k, 'm': m, 'move': None, 'rejected': 'admission'})
                break  # straight to the deep schedule on the last completed round
            k, m = dec
        round_t0 = now()
        indices, agg_weights, sample_diag = sample_worlds(
            worlds, k, rng, predictor=predictor, state=state,
            epsilon=cfg.epsilon, mode=cfg.selection_mode,
            danger_index=danger_index, log_weights=log_weights)
        if agg_log_weights is not None:
            # Two temperatures: same epsilon-mix sample_worlds applies to its
            # agg output, restricted to the sampled indices and renormalised,
            # but from the aggregation-temperature scores.
            p_agg = mixed_probabilities(agg_log_weights, cfg.epsilon)
            agg_weights = p_agg[indices].astype(np.float64)
            agg_weights = agg_weights / agg_weights.sum()
        picked = [worlds[i] for i in indices]

        if m is None or m >= len(allowed):
            candidates, slots = list(allowed), None
        else:
            candidates, short_diag = build_shortlist(
                picked[0], side, allowed, evals['reply'], m,
                penalties=penalties)
            slots = short_diag['slots']
            if bp is not None and cfg.shortlist_threat > 0:
                # Threat-aware shortlist (Dec 3, arena bhfup82p: with a visible
                # pawn on d7 attacking our rook the bot grabbed a pawn and lost
                # the rook to dxc8=R). The cheap shortlist ranks on ONE world; the
                # breadth pass already holds the quiescence value of every move
                # over the FULL scored set. Union the top-m by that value with the
                # heuristic list so round 1 never omits the threat-handling moves.
                try:
                    def b_of(mv):
                        v = bp.b_full[bp.index[mv.uci()]]
                        return (v if np.isfinite(v) else -1e9) - penalties.get(mv, 0.0)
                    top = sorted(allowed, key=lambda mv: -b_of(mv))[:m]
                    merged = list(top)
                    for mv in candidates:
                        if mv not in merged:
                            merged.append(mv)
                    candidates = merged
                except Exception:
                    pass
        if not candidates:
            break
        picked, agg_weights, picked_idx = augment_with_killers(
            candidates, picked, agg_weights, {int(i) for i in indices})

        values = np.zeros((len(candidates), len(picked)))
        aborted = False
        for wi, world in enumerate(picked):
            for mi, move in enumerate(candidates):
                if now() >= deadline:
                    aborted = True
                    break
                values[mi, wi] = score_pair(world, move, side, cfg, source,
                                            evals['reply'], evals['truth'],
                                            rng, searcher=searcher,
                                            ply=ply) - penalties[move]
                counters['pairs'] += 1
            if aborted:
                break
        if aborted:
            break  # NOTES §5: a partial round is discarded, never adopted
        if pclock is not None:
            pclock.note(len(candidates) * len(picked), now() - round_t0)
        values = breadth_correct(values, candidates, picked, agg_weights)

        move, choice_diag = choose([mv.uci() for mv in candidates], values,
                                   weights=agg_weights, lam=cfg.lam,
                                   veto_threshold=cfg.risk_cap, wp_scale=wp_scale_eff,
                                   **_decide_kwargs(cfg))
        if choice_diag['all_vetoed'] and len(candidates) < len(allowed):
            # Every candidate died on the sampled worlds while unexamined
            # risk-filtered moves exist: don't adopt this round; the next
            # (wider) round sees every allowed move.
            diag['rounds'].append({'k': len(picked), 'm': len(candidates),
                                   'move': None, 'rejected': 'all_vetoed'})
            continue
        incumbent = move
        diag['value'] = float(choice_diag['scores'][
            [mv.uci() for mv in candidates].index(move)])
        last_round = (candidates, values, agg_weights, picked, picked_idx)
        if m is None or m >= len(allowed):
            last_k_full = k
        final = ([mv.uci() for mv in candidates], choice_diag['scores'],
                 values, agg_weights)
        diag['completed_rounds'] += 1
        diag['rounds'].append({
            'k': len(picked), 'm': len(candidates), 'move': move,
            'vetoed': choice_diag['vetoed'],
            'captured_mass': sample_diag['captured_mass'],
            'slots': {name: mv.uci() if isinstance(mv, chess.Move) else
                      [c.uci() for c in mv] if isinstance(mv, list) else mv
                      for name, mv in (slots or {}).items()} if slots else None,
        })

    # Iterative deepening on the leaders: top-5 at d5, then top-3 at d6, then
    # top-2 at d7 (cfg.deep_schedule), re-ranking between stages. Same
    # incumbent rules: only a COMPLETED stage replaces the move, so a timeout
    # at any point leaves the previous stage's answer standing. Without the
    # C++ kernel, one Python depth-2 stage (the pre-kernel behavior).
    if (cfg.deep_topk > 0 and diag['completed_rounds'] > 0
            and now() < deadline):
        candidates, values, agg_weights, picked, picked_idx = last_round

        def rank_by_choose_aggregate(moves, matrix, weights):
            # Audit #4: rank with the SAME aggregate choose() optimizes
            # ((1-lam)*weighted mean + lam*worst world), not the raw mean —
            # otherwise the just-chosen incumbent can drop out of the set.
            from boardeval.decide import aggregate
            agg = aggregate(np.asarray(matrix), weights, cfg.lam,
                            wp_scale=wp_scale_eff, **_decide_kwargs(cfg))
            return [moves[int(i)] for i in np.argsort(-agg)]

        def stage_worlds(deep_moves):
            boards, stage_w, _ = augment_with_killers(
                deep_moves, picked, agg_weights, picked_idx)
            return boards, stage_w

        ranked = rank_by_choose_aggregate(candidates, values, agg_weights)
        incumbent_move = next((mv for mv in candidates
                               if mv.uci() == incumbent), None)
        schedule = (cfg.deep_schedule if searcher is not None
                    else ((cfg.deep_topk, 0),))
        for topk, depth in schedule:
            if now() >= deadline or not ranked:
                break
            deep = list(ranked[:topk])
            if incumbent_move is not None and incumbent_move not in deep:
                deep[-1] = incumbent_move  # the champion always defends
            stage_picked, stage_w = stage_worlds(deep)
            deep_values = np.zeros((len(deep), len(stage_picked)))
            aborted = False
            for wi, world in enumerate(stage_picked):
                for mi, move in enumerate(deep):
                    if now() >= deadline:
                        aborted = True
                        break
                    if searcher is not None:
                        x2 = world.copy(stack=False)
                        if world.is_pseudo_legal(move):
                            x2.push(move)
                            if cfg.belief == 'naive':
                                # Audit #5: keep N's opponent model in the
                                # deep stages too (at this stage's depth).
                                from dataclasses import replace as dc_replace
                                from bot.cpp_search import cpp_eval
                                from bot.opp_view import naive_mixed_value
                                value = naive_mixed_value(
                                    x2, side, dc_replace(cfg, search_depth=depth),
                                    searcher, cpp_eval)
                            elif (getattr(cfg, 'opp_view_beta', 0.0) > 0
                                  and hasattr(searcher, 'best_move')):
                                from bot.opp_view_sf import sf_opp_view_value
                                value = sf_opp_view_value(x2, side, cfg, searcher, depth)
                            else:
                                value = searcher(x2, side, depth)
                        else:
                            value = 0.0
                    else:
                        value = score_pair_depth2(world, move, side,
                                                  evals['truth'])
                    deep_values[mi, wi] = value - penalties[move]
                    counters['pairs'] += 1
                if aborted:
                    break
            if aborted:
                break
            deep_values = breadth_correct(deep_values, deep, stage_picked, stage_w)
            move, choice_diag = choose([mv.uci() for mv in deep], deep_values,
                                       weights=stage_w, lam=cfg.lam,
                                       veto_threshold=cfg.risk_cap, wp_scale=wp_scale_eff,
                                       **_decide_kwargs(cfg))
            if choice_diag['all_vetoed'] and (incumbent_move is None
                                              or incumbent_move not in deep):
                # Every deep candidate revealed a king loss and the current
                # incumbent was NOT among them — don't trade a verified move
                # for the least-bad of a dying set. (When the incumbent IS in
                # the set — the normal case, it is force-included — adopt:
                # it was compared on equal footing and choose() already
                # picked the least-bad, which may be a SAFER move than the
                # incumbent. Regression vclbq6fj ply 51 guards this: the
                # incumbent itself is one of the dying moves there.)
                diag['rounds'].append({'deep': depth, 'm': len(deep),
                                       'move': None, 'rejected': 'all_vetoed'})
                break
            incumbent = move
            diag['value'] = float(choice_diag['scores'][
                [mv.uci() for mv in deep].index(move)])
            incumbent_move = next((mv for mv in deep
                                   if mv.uci() == incumbent), incumbent_move)
            diag['completed_rounds'] += 1
            counters['deep'] += 1
            final = ([mv.uci() for mv in deep], choice_diag['scores'],
                     deep_values, stage_w)
            diag['rounds'].append({'deep': depth, 'k': len(stage_picked),
                                   'm': len(deep), 'move': move,
                                   'vetoed': choice_diag['vetoed']})
            ranked = rank_by_choose_aggregate(deep, deep_values, stage_w)

    diag['sf'] = searcher.stats() if hasattr(searcher, 'stats') else None
    if getattr(cfg, 'audit', 1.0) > 0:
        # Candidate #12: did the belief weights reach the aggregate, and what
        # did the final ranking look like? Tooling only — never changes a move,
        # never raises.
        try:
            diag['audit'] = _audit(final, incumbent, counters, log_weights,
                                   agg_log_weights)
        except Exception as exc:  # pragma: no cover - defensive
            diag['audit'] = {'error': str(exc)}
    return incumbent, diag


def _audit(final, incumbent, counters, log_weights, agg_log_weights):
    """Build diag['audit'] from the FINAL ranking (last deep stage if any,
    else the last completed widening round); see format_audit."""
    audit = {'top': [], 'pairs': int(counters['pairs']),
             'deep': int(counters['deep']), 'term_worlds': 0,
             'term_mass': 0.0, 'lw': int(log_weights is not None),
             'agglw': int(agg_log_weights is not None), 'k': 0, 'm': 0}
    if final is None:
        return audit
    moves, scores, values, weights = final
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores)[:5]
    audit['top'] = [(moves[int(i)],
                     int(round(float(scores[i]))) if np.isfinite(scores[i])
                     else None) for i in order]
    values = np.asarray(values, dtype=np.float64)
    audit['k'] = int(values.shape[1]) if values.ndim == 2 else 0
    audit['m'] = len(moves)
    if incumbent in moves and values.ndim == 2:
        row = values[moves.index(incumbent)]
        term = np.abs(row) >= 40000.0
        audit['term_worlds'] = int(term.sum())
        w = np.asarray(weights, dtype=np.float64)
        audit['term_mass'] = round(float(w[term].sum()), 2)
    return audit
