"""Method configurations A/N/C/B/D — the mode registry (boardeval/NOTES.md §0)
made executable. Every switch is a named config field, never a hidden branch.

The five methods share one planner and differ only in two seams:
  - belief:     which boards the reply predictor scores the opponent's replies on
                ('true' = A, 'naive' = N, 'diffusion' = C)
  - own_worlds: where OUR candidate worlds come from ('tracker' = A/N/C exact
                enumeration; 'diffusion' = B/D — not yet wired, see belief_sources)
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class PlannerConfig:
    method: str = 'A'
    # Seams (the A/N/C/B/D axes)
    belief: str = 'true'            # 'true' | 'naive' | 'diffusion'
    own_worlds: str = 'tracker'     # 'tracker' | 'diffusion' (B/D, later)
    # Dials (proposal defaults)
    K: int = 8                      # worlds analyzed deeply
    M: int = 5                      # candidate moves analyzed deeply (None in a round = all)
    J: int = 2                      # believed boards per opponent view
    T: int = 4                      # diffusion denoising steps
    tau: float = 150.0              # reply softmax temperature (cp scale)
    beta: float = 0.0               # clairvoyant-reply mix; 1.0 = method A's opponent
    floor: float = 0.02             # reply-distribution smoothing floor
    lam: float = 0.2                # danger tilt: 0.8*mean + 0.2*worst-world.
                                    # Post-mortem ply 18: the belief model put
                                    # most weight on knight-recapture worlds
                                    # (no threat), truth was a pawn recapture
                                    # (knight hangs) — the tilt makes the
                                    # worst consistent world count even when
                                    # the model calls it unlikely.
    # Risk model (post-mortem Dec 1): king-loss mass is a VALUE PENALTY, not a
    # hard filter — a 2% death chance costs 400 cp, so survival trades off
    # against material instead of silently passing (old delta=0.02 admitted
    # the exact fog-queen mass that killed us) or banning good moves.
    risk_penalty: float = 20_000.0  # cp per unit king-loss mass. A 40k
                                    # experiment (Dec 3) changed nothing at
                                    # vclbq6fj ply 51 — forensics showed the
                                    # candidate moves EACH carry a ~0.2%
                                    # terminal world, so penalties cancel;
                                    # the discriminator is belief weight on
                                    # the killer worlds (model retrain), not
                                    # this dial. Sweep on real replays: X1.
    risk_cap: float = 0.25          # absolute filter: only moves >25% mass excluded
    veto_delta: float = 0.02        # legacy sample-level veto (superseded by the above)
    epsilon: float = 0.3            # sampling epsilon-mix; raised 0.25 -> 0.3
                                    # (model trained on self-play is miscalibrated
                                    # vs real opponents — fatten the uniform floor)
    epsilon_veto: float = 0.5       # conservative veto epsilon (risk filter)
    selection_mode: str = 'weighted-sample'  # | 'top-k' | 'uniform'
    eval_mode: str = 'handcrafted'  # | 'stockfish' | 'sf-hybrid' | 'sf-full'
    # Stockfish per-world value (Dec 3, bot/sf_search.py): V(world, move) comes
    # from an NNUE engine with a node budget instead of the handcrafted
    # depth-3..7 kernel. The 31k-replay scan: we win the first piece in 67% of
    # v4+ games but convert only 50% (top teams 75-85%, median win 85 plies vs
    # our 47) — conversion is an evaluator problem. entry.py --stockfish auto
    # sets eval_mode='stockfish'; the kernel stays as the risk filter and the
    # fail-open fallback. sf_nodes maps planner depths (<=3, 5, 6, >=7).
    sf_path: str = 'auto'
    sf_nodes: tuple = (4000, 16000, 32000, 64000)
    sf_depth_cap: int = 14
    sf_threads: int = 2             # the arena box has 2 cores; Python waits on the engine
    # Target wall time per depth-3 engine call; node budgets scale to hit it on
    # the arena box (7.9 ms/call measured there at 4000 nodes vs 3 ms locally).
    sf_target_ms: float = 3.5
    # Hybrid (Dec 3, after the plain-SF A/B went 7-9 vs the kernel): Stockfish
    # knows chess, not fog. The kernel's leaf eval carries two FoW terms
    # (evaluator.fog_terms: unseen attackers on a king = the snipe weapon that
    # wins our games; key pieces inside enemy vision = how we get tracked).
    # Add them, scaled, to every cp value Stockfish returns. 0 = plain SF.
    sf_fog: float = 1.0
    # Belief temperature (Dec 3 calibration on real arena replays, 582 positions
    # with |S| <= 1536 so the TRUE board is among the scored worlds): the capmark
    # weights at T=1 put LESS mass on the true world than uniform (-0.16 nats;
    # top-3 worlds carry 60% of the mass on average = overconfident), T=2 +0.76,
    # T=3 +0.82, T=5 +0.68. Applied as log_weights / belief_temp before sampling,
    # aggregation and the risk veto.
    # Belief-guided truncation above the score cap (bot/beliefs.py): keep the
    # most believed worlds instead of a uniform random 1536. 0 = old behaviour.
    belief_topk: float = 1.0
    belief_topk_random: float = 128
    belief_temp: float = 1.0   # Dec 4 bisect vs v8: T=3 wins calibration but loses decisions (kernel 4-8 vs 7-5; SF+T1 9-3 vs v8, 9-5-1 vs v12)
    # Breadth control variate (bot/breadth.py): V = V_deep(sample) + breadth *
    # (B_full - B_sample), B = kernel quiescence over the full scored world set.
    # 0 disables. breadth_worlds caps the full-set pass (top weight), and the
    # pass is skipped when its estimated cost exceeds breadth_budget_frac of the
    # move budget (~45 us per world x move pair on the dev box).
    breadth: float = 1.0
    breadth_worlds: int = 512
    breadth_budget_frac: float = 0.15
    # v15 risk pass (value/ diagnostics, Dec 8): the breadth pass's boards are drawn
    # as a mixture, (1 - v15_mix) by belief weight from the scored slice and v15_mix
    # uniformly from the tracker's FULL consistent set (covers the belief model's
    # blind spots; mixture fitted on v14's own picks: 0.6, top teams' 0.3), and each
    # move pays v15_risk x its downside semideviation over those boards
    # (E[max(0, mean B - B)], per-world shortfall capped at 15 pawns). Sized to
    # v15_frac of the move budget, v15_min..v15_worlds boards. v15 = 0 disables.
    v15: float = 0.0
    v15_mix: float = 0.5
    v15_risk: float = 1.0
    v15_worlds: int = 256
    v15_min: int = 64
    v15_frac: float = 0.3
    # Safety first (v16, Dec 8): moves whose mean material outcome over the v15
    # mixture boards (kernel quiescence, clipped +-30 pawns) is more than
    # safety_margin cp below the best move's are removed BEFORE the deep search,
    # so an 8-board search cannot outvote the 256-board capture check
    # (reports/v15/why_risk.py: ~800cp optimism vs ~50cp risk on real mistakes).
    # Runs the v15 board pass; its risk penalty applies only when v15 > 0.
    safety_first: float = 0.0
    safety_margin: float = 150.0
    # Finalist verification (v17, Dec 8): after the deep stages, the incumbent,
    # the next verify_k-1 ranked moves and the 256-board capture check's safest
    # move are re-searched (Stockfish, verify_depth) on the SAME boards: up to
    # verify_draws belief-weighted draws, deduplicated, heaviest first, weighted
    # by draw count; values clipped +-3000; choose the best weighted mean minus
    # penalties. Needs >= verify_min complete boards, else v14's move stands.
    # Extra time = (verify_mult - 1) x budget, capped at remaining/20 by the
    # entry point (reports/v15/deep_check.py: 200 boards flip 70% of real mistakes).
    verify: float = 0.0
    verify_k: int = 2
    verify_draws: int = 200
    verify_depth: int = 5
    verify_min: int = 12
    verify_mult: float = 1.75
    verify_depth_low: int = 3      # used for the rest of the boards when the first one
                                   # shows verify_depth cannot fit the minimum in time
    verify_exact_small: float = 1.0  # minimum boards = min(verify_min, distinct boards)
    # Handcrafted endgame terms (king activity/proximity, rook activity; 7f78924).
    # Shipped only in arena v9 (0-8 vs v8's 9-5 without them), never validated;
    # Stockfish owns endgame technique in the planner now. 0 = off (Python + C++).
    endgame_terms: float = 0.0
    # Piece exposure (Dec 4): penalty per unseen square from which a hidden
    # enemy piece could capture a N/B/R (x0.35 if defended). Corpus: v10 lost
    # 5.5 pts/game to hidden snipes of non-pawn pieces vs 1.7 for 1900+ bots.
    # 1.0 = fitted magnitudes (4/4/3 cp per square); 0 = off (v12 behaviour).
    # Dec 4 knobs. Defaults = v12 behaviour; the bisect vs v8 sets the finals.
    kq_exposure: float = 1.0      # king/queen exposure terms (0 = v8)
    delta_prune: float = 1.0      # C++ qsearch delta pruning (0 = v8)
    opening_cap: float = 3.0      # per-move cap for our first 5 moves (0 = off = v8)
    shortlist_threat: float = 1.0 # threat-aware shortlist union (0 = v8)
    sec_pen: float = 0.0          # security penalty (bot/security.py): E[net loss] of the moved piece over tracker worlds; 0 = off (= v14)
    sec_worlds: float = 200.0     # worlds sampled (uniform over the tracker set) for the exposure count
    sec_min_ply: float = 0.0      # active from this ply (replays: helps at plies 16-39 and 40+, harmless at 2-15)
    sec_quiet_only: float = 0.0   # 1 = skip visible captures (capture_risk prices those); all moves tested better
    capture_risk: float = 0.6     # bot/capture_risk.py fog-SEE penalty (A/B 7-3-2 on T=3, 5-3 on T=1; T1+crisk vs v12 6-4)
    opening_book: float = 1.0     # 1.d4 / 1...c6 (corpus; arena-only validation, v13)
    sf_max_worlds: float = 0      # Stockfish only when |S| <= this (0 = always)
    piece_exposure: float = 0.0   # A/B pexp 6-9 (15 valid games): pieces sat safer (exposure 2.01 vs 2.28) but the bot sniped half as much; OFF
    # Win-probability aggregation (decide.aggregate): cp per logit unit at
    # midgame. CORPUS fit (4677 decisive arena games, 167k samples): logit
    # P(win) = 0.40 per pawn of lead overall; by phase 433 cp (plies 10-30),
    # 281 (30-60), 190 (60+) per logit unit; +1 pawn = 65% win, +2 = 79%.
    # planner.wp_scale_for(ply) applies the phase factors. 0 = plain cp mean.
    # REJECTED as default (A/B wp_only 3-13): in cp space one sampled king-capture
    # world (+100k) dominates the mean -> the bot hunts fog snipes, and one king-
    # loss world (-100k) forbids a move -> extreme paranoia. Both distortions are
    # what wins FoW (our wins ARE snipes; our belief under-counts hidden
    # attackers). In P(win) space a snipe world is worth 1/K and a 6% belief
    # risk is accepted. Kept as a config for a decisive-worlds-weighted variant.
    wp_scale: float = 0.0
    # Plausibility prior on world weights: + kernel eval from the OPPONENT's
    # view / plaus_temp (strong opponents' hidden pieces sit where they are
    # useful). 0 = off. Fitted on the corpus with the belief temperature.
    # CORPUS fit (60 games, T1=3): T2 off +0.980 nats over uniform, 400 +1.024,
    # 200 +1.061, 100 +1.114 (fog=True; fog=False +1.039) - the adversarial
    # prior: worlds where their hidden pieces bear on us are more plausible.
    plaus_temp: float = 100.0
    plaus_fog: float = 1.0
    # Opponent-view model (bot/opp_view_sf.py): V = (1-beta) clairvoyant + beta *
    # value after THEIR Stockfish best move on the board they can see, played on
    # the true world. 0 = off (method A). Arena-only validation.
    opp_view_beta: float = 0.0
    # Opening position-frequency prior (bot/opening_prior.py, plies <= 16):
    # log(count + alpha) per world from the 31k-replay corpus. Held-out gain
    # over capmark/3 alone +0.36 nats on the true world. 0 = off.
    opening_prior: float = 1.0
    opening_alpha: float = 1.0   # a=0.1 over-sharpened (A/B wp_prior 5-11); held-out gain equal at a=1
    opp_view_nodes: int = 2000
    # Anytime widening schedule: (k, m) per round; m=None means every allowed
    # move (post risk filter). Wider tail is affordable since the fastvision
    # fog terms + per-turn eval memo (Nov 30).
    widening: tuple = ((8, 6), (8, None), (16, None), (32, None))
    # Depth-2 re-search (Dec 1, after the fog-raid losses): after the widening
    # rounds, the top deep_topk candidates get a pruned 2-ply min-max
    # (our move -> their reply -> our best response) on the last round's world
    # sample. Catches the raid/trap class (ahonj1e0, qkamyn7k, zhgf2qgt ply 32:
    # risk_floor hit 1.000 only after the net closed). 0 disables.
    deep_topk: int = 5
    # C++ search kernel (Dec 2): when the compiled tracker DLL includes
    # ft_search, V(world, move) on the beta=1 path comes from alpha-beta at
    # search_depth with FoW quiescence (no stand-pat while the mover's king is
    # attacked). DLL missing/old -> Python paths, unchanged (fail-open).
    #
    # Depth profile (v4, after the arena showed rounds=1 at depth 4): the
    # widening rounds run depth 3 (~0.4 ms/call locally, so full-width rounds
    # ALWAYS complete even on the slower arena box), and the clock goes into
    # deep_schedule instead: iterative deepening (topk, depth) stages over the
    # leaders with re-ranking between stages. Anytime at every boundary.
    use_cpp_search: bool = True
    search_depth: int = 3
    deep_schedule: tuple = ((5, 5), (3, 6), (2, 7))
    # Method C: the opponent's diffusion belief model (P1's sampler). Path set
    # by entry.py --belief; the opponent samples believed boards of the
    # hypothetical world and picks replies there. bot/opp_view_diffusion.py.
    belief_onnx: str = 'belief/B_capmark_int8.onnx'
    fallback_worlds: int = 3        # worlds for the always-ready PIMC floor


METHODS = {
    # A: exact own worlds, clairvoyant opponent — the PIMC baseline (M2 target).
    # beta=1.0 IS the clairvoyance: the reply distribution collapses onto their
    # true-board best reply, so the belief source is never consulted.
    'A': PlannerConfig(method='A', belief='true', beta=1.0),
    # N: opponent chooses replies from what THEY can see (ghost board,
    # bot/opp_view.py — history-free opp_view_after). beta=0.5 keeps a
    # clairvoyant safety floor: V = 0.5*min_all + 0.5*min_over_their_top3.
    'N': PlannerConfig(method='N', belief='naive', beta=0.5),
    # C: the thesis — the opponent reasons over diffusion samples of its belief
    # (P1's sampler). beta=0.5 keeps a clairvoyant safety floor like N.
    'C': PlannerConfig(method='C', belief='diffusion', beta=0.5),
    # B/D: own worlds from diffusion — declared so the registry is complete;
    # belief_sources raises NotImplementedError until own_worlds exists.
    'B': PlannerConfig(method='B', belief='true', own_worlds='diffusion', beta=1.0),
    'D': PlannerConfig(method='D', belief='diffusion', own_worlds='diffusion'),
}


def for_method(name: str, **overrides) -> PlannerConfig:
    """METHODS lookup with dial overrides, e.g. for_method('A', K=4)."""
    return replace(METHODS[name.upper()], **overrides)
