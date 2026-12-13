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
    # Likelihood-ordered tracker cap (Harrison, tracker-weighted-cap): feed the
    # capmark marginals to the C++ cap when |S| >= 5000 so truncation keeps the
    # most believed worlds (truth-in-S 92% -> 97% on v4+ games). 0 = uniform cap.
    tracker_prior: float = 1.0
    # Share of the cap filled by the most likely worlds under that prior; the rest is a uniform
    # sample for diversity. Truth absent per move: 18 lost v14 arena games (813 moves) off 17.6%,
    # 0.7 3.7%, 0.5 1.4%; 70 v11-build games (~2800 moves) 0.7 W 0.6% / B 4.8%, 0.5 0.7% / 7.8%,
    # 0.3 1.0% / 5.7%. Pooled, 0.7 keeps the truth most often (3.1% vs 3.9%) -> Harrison's 0.7.
    # Dec 8 (lane B, 187 real cap moments / 35 cap-reaching lost games): 0.85 keeps the truth through a cut
    # 97.7% vs 97.1% and leaves it absent 1.57% vs 1.92% of moves -> 0.85 (zero code, replay evidence only).
    # Dec 9 (P2): pure top-K (1.0) on prior + 0.5 * path weight; 121 arena cap games truth absent
    # 5.00% -> 2.53% with tracker_cap 300k + weight_mode 1; AB 180+2 vs v17 13-10-1 (kernel only).
    tracker_keep_top: float = 1.0
    # Parked worlds (tracker/cpp, v16): the cap's discards survive in a side tier and rejoin S
    # when they catch up and S has room; 0 = off. Value = parked-group cap. Dec 7 autopsy: 4 of
    # v14's 18 losses had S collapsed to 1-3 wrong boards; on those 18 games the true world is
    # absent 3.7% of moves with the prior alone, 1.5% with parking; 12 v14/v15 games 5.7% -> 0.3%.
    # AB 180+2 5-5-1 valid (self-play rarely hits the cap, so the arena-replay retention is the
    # evidence). Cost: +4 s per game, 14/777 updates past the 1.5 s tracker budget by <= 0.4 s;
    # the catch-up stops at 0.8 of the tracker budget (all of it when S emptied).
    tracker_park: float = 100000
    # Dec 8 enumeration (P2, tracker/PROGRESS.md "Dec 8"; defaults = v17 behaviour):
    # tracker_bnb 1 = branch-and-bound expansion (candidates scored by the cap prior
    # without being built; only the kept ones are built), tracker_park_merge 1 = a
    # caught-up parked group merges into a full S cut by the prior, tracker_prior_min =
    # |S| from which the cap prior is fed (v17 5000; the pass costs ~2 ms), tracker_cap =
    # live set cap (0 = the --cap flag / 100k).
    tracker_bnb: float = 0
    tracker_park_merge: float = 0
    tracker_prior_min: float = 5000
    tracker_cap: float = 300000
    # tracker_backlog 1 = parents an expansion never reached (time) are parked at that
    # observation and re-advanced first (StrangeFish2 backlog) instead of dropped.
    # tracker_weight_mode 1 = each world carries a path log-weight (uniform-random
    # opponent: -log #moves of the parent per opponent move, logsumexp over merged
    # paths); the cap ranks by prior + tracker_weight_lambda * weight.
    tracker_backlog: float = 0
    tracker_weight_mode: float = 1
    tracker_weight_lambda: float = 0.5
    # Dec 7 residual-fit terms (boardeval/evaluator.py comments). All neutral in 60+1 A/B (vision
    # 5-6-1, pawn 6-6, seen_key x4 11-12-1, queen x2 6-5-1) -> kept off / at 1.0; 0/1 = off/fitted.
    vision_term: float = 0.0      # +7 cp per square of vision difference
    pawn_fog: float = 0.0         # +60 cp per pawn x endgame phase
    seen_key: float = 1.0         # scale on the 8 cp "key piece inside enemy vision"; fit says ~4
    queen_exposure: float = 1.0   # scale on the queen exposure part alone (6 cp/square)
    # Cap on a sampled world's value in the aggregate mean (decide.aggregate win_cap; v16). 0 = off.
    # Bounds the snipe hunt: with 1500, a 7% king-capture world adds ~105 cp instead of ~7000
    # (fd1n9pis Bc5: +8367 -> -171). The king-loss veto and the worst-case term are untouched.
    # AB: 60+1 6-5 valid and 7-5 (13-10 over 23), 180+2 9-3 (W 5-1, B 4-2); pooled 22-13 (0.63).
    win_cap: float = 1500.0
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
    invisible_attack: float = 0.0 # bonus for attacking their pieces from squares they cannot see (corpus: 27% taken next move, 65% free); A/B pending
    delta_prune: float = 1.0      # C++ qsearch delta pruning (0 = v8)
    opening_cap: float = 3.0      # per-move cap for our first 5 moves (0 = off = v8)
    shortlist_threat: float = 1.0 # threat-aware shortlist union (0 = v8)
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
    # ---- Dec 8 batch (boardeval/CANDIDATES.md). Default = v16 behaviour unless the comment says shipped. ----
    # 1. Exact belief-based recapture risk (bot/capture_risk.py): 'table' = v16 corpus table; 'exact' = belief
    #    mass (over the top crisk_worlds scored worlds) of worlds where a HIDDEN enemy piece (king included)
    #    attacks the landing square after the move; 'mix' = 50/50 of both. Applies to captures, quiet queen
    #    landings and promotions (queen_risk scales the two non-capture classes; 0 = captures only).
    capture_risk_mode: str = 'table'
    crisk_worlds: int = 512
    queen_risk: float = 1.0
    # 2. win_cap redesign (decide.aggregate): terminal_value > 0 maps king-capture worlds (v >= 40000) to this
    #    cp value BEFORE the mean, so "mate in some worlds" stops tying with "quiet +1800" (lane E: at cap 1500
    #    every move saturates once the position is worth 1500+ everywhere). win_cap still clips the rest.
    #    AB 60+1 vs the tree defaults: 7-5 and 8-4 (15-9 pooled, W 7-5 / B 8-4) -> SHIPS Dec 8 (v17).
    terminal_value: float = 2500.0
    # 3. Conversion mode (bot/conversion.py): belief-weighted material lead >= conv_lead cp switches the turn to
    #    conv_lam / conv_risk_cap / conv_crisk (x on capture_risk); behind by conv_lead reverses lam/risk_cap
    #    toward 0.1 / 0.35. 0 = off.
    conversion_mode: float = 0.0
    conv_lead: float = 300.0
    conv_lam: float = 0.35
    conv_risk_cap: float = 0.15
    conv_crisk: float = 2.0
    # 4. Two belief temperatures: the 16-world SAMPLE keeps belief_temp (T=1 wins decisions), the WEIGHTS used
    #    by aggregate / veto / breadth use belief_temp_weight (T=2-3 wins calibration by +1.0 nats). 0 = same.
    belief_temp_weight: float = 0.0
    # 5. Scored-set size (entry --score-cap falls back to this): truth in the scored set 75.5% -> 85.8% at 4096.
    #    AB 180+2 vs v17 defaults: 8-3-1 then 8-4 (16-7-1 pooled, 0.69) -> SHIPS Dec 8 (v18).
    score_cap: int = 4096
    # 7/8. Opening book (bot/opening_book.py + belief/opening_book.json): opening_book 1 = one-move book
    #    (1.d4 / 1...c5 since Dec 8: c5 beats c6 by 0.03-0.10 under every estimator), 2 = observation-keyed
    #    table to ply book_max_ply with edge >= book_min_edge.
    book_max_ply: int = 10
    book_min_edge: float = 0.02
    # 10. Stockfish-aware round admission (bot/planner.py): predict a round's cost from this turn's ms per
    #    pair; shrink k / skip to the deep stage when it cannot finish before the deadline. 0 = off.
    round_admission: float = 0.0
    # 11. Time manager profile (bot/timeman.py): 'v16' | 'front' (lane D) | 'endgame' (lane E).
    tm_profile: str = 'v16'
    # 12. Decision audit line in stderr ([bot] audit ...). SHIPPED on: tooling only, never changes a move.
    audit: float = 1.0
    # 15. Anti-repetition when winning: a repeated (observation, move) costs rep_win_tax cp per recurrence
    #    once our last value exceeds rep_win_value (od1dv534: Qh4-h8-h4 at +600 threw half a point). SHIPPED.
    rep_win_tax: float = 200.0
    rep_win_value: float = 300.0
    # 13. Stockfish fast path (bot/sf_search.py, Dec 8): plain-board prep instead of set_fen(fen()), bitboard memo
    #    key, synchronous raw UCI transport instead of python-chess's asyncio thread. Engine command stream and
    #    values proven identical on 320 pairs; Python share per pair 0.45 -> 0.14 ms, transport -1.5 to -2.4 ms
    #    under 2-core contention (the arena box). 0 = python-chess transport (sets FOW_SF_RAW=0 before start).
    sf_raw: float = 1.0
    # Breadth clip (Dec 8 poisoned-capture autopsy, scratchpad poison/report.md): clip the breadth control
    #    variate's qsearch values with win_cap / terminal_value like decide.aggregate clips V. Without it B_full
    #    carries unclipped +100k king-capture worlds (40 mate worlds at 5% mass = +5000 cp added to every column
    #    of the capture; 3 of the 13 reproduced poisoned queen captures, incl. the two game-losing ones). 0 = off.
    #    Offline acceptance
    #    (poison/clip_acceptance.md, 48 positions x 2 seeds): the +-2000-6000 cp artefact is gone (5vmxa8kd
    #    f6f1 +2011 -> -1005), every big king trap kept, two more played, one 2% gamble that happened to win
    #    dropped; fires on 1.6% of decisions so self-play cannot judge it -> arena.
    breadth_clip: float = 0.0
    # B_full under the sampler's epsilon-mixed measure (B_sample already is). Split out of breadth_clip Dec 8
    #    evening: the first bclip A/B (clip + this, 60+1) went 2-9-1 and 7-4-1, and the offline acceptance covered
    #    the clip alone; the measure change touches every decision, the clip 1.6%. 0 = pure softmax (v17).
    breadth_mixed: float = 0.0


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
