# Change log — what changed, which part of the bot it belongs to, and the evidence

Schema (the pipeline, in order each move):
`Tracker` (consistent world set) -> `Belief` (weights over worlds) -> `Sampling`
(which worlds/moves a round examines) -> `Evaluator` (value of a world after a
move) -> `Search` (kernel / Stockfish depth) -> `Opponent model` (whose reply we
assume) -> `Choice` (aggregation, risk veto, penalties) -> `Time` (budget per
move) -> `Packaging` (ZIP, arena build). `Tooling` = diagnostics only.

Per-version release notes (what each uploaded build changed, why, and how it did
in the arena): `version_updates/` (README.md maps arena labels to internal ones).

Evidence codes: ARENA = arena games; AB = local self-play A/B (16 games, SE 0.125:
cannot resolve <10% effects); CORPUS = fitted/measured on the 31k arena replays;
POS = reproduced on specific arena positions via bot/replay_debug.py; TEST = unit
or differential suites.

| Date | Ver | Component | Change | Evidence | Commit |
|---|---|---|---|---|---|
| Dec 2 | v3-v5 | Choice | Risk as value penalty + threat overhang; reversal discourager | ARENA losses vclbq6fj/zhgf2qgt diagnosed | ea47949 c650170 |
| Dec 2 | v5 | Search | C++ alpha-beta + quiescence kernel (4.3 Mnodes/s), exact vs Python | TEST 636x2 evals, d1/d2 minimax | 1b986c4 |
| Dec 2 | v7 | Evaluator | Endgame terms (king activity/proximity, rook activity) | one ARENA endgame (y5denfa4) | 7f78924 |
| Dec 3 | v8 | Belief | CapmarkWeighter (P1's capture-mark model) as live backend | held-out log-loss 0.61 -> 0.40 | d75f2ba |
| Dec 3 | - | Search | MVV-LVA ordering (bit-identical values, -27% nodes); delta pruning (-37% nodes, 99.1% same root move) | TEST node counts | d16c761 4242f0c |
| Dec 3 | - | Choice | CRITICAL fix: method-C `ply` wiring crashed the bot at ply 0 | AB (0-6 was the crash) | cb844e9 |
| Dec 3 | v10 | Evaluator | Stockfish 19 as per-world value; plain SF lost 7-9 to the kernel; + fog terms (hybrid) 8-7-1, first piece 11/16 vs 5/16 | AB | 43c898a 2f97f13 |
| Dec 3 | v10 | Belief | Temperature 3 on capmark log-weights: T=1 is WORSE than uniform on the true board (-0.16 nats), T=3 +0.82 (ours) / +1.01 (20 other teams) | CORPUS (calibration, 582 + 20-game sets) | 8ba2adf |
| Dec 3 | v10 | Sampling | Breadth control variate: full-world-set quiescence (C++ ft_qsearch_batch) corrects the 16-world sample; Nxd5 (6jt1yjsi) and Qf6 (rlkq4lbn) gone under all seeds | POS; AB temp+breadth 10-6 | 8ba2adf |
| Dec 3 | v10 | Evaluator | King exposure: -12 cp per unseen square an enemy piece could attack the king from | CORPUS 1406 games: P(sniped<=6 plies) 1.6% -> 30% by exposure | 87d9be4 |
| Dec 3 | v10 | Evaluator | Endgame terms OFF by default (only unvalidated v8->v9 change; v9 0-8 vs v8 9-5) | ARENA | 87d9be4 |
| Dec 3 | v10 | Time | MOVE_CAP 6 s (moves 7-13 burned 10-12 s, moves 25+ starved; Qf6 loss was a 3.4 s budget) | ARENA profile of 8 games | 3113886 |
| Dec 3 | v10 | Choice | Draw steering: repetition becomes a bonus when our own value < -300 cp | AB (half point in g08) | 2f97f13 |
| Dec 3 | v10 | Packaging | Stockfish Linux binary staged with exec bit; Linux dry run under WSL | TEST (WSL game) | 43c898a |
| Dec 3 | v10 | Tooling | replay_debug --seed / --stockfish / --tracker-budget; A/B harness saving replays; corpus scripts | - | various |
| Dec 3 | v11 | Evaluator | Queen exposure -6 cp/unseen attack square | CORPUS 1492 games: hidden queen loss 0.44% -> 1.5-2% | 556922e |
| Dec 3 | v11 | Sampling | Threat-aware round-1 shortlist: union with top-m by breadth B_full (visible pawn on d7 / Bxc2 loss) | POS (bhfup82p) | 928a1f4 |
| Dec 3 | v11 | Time | MOVE_CAP 7.5 s (v10 ended games with 70-140 s unused) | ARENA v10 profile | 556922e |
| Dec 4 | v13 | Evaluator | Piece exposure: N/B 4 cp, R 3 cp per unseen square a hidden enemy piece could capture from (knight squares, open rays, pawn squares), x0.35 if defended; Python + C++ mirrored, toggle configs.piece_exposure | CORPUS fit 2712 games/752k piece-positions; v10 lost 5.49 pts/game to hidden snipes of N/B/R vs 1.72 (1900+) and 3.24 (own band); **AB pexp 6-9 -> REJECTED, default 0** (placement got safer but our own sniping halved) | 4a0dfdf |
| Dec 4 | - | Analysis | Whole-corpus + v10 forensics: material decides (75% of losers down >=3 at the kill), 95% of kills by hidden attackers, conversion 47% vs 73% (1900+), the leak is hidden snipes of non-pawn pieces; top bots all open 1.d4 | CORPUS (NOTES Dec 4) | - |
| Dec 4 | - | Evaluator | Head-to-head arena v8 (kernel) vs v12 (SF hybrid), 17 games at 60+1: v8 10-7; v12 loses after making the first swing in 7/10 losses; queen grabs recaptured by hidden pieces | AB (local_games/v8_vs_v12*) | - |
| Dec 4 | v13? | Choice | Capture-risk penalty on capture moves: P(hidden recapture by destination exposure in our observation) x capturer value x 0.8, scale 0.6 (bot/capture_risk.py, v13 worktree) | CORPUS fit 3000 games/33k captures; **AB crisk 7-3-2 (0.667)** on T=3, 8-4 on the T=1 base (final), T1+crisk vs v12 8-4 | 81cb16f |
| Dec 4 | v13? | Time | Time manager v4: horizon = max(12, 50 - moves played) instead of /16; ~5.2 s flat to move 45 at 180+2 (v12 arena games ended at 13-37 s after 100+ plies, 2 repetition draws) | ARENA v12 clocks; **AB tm4 at 180+2: 0-3-1 -> REJECTED** (final clocks equal; flat spend just moved depth out of the opening) | v13tree cf392ec only |
| Dec 4 | v13 | Belief | belief_temp 3 -> 1: T=3 wins calibration (log-loss) but loses decisions; kernel bot T=3 4-8 vs v8, T=1 7-5; SF hybrid + T=1 6-0 (running) vs v8 | AB bisect vs v8 worktree; SF+T1 vs v8 9-3, vs v12 **15-8-1 over 24 (0.646)** | 81cb16f |
| Dec 5 | v14 | Belief / Sampling | Belief-guided truncation above the score cap: score every world from kernel bitboards (ft_dump), keep top-1536 by capmark (+128 random); replaces the uniform random subset | CORPUS 437 positions: P(true world kept) 0.96/0.91/0.77 at |S| 1.5-4k/4-10k/10-20k vs 0.66/0.26/0.11 random; root cause of black 36% vs white 70% (black opening |S| ~10x); **AB v13+topk vs v8 10-1 valid (11-1 raw)**, vs v12 settings 7-4 valid (8-4 raw), topk vs random 7-4 valid (8-4 raw; feature fires on few moves at 60+1 self-play) | e7781aa |
| Dec 7 | v15 | Tracker | Likelihood-ordered cap (Harrison's origin/tracker-weighted-cap merged: ft_set_prior feeds capmark marginals to the C++ cap when |S| >= 5000; configs.tracker_prior, configs.tracker_keep_top 0.7) | ARENA replays, 70 v11-build games: true world absent from S 10.4% -> 0.6% (white), 14.9% -> 4.8% (black) at 0.7 (0.5: 0.7% / 7.8%); the 18 LOST v14 games: 17.6% of moves -> 3.7% (0.7) / 1.4% (0.5), truth at the losing decision 10/18 -> 14/18 (16/18 at 0.5); pooled 0.7 best (3.1% vs 3.9%); AB 60+1 15-20, 180+2 4-4-1 (wash: fires on 15% of self-play moves) | ed78b0b, 591820f; ZIP SHA 7b390b2d |
| Dec 7 | - | Analysis | v14 autopsies: snipe losses in LOST games are 39% tracker (truth not in S), 18% belief (<2% mass on the sniper), 18% accepted risk; king-loss decisions 8/18 truth absent; leak H_snipe 4.30/g (1900+ 1.72), 7 of 14 losses vs 1600+ include a hidden queen capture; first swing 40% but conversion 65% / resilience 62% | ARENA 50 games (NOTES Dec 7 afternoon) | - |
| Dec 7 | - | Opponent model | Stockfish opponent-view reply (opp_view_beta 0.3, in the tree since v11, first real test): **AB 1-11 -> REJECTED**, stays 0. Doubles engine calls: the candidate finished 0 rounds on 7-8 moves per game vs 1-2 for the reference at 60+1 | AB oppview (local_games/oppview) | - |
| Dec 7 | - | Evaluator | Piece exposure retested on the v15 base (piece_exposure 1.0 vs 0): **AB 6-6** (6-9 on the v12 base) -> stays OFF | AB pexp15 | - |
| Dec 7 | v16? | Evaluator | Queen exposure x2 (12 cp per unseen attack square on our queen; configs.queen_exposure) | **AB 6-5-1** at 60+1 -> stays 1.0 | v16 worktree |
| Dec 8 | - | Analysis | v15 arena drop (8-10-2 after 20, perf 1481 vs v14 1710) investigated: code inert outside the prior; prior ON is faster; snipe exposure IDENTICAL with the prior off/on on the same games; Elo-model expected-vs-actual: v14's last 20 were +4.0 games hot, v15's first 20 -1.6. Not a regression. Same pattern at v11->v12. New rule: judge at 40+ games by actual-minus-expected | ARENA (NOTES Dec 8) | - |
| Dec 7 | v18? | Choice | Hang-risk penalty (bot/hang_risk.py, configs.hang_risk): for quiet moves, expected loss of the moved piece to a HIDDEN attacker already in place, exact over the top-512 scored worlds with the bot's own weights (sample-independent; captures left to capture_risk, visible attackers to the search). Arena v15 k6lvabhg Qa3 (private stderr: 489 worlds held, rounds=3, 5.2 s, still played a move the belief priced as 99.5% queen loss): penalty 895 cp; 18-45 ms per move | **AB 4-8 -> REJECTED as an expected-loss term** (fired on 20-64 moves per game: taxes every move with a little hidden-attacker mass, which the sampled worlds already price; the bot turned passive). Guard mode (fire only at P(loss) >= 0.9 and >= 250 cp: configs.hang_min_mass / hang_min_loss) under A/B | v18 worktree |
| Dec 7 | v17? | Choice | King-capture value cap in the aggregate mean (decide.aggregate win_cap; configs.win_cap 1500 under test): one +100k world in 14 no longer outbids a certain bishop (arena v15 loss fd1n9pis: Bc5 into a known queen for a 7% king-on-c5 world). King-loss veto and lam worst-case untouched | AB wincap 6-5 valid + wincap2 7-5 = **13-10 over 23** at 60+1; 180+2 match running | v17 worktree |
| Dec 7 | v16? | Evaluator | Seen key piece weight x4 (32 cp per N/B/R/Q/K standing inside enemy vision; joint residual fit -33 cp, z=-7; configs.seen_key) | **AB 7-5 then 4-7-1 = 11-12-1 over 24** at 60+1 -> stays 1.0 (the fit's strongest surprise does not win games) | v16 worktree |
| Dec 7 | v16? | Evaluator | Vision term: +7 cp per square of our vision minus theirs (joint residual fit +8/square, z=12; configs.vision_term, Python + C++) | **AB 5-6-1** at 60+1 -> stays 0; the game-level correlation did not turn into decisions that win | v16 worktree |
| Dec 7 | v16? | Evaluator | Endgame pawn term: +60 cp x endgame phase per pawn (joint residual fit: pawn worth -19 + 92 x phase beyond Stockfish; configs.pawn_fog, Python + C++) | **AB 6-6** at 60+1 (self-play games rarely reach the phase where it binds) -> stays 0 | v16 worktree |
| Dec 7 | v16? | Tracker | Parked worlds: the cap's discards survive in a side tier and rejoin S when they catch up (Tracker::park_tail / advance_parked, ft_set_park, configs.tracker_park) | 18 lost v14 games: truth absent 3.7% (prior) -> 1.5% (prior + park); tracker time x1.8 on heavy games; **AB 180+2 5-5-1 valid** (5-6-1 raw, one sleep forfeit): no game-level cost or gain, as with the prior | v16 worktree |
| Dec 7 | - | Analysis | Joint residual fit vs Stockfish depth 3 (46k positions): seen key piece -33 cp (we use 8), king exposure -12 (validated), vision +8/square, pawn -19 + 92 x phase, queen exposure +13 (sign conflict with the mechanism fit; not flipped). Knobs seen_key, vision_term, pawn_fog, queen_exposure | CORPUS (NOTES Dec 7 evening); AB vision / seen4 / qexp2 running | v16 worktree |
| Dec 7 | - | Analysis | Corpus fog piece values: 1600+ N 2.7 / B 3.0 / R 4.6 / Q 8.0 pawns (pawns worth more under fog, late Q 7.2); vision diff at equal material 48% -> 60% for +5..+11 squares | CORPUS 255k positions (piecevalues.py) | - |
| Dec 7 | - | Evaluator | Invisible-attack bonus (0.08 x value for attacks on their pieces from squares they cannot see; symmetric) | CORPUS: unseen attacks taken 27% next move, 65% free; **AB 5-7 self-play (final), 7-5 vs v8 (v14 alone 10-1) -> REJECTED, default 0** | 55a5f71 |
| Dec 7 | - | Analysis | Bait term (visible piece defended only by unseen pieces): profitable subset worth +0.013 pts per occurrence -> not built | CORPUS 1500 games | - |
| Dec 4 | v13 | Choice | One-move opening book: 1.d4 as white, 1...c6 as black (configs.opening_book) | CORPUS: all ten 1900+ bots open 1.d4; 1...c6 72% vs e4 / 56% vs d4 for 1800+; our 1...Nf6 25% / 36% in arena v12 (black 5-11-2). ARENA-only validation | v13 |
| Dec 4 | v13 | Tooling | Runtime toggles kq_exposure, delta_prune, opening_cap, shortlist_threat, sf_max_worlds for bisects; ab3.py two-tree harness; abstats.py per-side capture accounting | - | v13 |
| Dec 4 | - | Evaluator | Stockfish gated to |S|<=16 vs kernel-only: 6-2-4 (engine earns its cost when the position is nearly known); full hybrid kept since SF+T=1 beats v8 | AB sfgate | v13c |
| Dec 4 | - | Analysis | Anchor (all post-v8 knobs off) 5-7 vs v8: the toggles account for the v8->v12 difference | AB | v13d |

## v14 release note (Dec 5 build, ZIP SHA-256 199991c7869ed3c6a77f98386bf109b36597a600669b47ad49ed4cd5dc6374be)

Base: v12 (arena label v11: Stockfish-19 per-world hybrid, exact C++ tracker, capmark belief, threat-aware shortlist, breadth control variate, opening + plausibility priors, adaptive engine budget, 7.5 s move cap). Four changes:

1. **Belief temperature 3 -> 1** (`configs.belief_temp`). T=3 maximises log P(true world) but the planner samples 16 worlds and averages; a flattened posterior spreads the sample over implausible worlds. Bisect vs the real v8 tree: kernel bot T=3 4-8, T=1 7-5; Stockfish hybrid + T=1 9-3 vs v8 and 15-8-1 vs the T=3 setting over 24 games.
2. **Capture-risk penalty** (`bot/capture_risk.py`, `configs.capture_risk` 0.6): every capture move is charged P(hidden recapture | exposure of the destination in our own observation) x capturer value x 0.8, fitted on 33k corpus captures (queen x pawn at high exposure is a losing move on average). A/B 7-3-2 on the T=3 base, 8-4 on the T=1 base; poisoned-capture losses 1.75 -> 0.83 pts/game.
3. **One-move book** (`configs.opening_book`): 1.d4 as white, 1...c6 as black. Every 1900+ bot opens 1.d4; 1...c6 scores 72% vs e4 / 56% vs d4 for 1800+ players; our 1...Nf6 went 25% / 36%. Arena-only validation.
4. **Belief-guided world selection** (`bot/beliefs.py` score_fields, `tracker.dump_fields`, `configs.belief_topk`): above the 1536-world score cap, every world is scored from the kernel's bitboards in numpy and the most believed 1536 (+128 random) are kept instead of a uniform random subset. Root cause of black's 36% vs white's 70%: black carries one extra unknown opponent move, its opening world sets are ~10x larger, 35% of black moves were above the cap and the true world survived the random cut with probability 1536/|S|. Measured on 437 corpus positions: true world kept 96% / 91% / 77% at |S| 1.5-4k / 4-10k / 10-20k vs 66% / 26% / 11% before. Confirmation: v14 vs v8 10-1, vs the v12 settings 7-4 (W-L-D, 60+1 self-play).

Also in the tree, OFF by default: piece exposure (A/B 6-9), time manager v4 (0-3-1), win-probability aggregation (3-13), opponent-view engine model, bisect toggles (kq_exposure, delta_prune, opening_cap, shortlist_threat, sf_max_worlds). All W-L-D figures are 12-game matches unless stated; treat single matches as +-14%.

## Arena record by version
v1 2-29 (uniform everything) · v4 11-5 · v5 1472 perf · v8 14-10 (perf 1602, CI 1422-1795, field 1514) · v9 2-12 · v10 69-2-95 (perf 1517, CI 1438-1590, field 1573; Elo 1360 -> 1472; on the 11 opponents both faced v8 58% vs v10 54%: no evidence v8 was stronger) · v11 (queen exposure, shortlist, 7.5 s) · v12 (opening prior, plausibility, adaptive engine budget; arena 16-18-2 after 36, Elo 1472 -> 1495, white 11-7 / black 5-11-2) · v13 (belief_temp 1, capture risk, book; ZIP SHA 926b961e, built 385e60c)

## In progress (Dec 3 night) — see bottom entries as they land
1. Choice: win-probability aggregation (sigmoid of cp, scale fitted on CORPUS material-lead -> result).
2. Belief: plausibility prior = opponent-view kernel eval / T2 on top of capmark/T1 (fit on CORPUS).
3. Belief: opening position-frequency prior from the corpus for plies <= 16.
4. Opponent model: their best reply on the board THEY can see (Stockfish), beta-mixed with clairvoyant.
5. Opponent model: fingerprint the opponent from early observations -> per-opponent opening prior.

| Dec 3 | v12 | Choice | Win-probability aggregation: values -> sigma(cp/scale) before the (1-lam) mean + lam worst-case; certainty-equivalent cp returned so thresholds hold. Risk-averse when ahead (conversion), risk-seeking when behind | CORPUS fit 4677 decisive games: 0.40 logit/pawn; phase scales 433/281/190 cp (plies <30/<60/60+); TEST | (this commit) |
| Dec 3 | v12 | Belief | Opening position-frequency prior (plies <= 16) from the 31k corpus, log(count+0.1) per world; data belief/opening_prior.npz (180k keys, 1.4 MiB) | CORPUS held-out 621 positions: capmark/3 +1.58 nats, prior alone +1.51, combined +1.94 | (this commit) |
| Dec 3 | v12 | Belief | Plausibility-prior hook (opponent-view kernel eval / T2), OFF until the joint (T1, T2) fit lands | CORPUS fit running | (this commit) |
| Dec 3 | v12 | Opponent model | Stockfish opponent-view value: their best move on the ghost board they can see, played on the true world, beta-mixed with clairvoyant (bot/opp_view_sf.py). OFF by default: only the arena can validate (self-play opponents are fog-blind too) | smoke clean at beta 0.5 | (this commit) |
| Dec 3 | v12 | Belief | Plausibility prior ON: + opponent-view kernel eval (fog terms incl.) / 100 on the log-weights | CORPUS joint fit (60 games): capmark/3 +0.980 -> +1.114 nats with T2=100 fog=True; monotone, grid extended | (next commit) |
| Dec 3 | - | Opponent model | Per-opponent opening prior ORACLE: identity known, +2.435 nats vs population prior +1.975 (193 held-out positions) -> fingerprinting worth building | CORPUS | - |
| Dec 3 | - | Opponent model | Runtime fingerprinting REJECTED: identifying the opponent from world-set consistency with each player's games reaches 11-25% top-1 (57 players, plies 6-16); the posterior-weighted prior scores -2.679 vs population -2.566 (oracle -2.253). The identity signal is not in the opening positions. Not shipped | CORPUS (198 held-out positions) | - |
| Dec 3 | v12 | Search | Adaptive Stockfish node budget: EMA nodes/s scales budgets so a depth-3 call stays ~3.5 ms wall on the arena box (measured 7.9 ms/call there vs 3 ms locally -> only round 1 completed -> Bxc2) | ARENA stderr bhfup82p | (next commit) |
| Dec 3 | v12 | Sampling | Breadth pass: initial cost estimate 100 us/pair (arena measured 58-238), cap 15% of budget | ARENA stderr | (next commit) |
| Dec 3 | - | Choice+Belief | A/B wp_prior (WP aggregate + opening prior a=0.1 vs v11 cfg): 5-11, candidate won the first piece in 2/16 games vs 14/16 -> systematic early material loss. Shuffling ruled out (reversals 2.4% vs 3.2%). Suspects: opening prior a=0.1 (unseen worlds 11x down-weighted; truth unseen 38% of the time) and/or the WP aggregate. Split A/Bs running: WP alone; prior alone at a=1 | AB (first 6 games under CPU contention) | - |
| Dec 3 | v12 | Choice | diag['value'] (draw-steering input) decoupled from the WP aggregate: plain weighted cp mean of the chosen row | design (the certainty-equivalent runs lower under uncertainty) | (this commit) |
| Dec 3 | v12 | Belief | Opening prior smoothing alpha 0.1 -> 1.0 (unseen worlds were 11x down-weighted vs seen-once; held-out gain equal) | CORPUS; AB wp_prior 5-11 | (this commit) |
| Dec 4 | - | Choice | Win-probability aggregation REJECTED (A/B wp_only vs v11 cfg: 3-13, first piece 6 vs 10, sniped while ahead 2). Mechanism: in cp space one sampled king-capture world (+100k) dominates a move's mean (the bot hunts fog snipes = how we win) and one king-loss world forbids a move (paranoia that compensates the belief's under-count of hidden attackers); P(win) space erases both. wp_scale default 0, code kept for a decisive-worlds-weighted variant | AB | (this commit) |
| Dec 4 | v12 | Belief | Opening prior (a=1) SHIPS: A/B prior_only vs v11 cfg 11-5, first piece 10/16 vs 6/16, 0 losses while ahead | AB | (this commit) |
| Dec 4 | v12 | Packaging | v12 = v11 + opening prior + plausibility prior (T2=50) + adaptive engine budget + breadth cost fix; WP aggregate and opponent-view model present but off | AB + CORPUS + ARENA stderr | (this commit) |
