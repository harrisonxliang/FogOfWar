# Equilibrium-finding and imperfect-information search under tight compute (FoW chess, 180 s + 2 s, 2 cores)

Scope note. This file builds on two earlier notes and avoids repeating them:
- `../Imperfect information game bot strategies/game_theoretic_search.md` covers headline results and ablations for Libratus, Pluribus, Modicum, ReBeL, SoG, DeepNash and Obscuro, and the "naive root matrix game is not a game" argument.
- `pimc_fixes.md` covers the Long et al. predictors, αμ, EPIMC, ISMCTS, Skat inference, and paranoid vs overconfident play.

New here:
- Obscuro's implementation details from its pseudocode and appendix.
- The ZS21/KLSS dark-chess setup.
- Three open-source, scaled-down Obscuro implementations. One of them is built for what looks like this same 2-core arena, with measured compute breakdowns and world-count tradeoffs.
- The 2019 RBC results for CFR-based bots.
- Penumbra's caution/paranoia ablation.
- Determinization-count studies and variance-reduction methods.

PDFs that WebFetch could not parse were extracted locally with pypdf (RBC 2019 paper, the QMUL PI-MCTS paper). Items marked "(snippet only)" come from search summaries and were not verified against full text.

Arena facts used throughout:
- 180 s + 2 s per game, 15 s init, 4 GiB per bot, no network.
- "2 physical cores / 4 threads, shared by both bots"; the opponent is paused on your turn, so there is no pondering, and paused time isn't charged. — [smhgeo422/fog-of-war-chess-bots README (MIT 6.7980 team repo)](https://github.com/smhgeo422/fog-of-war-chess-bots)

---

## Q1. Obscuro: how its search works in detail, per-move compute, and what can be scaled to 2 cores / ~3 s

### Takeaway
Each turn Obscuro builds one imperfect-information subgame and solves it with last-iterate PCFR+ while two threads grow the tree with a PUCT-guided, one-sided expansion. The subgame consists of:
- the tree carried over from the previous turn,
- topped up with uniformly random consistent positions until the root infoset holds 256 positions,
- where each fresh position is a singleton opponent infoset: the opponent is assumed perfectly informed there.

Leaves get one Stockfish-14 MultiPV depth-11 call per expanded node. The searches average about 1.07M nodes, 14.4k infosets and 10.7 plies on a 6-core desktop.

Three open re-implementations show that a heavily scaled-down version fits a 2-core / 180+2 arena:
- **Misty:** 32 worlds, 2,000-leaf cap, Stockfish depth 1, single thread, about 5 s/move.
- **mist-c:** a 2-core-arena C port.
- **obscuro-chess:** a JavaScript port.

At a fixed 5 s, Misty found that 32 root worlds beat 64, 128 and 200. The binding resource is CFR iterations, not world coverage.

### Cited Findings

**Obscuro: subgame construction (pseudocode, Fig. 9 `ConstructSubgame`)**
- "While |I| < min{|P|, MinInfosetSize}" it draws a random state s from P \ I and adds it to our infoset I and to an opponent infoset J = {s}. `MinInfosetSize` = 256. Each such state gets alternate value min{ṽ(s), v*}, and the Resolve prior is α(J) = ½(y(J)/Σy(J′) + 1/m). — [Obscuro, arXiv 2506.01242](https://arxiv.org/html/2506.01242)
- The subgame is built "incorporating the saved computation from the previous move" plus the sampled positions. "At newly-added nodes h, the opponent is assumed to have perfect information." — [Obscuro](https://arxiv.org/html/2506.01242)
- Sampling from P is uniform. A model of opponent behaviour is listed as future work. — [Obscuro](https://arxiv.org/html/2506.01242)
- Opponent infosets are defined by sequences: h ∼ᵢ h′ iff they "have the same sequence for player i". The order-k knowledge sets come from connectivity through shared infosets. — [Obscuro](https://arxiv.org/html/2506.01242)
- Carried over from the previous search, on average: 181,421 nodes and 3,162 infosets. — [Obscuro](https://arxiv.org/html/2506.01242)

**Obscuro: expansion, leaves and solver**
- PUCT with C = 1, using the empirical variance σ of values, initialized with two prior samples of −1 and +1. — [Obscuro](https://arxiv.org/html/2506.01242)
- Leaves use Stockfish 14 in MultiPV mode at depth 11, which "gives evaluations for all children of z in a single call", so there is one engine call per expanded node. Values are clamped to [−1, +1]. — [Obscuro](https://arxiv.org/html/2506.01242)
- The solver is PCFR+ keeping "only the last iterate" (no average strategy). The rationale: random stopping times mix the last few iterates, and PCFR+ is conjectured to converge in the last iterate. Typical Nash gap is about half a pawn. The Resolve gadget uses PRM+. New infosets are initialized with all regret on Stockfish's best child. — [Obscuro](https://arxiv.org/html/2506.01242)
- Gadget switching: Maxmargin when all margins are nonnegative, otherwise Resolve. — [Obscuro](https://arxiv.org/html/2506.01242)
- Threads: one lock-free CFR thread plus two locked expansion threads sharing the tree. The time budget is "set heuristically based on the amount of time remaining". At the deadline, expansion stops first and CFR stops "after a delay". — [Obscuro](https://arxiv.org/html/2506.01242)
- Mixing (m > 1) is allowed only when the computed strategy is believed safe. It mixes over up to 3 stable actions under Maxmargin and plays the top action under Resolve. `MaxSupport` = 3. — [Obscuro](https://arxiv.org/html/2506.01242)

**Obscuro: statistics and hardware**
- Average depth 10.7 plies, 1,070,552 nodes and 14,404 infosets per search, average |P| = 17,264. — [Obscuro](https://arxiv.org/html/2506.01242)
- Human matches ran at 3+2 on a 6-core Intel i5. Ablations ran on a 64-core EPYC using 10 cores (5 per side) at 5 s/move. — [Obscuro](https://arxiv.org/html/2506.01242)
- No CFR iteration counts, node rates or memory figures are given. — [Obscuro](https://arxiv.org/html/2506.01242)

**Obscuro: exact ablation records** (each row is Obscuro against the ablated version)

| Ablation | Games | Obscuro's score (W =D L) |
|---|---|---|
| Purification off | 1,000 | 70.2% (+662 =79 −259) |
| KLUSS off | 1,000 | 58.0% (+532 =96 −372) |
| One-sided GT-CFR off | 10,000 | 53.3% (+4535 =1583 −3882) |
| Non-uniform Resolve prior off | 10,000 | 53.3% (+4595 =1478 −3927) |
| Simple eval ("SE Obscuro") | 1,000 | 81.9% (+787 =63 −150) |

- SE Obscuro vs ZS21: 55.0% (+5258 =486 −4256) over 10,000 games.
- 1/8 s vs 1/16 s per move: 56.4% (+5162 =943 −3895) over 10,000 games.
- [Obscuro](https://arxiv.org/html/2506.01242)

**Misty (open source; Python front end, Rust core; follows Obscuro)**

*Belief:*
- Exact enumeration rebuilt every ply. Production cap is 16,000,000 positions, with a uniform sample above the cap. The worst game peaked at 7.7 GB of RAM.
- Over 216 human games, the median decision faced 74 boards. One in ten faced more than 7,000. The maximum was 82M, and 346M in self-play.
- [Misty write-up](https://brianhliou.com/posts/misty-fog-of-war-engine/)

*Search:*
- 32 equal-weight root worlds with no opponent model. PCFR+ over one shared tree "keyed by each player's observation history".
- Order-2 scope: leaves within three confusion steps can expand, and the band between one and two steps is re-solved.
- Leaf cap of 2,000 leaves per move; after that, passes refine the mix on a fixed tree.
- Leaf value `tanh(centipawns/500)`, from Stockfish 18 at depth 1 (one thread, 16 MB hash).
- Example 5 s move: 20,768 iterations, with the top two moves separated by 0.0017.
- [Misty write-up](https://brianhliou.com/posts/misty-fog-of-war-engine/)

*Time per move (913 moves):*

| Component | Time | Share |
|---|---|---|
| Equilibrium pass (CFR) | 3.91 s | 69% |
| Stockfish on new leaves | 0.61 s | 11% |
| Rest of expansion | 0.18 s | 3% |
| Leaf selection | 0.16 s | 3% |
| Scope | 0.06 s | 1% |
| Outside search | 0.68 s | 12% |

The belief update averages 6 ms. CFR "walks the whole tree on every iteration": no partial pruning, and one thread rather than Obscuro's 1+2 split. — [Misty write-up](https://brianhliou.com/posts/misty-fog-of-war-engine/); [TalkChess post by the author](https://talkchess.com/viewtopic.php?p=997934)

*Root-world tradeoff (same position, 5 s):*

| Root worlds | CFR iterations | Tree nodes |
|---|---|---|
| 32 | 45,068 | 6,322 |
| 128 | 10,645 | 25,291 |
| 200 | 5,958 | 43,070 |
| 256 | 4,958 | 52,557 |

"In head-to-head games at a fixed 5 seconds, 64, 128, and 200 worlds each lost to 32 in every cell but one." — [Misty write-up](https://brianhliou.com/posts/misty-fog-of-war-engine/)

*Departures from Obscuro, with measured effects:*
- Carrying the tree between moves was built in v1.1 and removed in v1.2. In the opening it cost about 125 cp on the true board and ran 21% fewer iterations.
- Gifts not built.
- Resolve only; Maxmargin never shipped.
- The blueprint covers about 38% of worlds at small |P| and about 0 at scale. Without it the safety gadget "over-defends", so the gadget runs only in the opening.
- Forcing a mix went 0 wins, 7 losses, 1 draw.
- [Misty write-up](https://brianhliou.com/posts/misty-fog-of-war-engine/)

*Guards:*
- Guard checks (hanging major pieces, king safety across the belief) run last and "replaced the search's choice on 17% of moves".
- One profiled decision spent 1.2 s in guards.
- [Misty write-up](https://brianhliou.com/posts/misty-fog-of-war-engine/)
- A bug in the safety check subtracted only the captured piece's value, so giving a queen for a defended rook "looked like a small loss". Misty walked into this in two real games. Version 1.6 hardening targeted "king walks into hidden captures" and "major-piece hangs in fog". — [How Misty Plays](https://mistboard.com/blog/misty)

*Strength:* the author reports no rating, saying "version numbers are not ratings". — [Misty README](https://github.com/brianhliou/misty)

**mist-c (clean-room C port, aimed at "a 2-core, 4 GiB tournament arena")**
- 64 sampled worlds. GT-CFR v1 reaches about 310k nodes per move at the arena budget. A two-ply belief subgame decides in 37 ms (mean over 57 decisions).
- Belief update takes 0.023 s at a 100k cap (mean |P| 11,796) and 0.089 s at a 1M cap (mean |P| 42,946). The true position was lost 442 times at the 100k cap and 161 times at the 1M cap, over 40 games.
- A move model fitted on 2,029 arena games gains "0.63 nats per move over uniform" (top-1 27.7%).
- Results at 180+2:

  | Opponent | Result (W-L-D) |
  |---|---|
  | "TA-P replica" | 6-1-1 |
  | "IAmAVirus v25" | 4-0-2 |
  | Misty | 0-8 |

- KLUSS/2-KLUSS, the gadgets and carry-over (milestone M4) are not implemented.
- [mist-c README](https://github.com/htansetiawan/mist-c)

**obscuro-chess (JavaScript; Stockfish 18 lite, single-threaded WASM)**
- One batched MultiPV call scores all children of an expanded node.
- Two fog terminals are explicit: capturing the enemy king, and leaving your own piece capturable.
- 32 worlds by default, 96 maximum.
- Posterior-weighted world sampling (α = 1) vs uniform (α = 0) changed centipawn loss by only −0.86 ± 1.66 cp (2,044 paired positions, not significant). The README notes this referee is "blind to information value".
- The README says several of the paper's choices are "measurably worse" at JavaScript tree sizes.
- [obscuro-chess README](https://github.com/opowell/obscuro-chess)

### Inferences
- **How I² actually arises in Obscuro (inference from the pseudocode):** fresh samples are always singleton opponent infosets, i.e. the opponent is omniscient there, as in PIMC. Order-2 structure comes from the tree carried over from earlier turns and from nodes the expansion reaches whose opponent-observation sequences coincide.
  - So an Obscuro-like solver started from scratch each move (as Misty does after v1.2) gets its I² layer only from within-search expansion of our own alternative moves and histories.
  - This is cheaper and weaker than the paper's version, but it is the configuration that measurably works on small budgets.
- **Compute gap vs our arena:**
  - Obscuro: about 6 cores × (3+2 time allotment), with 1M nodes and depth-11 MultiPV leaves.
  - Our arena: 2 shared cores, about 3 s/move, no pondering. That is roughly 10-20× less compute (rough estimate).
  - Misty's 5 s single-thread budget is the right reference point: a 3 s budget on one core gives about 60% of Misty's iterations; using both cores (one CFR, one expansion) could recover parity.
  - Memory is the hard limit. Misty's 16M-position cap peaked at 7.7 GB, above our 4 GiB, so our 100k-world tracker cap is the right regime.
- **What scales down well (in order of evidence):**
  1. Leaf evaluator depth: depth 1, essentially a quiescence-level eval, is enough when the CFR tree supplies the depth (Misty). Our C++ qsearch kernel (`ft_qsearch_batch`) is a drop-in for "Stockfish depth 1".
  2. World count: 32 beat 64-200 at 5 s (Misty).
  3. Tree carry-over: dropping it was better at small budgets (Misty, −125 cp when kept).
  4. Mixing: deterministic top move (Misty 0-7-1 when forced to mix; Obscuro purification 70.2%).
  5. Maxmargin and gifts: skippable (Misty).
- **What does not scale away:** evaluator quality. Obscuro vs SE Obscuro is 81.9%, about +262 Elo by the logistic formula. Hidden-capture guards are also needed: even an Obscuro-style search needed an explicit guard that overrode 17% of moves. This matches our diagnosed weakness. The search alone did not stop walks into hidden attacks, and guard bugs (pricing a loss as only the captured piece) reproduced it.
- **Direct relevance:** mist-c's opponents ("TA-P replica", "IAmAVirus v25") and its 2-core/4 GiB/180+2 target suggest the same course arena. Misty beat that port 8-0 there. This is weak, small-n evidence that a scaled-down full-tree PCFR+ beats a two-ply-subgame version under our constraints. There is no published head-to-head of Misty against a PIMC+Stockfish bot like ours.

### Gaps
- Obscuro's per-move CFR iteration counts, node rate and exact I² node counts are not reported (appendix text truncated / absent).
- No published strength figure for Misty, obscuro-chess or mist-c against PIMC-style bots or rated humans.
- Whether Misty's "order-2 scope" corresponds to Obscuro's unfrozen I² \ I¹ band or to something weaker could not be verified from its write-up.

---

## Q2. KLSS, ReBeL, Student of Games, DeepNash (R-NaD), depth-limited solving: what transfers, what doesn't, and the cheapest viable variant

### Takeaway
Only the "small subgame + CFR + engine leaves" core transfers.

- **1-KLSS (ZS21):** used 200 particles, Stockfish-13 depth-11 leaves, and no expansion beyond the current infoset on 6 cores. It was "the first strong AI for dark chess" (estimated about 2000), but lost 9-1 to an FM and 85.1% to Obscuro.
- **ReBeL, SoG and DeepNash:** need TPU/GPU-cluster self-play and PBS-sized value-net inputs. Infeasible.
- **Depth-limited solving's multi-valued leaves:** the cheapest transferable idea, at K× leaf cost.

The cheapest viable variant with evidence behind it is the Misty configuration (Q1). A depth-2 belief subgame (EPIMC-like) is cheaper still, but its FoW evidence comes only from 4×4 Dark Chess.

### Cited Findings

**ZS21 / KLSS dark-chess setup**
- Order-k knowledge set S^k = "the set of nodes that are at most distance k−1 away from S in G" (infoset hypergraph). k-KLSS fixes the strategy outside the closure of I^k and solves the rest. The paper focuses on k = 1. — [Zhang & Sandholm 2021, arXiv 2106.06068v2](https://arxiv.org/html/2106.06068v2)
- Dark chess implementation:
  - At least L = 200 particles (root states), topped up by uniform sampling from the infoset. The infoset "rarely exceeds about 10^7 nodes".
  - Stockfish 13 at depth 11, scores squashed by tanh(x/τ) with τ = 6 pawns as reported.
  - Iterative deepening over a trunk. Does not expand beyond the current infoset (pure 1-KLSS, no blueprint to freeze to).
  - "a single machine with 6 CPU cores."
  - Acknowledged unsafe approximations: transposition merging ("over-optimism"), approximate leaf values ("not theoretically sound"), clamped evals, ignoring draw rules, particle sampling.
  - [arXiv 2106.06068v2](https://arxiv.org/html/2106.06068v2)
- Results:
  - Beat a baseline 59.5-40.5 (100 games).
  - An author rated about 1700 on chess.com won 2 and lost the rest of 20+ games.
  - Lost 9-1 to FM Luis Chan (2416).
  - Estimated about 2000.
  - [arXiv 2106.06068v2](https://arxiv.org/html/2106.06068v2)
- Three safety fixes: (1) fold each subgame solution permanently into the blueprint; (2) re-solve only an independent, ancestor-closed set of infosets; (3) "affine equilibrium" when re-solving everywhere from a Nash blueprint, unexploitable by any NE opponent. — [arXiv 2106.06068v2](https://arxiv.org/html/2106.06068v2)
- Obscuro's KLUSS (unfreezing I² \ I¹) beat the frozen version 58.0%, and full Obscuro beat ZS21 85.1%. — [Obscuro](https://arxiv.org/html/2506.01242)
- Misty found that, without a blueprint, the safety gadget over-defends, so it uses the gadget only in the opening. — [Misty write-up](https://brianhliou.com/posts/misty-fog-of-war-engine/)

**ReBeL / SoG / DeepNash (compute; details in `game_theoretic_search.md`)**
- ReBeL's value-net input "grows linearly with the number of infostates in a public state", and it names Recon Chess intractable. — [ReBeL, arXiv 2007.13544](https://ar5iv.labs.arxiv.org/html/2007.13544)
- SoG used AlphaZero-scale TPU resources. — [SoG, arXiv 2112.03178](https://arxiv.org/html/2112.03178v2)
- DeepNash used 768 learner TPUs plus 256 actor TPUs. — [DeepNash, arXiv 2206.15378](https://ar5iv.labs.arxiv.org/html/2206.15378)

**Depth-limited solving**
- At the depth limit the opponent picks among K continuation strategies (Modicum: 4-10). Real-time solving went from −57 to +6 mbb/g vs BabyTartanian8, against −10 for single-value leaves. — [Brown, Sandholm, Amos, arXiv 1805.08195](https://ar5iv.labs.arxiv.org/html/1805.08195)

### Inferences
- **What 1-KLSS buys in FoW chess:** with only our infoset sampled and every opponent node a singleton (perfectly informed opponent), the solve is per-world minimax with one shared root move. That is PIMC with a deeper shared trunk. ZS21's 85.1% loss to Obscuro, and the 58% KLUSS ablation, both locate the value in the opponent-uncertainty (I²) band.
- **Consolidated feasibility verdicts for our arena** (inference; costs are rough estimates):

| Method | Offline need | Per-move need | Verdict |
|---|---|---|---|
| Full Obscuro (256 worlds, SF d11 MultiPV, 1M nodes, 6 cores, carry-over, gadgets) | none | about 10-20× our budget | **No** as specified |
| Misty-scale Obscuro (32 worlds, ≤2k leaves, depth-1 leaves, PCFR+ last iterate, top-move commit, fresh tree each move, guards) | none (optional move prior) | about 3-5 s on 1 core; CFR dominates (69%) | **Yes, best-evidenced option**; a planner rewrite in C++ |
| 1-KLSS (ZS21) | none | 200 particles, SF d11, 6 cores | Expensive, and ≈ deep PIMC; **not worth it** on its own |
| ReBeL / SoG (PBS + CVPN + GT-CFR) | TPU/GPU-cluster self-play | net inference per leaf | **No**; keep only the GT-CFR grow-while-solving loop |
| DeepNash (R-NaD policy, no search) | 1,000+ TPUs | one forward pass | **No**; keep only the <3% thresholding and value-bounds safety filter |
| Depth-limited multi-valued leaves (K opponent "styles" at leaves) | none | K× leaf evals | **Yes, cheap add-on** to either PIMC or a small CFR tree |
| Learned value net at leaves (ReBeL-lite) on the RTX 4070 offline | moderate (hours to days of GPU) | CPU ONNX inference per leaf | **Possible** but unproven; quality must beat qsearch/Stockfish d1 or it's a net loss (Obscuro's 81.9% eval ablation cuts both ways) |

- **Cheapest viable variant**, ordered by cost and evidence:
  1. Keep PIMC. Add Modicum-style multi-valued leaves plus a DeepNash/Misty-style safety guard computed over all tracker worlds.
  2. A depth-2 imperfect-information subgame over about 32 worlds with opponent infosets keyed by their observation (EPIMC d = 2 plus I²), solved by PCFR+ over cached leaf values.
  3. Misty-scale growing-tree PCFR+.

### Gaps
- No published measurement of Misty-scale Obscuro against a PIMC bot; the relative gain of (2) and (3) over strong PIMC is unknown.
- I found no CPU-only, ReBeL-lite learned-value result for any chess variant.

---

## Q3. Fixes for strategy fusion and non-locality (ISMCTS, αμ, ensemble determinization, fog-aware opponent models): measured gains over plain PIMC and their cost

### Takeaway
At equal iteration budgets across 12 tabletop games, ISMCTS "consistently matches or outperforms" PI-MCTS. The benefit concentrates where hidden information persists. αμ changes only 1-3% of bridge decisions, costs about 13× PIMC (M = 3 with TT), and still assumes an omniscient opponent. "Fog-aware" opponent knobs that just weaken the opponent's information in playouts (Penumbra's caution/paranoia) showed no significant effect.

The fixes with large measured effects in FoW-like games all model the opponent's uncertainty inside a solved subgame: Obscuro's KLUSS (58%), and EPIMC d = 2-3 in 4×4 Dark Chess (from the earlier note). Also important in practice: explicit hidden-capture guards (Misty overrides 17% of moves).

### Cited Findings
- **PI-MCTS vs IS-MCTS across 12 games** (Ravichandran, Goodman & Lucas; 4,000 iterations, 10,000 in follow-up):
  - "IS-MCTS consistently matches or outperforms PI-MCTS across all evaluated games."
  - Gains are largest when hidden information persists: in Hearts and Stratego, PI-MCTS beat open-loop MCTS by 5%, rising to 10% at higher budgets.
  - In Poker, PI-MCTS matched or beat IS-MCTS only at 100-500 determinizations with high budgets.
  - When information resolves quickly, "the benefits of determinization are offset by budget fragmentation".
  - "No aggregation strategy shows a consistent advantage."
  - [QMUL PI-MCTS evaluation (PDF)](https://tabletopgames.ai/assets/pdf/PIMCTS.pdf)
- **Penumbra caution and paranoia** (RBC, Elo ±18-19):
  - Caution κ = share of playouts where the opponent sees a small state set (ℓ = 4 instead of 128). Paranoia φ = mixing in the playout minimum.
  - The grid over κ, φ ∈ {0, 10, 20, 30}% ranged 1666-1726. The best cell (20% caution, 10% paranoia, 1726) is within error bars of the baseline (1711).
  - Higher paranoia trended worse: 1666-1691 at 30%.
  - UCB1 vs a PUCT variant, c ∈ {1, 2, 4}: all within error bars.
  - [Clark, DSMCP / Penumbra, arXiv 2110.01810](https://ar5iv.labs.arxiv.org/html/2110.01810)
- **Penumbra's search vs network alone:**
  - Penumbra plays at "approximately 4,000 nodes per second", with 4,096 unweighted particles and ℓ = 128.
  - PenumbraMixture (with playouts) rated 1747 ± 11; PenumbraNetwork (no playouts) 1376 ± 9. The search is worth about 370 Elo.
  - It plays randomly above 9 million possible states.
  - [arXiv 2110.01810](https://ar5iv.labs.arxiv.org/html/2110.01810)
- **αμ (bridge):** M = 3 with a transposition table and cuts costs 1.228 s vs 0.096 s for PIMC. It changes 1-3% of decisions, and doubling worlds from 20 to 40 helped PIMC about as much. — [Cazenave & Ventos, arXiv 1911.07960](https://arxiv.org/pdf/1911.07960) (details in `pimc_fixes.md`)
- **Obscuro's opponent-uncertainty layer:**
  - KLUSS on vs off: 58.0% (+532 =96 −372).
  - One-sided expansion (only the expanding player explores; the other follows its CFR strategy): 53.3%.
  - [Obscuro](https://arxiv.org/html/2506.01242)
- **Guards in an equilibrium engine:** Misty's guards (hanging major pieces, king safety across the belief) replaced the search's move 17% of the time. Its fixes targeted "king walks into hidden captures" and "major-piece hangs in fog". — [Misty write-up](https://brianhliou.com/posts/misty-fog-of-war-engine/); [How Misty Plays](https://mistboard.com/blog/misty)
- **Fog terminals in obscuro-chess:** leaving your own piece capturable is scored explicitly as a fog terminal in the tree. — [obscuro-chess README](https://github.com/opowell/obscuro-chess)
- **OOS:** Online Outcome Sampling (Lisý, Lanctot & Bowling, AAAI 2015) is an online MCCFR that targets the current infoset with importance sampling. Its exploitability falls with search time, unlike ISMCTS, and it "ties or outperforms ISMCTS given sufficient time" (snippet only). Later work (Šustr et al. 2021) argues OOS is only locally consistent (snippet only). — [Maastricht record](https://cris.maastrichtuniversity.nl/en/publications/online-monte-carlo-counterfactual-regret-minimization-for-search-/)

### Inferences
- **ISMCTS:** the tabletop result is at equal *MCTS iterations* with random rollouts. Our planner's strength comes from alpha-beta/Stockfish tactics, which MCTS handles poorly. Switching to ISMCTS would discard the engine for a weaker per-node evaluator.
  - Verdict: **low priority**. If tree search over information sets is wanted, the growing-tree PCFR+ of Q1 achieves the same "one strategy per infoset" property and keeps engine leaves.
- **αμ:** it fixes strategy fusion, which earlier project measurements found negligible within 3 ply, and not non-locality. Verdict: **not worth its 13× cost** here.
- **Fog-aware opponent playout knobs (Penumbra):** reducing the opponent's information in playouts did not help significantly, and more paranoia trended negative. This agrees with the earlier finding that a ghost-board opponent model hurt. Opponent ignorance helps only when solved for jointly with our strategy (Obscuro), not when hard-coded into playouts.
- **Our "50% danger yet chose the move" failure:** this is not strategy fusion or non-locality. With an omniscient per-world opponent, PIMC is maximally pessimistic about hidden attackers in the worlds it samples. The likely causes are sampling and aggregation:
  - With about 8 worlds, a 50% danger event shows up in 4 ± 1.4 of them (binomial SD), and in 0-2 of them about 14% of the time.
  - Alternatively, the downside in danger worlds is undervalued, as in Misty's piece-value-only guard bug.
  - Fixes of the kind Misty needed:
    - **Guard over all tracker worlds.** Price the exposure as P(danger) × (full material swing from a short qsearch in the danger worlds), computed over the whole tracker set rather than only the sampled ones.
    - **Hard veto above a threshold.** This complements a soft penalty.
  - This is a cheaper and better-evidenced first step than any equilibrium rewrite.

### Gaps
- No head-to-head of ISMCTS vs PIMC in 8×8 FoW chess or RBC with engine evaluation.
- No published ablation of Misty's guards (win rate with vs without); only the 17% override rate.

---

## Q4. Regret-based root decision rules (regret matching / CFR over our moves × sampled positions × replies): done in RBC/FoW? Results?

### Takeaway
Yes. In the 2019 RBC competition two CFR bots placed mid-to-high:
- **genetic:** CFR on a 3-4 level tree where the opponent picks any observation-consistent placement. Ranked 4th of 21.
- **Marmot:** MC-CFR with online outcome sampling. Ranked 6th.

Both lost to StrangeFish's expectation-over-sampled-boards rule. Organizers noted both out-performed their raw move quality: Stockfish move-rank 11th and 14th respectively. That suggests the probability reasoning helped but was outweighed by shallow tactics.

In FoW, Misty and mist-c are regret-based (PCFR+) and the stronger of the two, Misty, uses a full growing tree rather than a root-only matrix. No study isolates a root-only regret rule against PIMC averaging.

### Cited Findings
- **2019 RBC bot descriptions:**
  - genetic (rank 4): "Assumes the opponent can choose any observation-consistent placement of its pieces at each decision point". Builds a tree "up to four levels… (Usually 3 are used for performance.)" Leaves use a custom engine plus a per-player uncertainty term. "Approximately solves the partial game tree using CFR", plus heuristics that encourage checks.
  - Marmot (baseline, rank 6): "modified Monte Carlo counterfactual regret minimization (MC-CFR)… leveraging online outcome sampling… to importance sample histories", with a heuristic determinized evaluation plus an uncertainty measure.
  - StrangeFish (rank 1): "Chooses moves to maximize the change in position advantage averaged across a random sample of possible board states." It had "20 more total wins than the second-place bot and a winning record against every bot individually."
  - wbernar5 (rank 5): pure maximin over up to 500 states.
  - Oracle (rank 3): plurality vote.
  - LaSalle (rank 2): averaging over generated boards.
  - [Gardner et al., First International Competition in Machine RBC, PMLR 123 (PDF)](http://proceedings.mlr.press/v123/gardner20a/gardner20a.pdf)
- **Organizers' outlier analysis:**

  | Bot | Mean Stockfish move-rank (rank) | Competition rank |
  |---|---|---|
  | Marmot | 9.82 (14th) | 6th |
  | genetic | 7.74 (11th) | 4th |
  | StrangeFish | 4.67 (3rd) | 1st |

  The organizers' reading: CFR "approaches, which are intended to approximate optimal probabilities of actions accounting for the opponent's probabilistic knowledge… may have provided some strength that was lost by a less-thorough analysis of potential long-term move impacts." — [Gardner et al. 2020](http://proceedings.mlr.press/v123/gardner20a/gardner20a.pdf)
- **Trout as the tier separator:** trout (a single board estimate plus Stockfish) separated the two performance tiers, illustrating "the difficulty of improving upon naive approaches". — [Gardner et al. 2020](http://proceedings.mlr.press/v123/gardner20a/gardner20a.pdf)
- **Misty's framing:** it "minimizes regret across the sampled worlds" rather than picking the best average, over one tree with observation-keyed infosets. — [How Misty Plays](https://mistboard.com/blog/misty); [Misty write-up](https://brianhliou.com/posts/misty-fog-of-war-engine/)
- **Course-arena ports:** mist-c's first decision procedure is "a two-ply belief subgame" (37 ms per decision). The MIT 6.7980 team repo describes a "reduced Obscuro" with "a depth-2 subgame and PCFR+". — [mist-c](https://github.com/htansetiawan/mist-c); [smhgeo422 repo](https://github.com/smhgeo422/fog-of-war-chess-bots)

### Inferences
- **The genetic formulation is a trap for us.** Letting the opponent choose the board makes the root a worst-case-over-worlds game. That is Parker's paranoid model, which collapses toward passivity in large infosets (see `pimc_fixes.md` §3). A root regret rule is only meaningful if:
  - worlds are chance nodes weighted by our belief, **and**
  - opponent replies are constrained to be identical across worlds the opponent cannot distinguish (I²).
- **Without I², regret matching over (our move) vs (chance worlds, per-world best reply) converges to the expected-value argmax.** It is mathematically the same decision as PIMC averaging, with extra iterations. Our existing planner already gets this.
- **Minimal root regret rule worth building** (inference; cost is a rough estimate):
  - **Structure:**
    - Our K ≈ 8 candidate moves × about 32 worlds × about 4 alternative versions of *our* position per world, consistent with the opponent's observation history.
    - Opponent replies R ≈ 6-8 per opponent infoset, keyed by (their board, their post-move observation).
    - Leaf = qsearch or Stockfish d1-3 value.
  - **Cost:** about 32 × 4 × 8 × 8 ≈ 8k leaf evals, about 0.1-0.5 s with a C++ qsearch. PCFR+ over the cached tensor takes milliseconds per 1,000 iterations.
  - **Result:** a 2-ply EPIMC-with-I². Expect it to differ from PIMC on a small fraction of moves (bridge αμ: 1-3%). Evaluate only on positions where per-world best moves disagree.
- **Evidence ranking:** a full growing tree (Misty) beat a two-ply subgame port (mist-c) 8-0 in what appears to be the same arena. That suggests the gain needs tree depth, not just a root rule. With n = 8 and confounded implementations, this is weak evidence.

### Gaps
- No published FoW or RBC experiment isolating "root regret matching with I²" vs "PIMC mean" at equal compute.
- The 2022 RBC tournament reportedly had bots trying CFR variants (search summary mentions Kevin), but I could not verify the details. The earlier note's source describes Kevin as an opponent-model plus expectation bot.

---

## Q5. How many sampled worlds are needed for stable PIMC decisions, and how to reduce variance

### Takeaway
There is no universal number. Published curves are inverted-U or threshold-then-plateau, and the optimum depends on how much search each world gets:
- Misty: 32 worlds beat 64-200 at 5 s.
- QMUL tabletop study: peaks that are game-dependent.
- Cribbage: plateau at about 75 or more determinizations.
- Kermit (Skat): saturates at about 160.
- Bridge αμ: doubling 20 → 40 worlds is worth about one extra level of αμ.

Variance-reduction methods with quantified gains exist mainly in MCCFR: VR-MCCFR baselines give about 1,000× lower variance and 10-100× faster convergence. I found no FoW- or RBC-specific study of stratified, importance-weighted or clustered world sampling. obscuro-chess found posterior-weighted vs uniform sampling indistinguishable on centipawn loss.

### Cited Findings
- **Misty:** at 5 s, 32 root worlds gave 45,068 iterations vs 4,958 at 256. 64, 128 and 200 worlds each lost to 32 "in every cell but one". The author recommends keeping 32: "More worlds cut iterations faster than they add coverage." — [Misty write-up](https://brianhliou.com/posts/misty-fog-of-war-engine/)
- **QMUL PI-MCTS:**
  - Performance "improves as D increases, before declining at higher values… optimal D is game dependent."
  - Mechanism: as D grows, "per-tree budgets shrink, search becomes shallow, and visit counts across trees converge toward one per action, making the policy approach… random decisions."
  - Poker needed D = 100-500 at 10,000 iterations.
  - [QMUL PI-MCTS (PDF)](https://tabletopgames.ai/assets/pdf/PIMCTS.pdf)
- **Cribbage:** fewer than 75 determinizations did worse against a 500-determinization player; 75-400 gave about 50%. (snippet only) — [Churchill et al., Cribbage MCTS comparison](https://www.cs.mun.ca/~dchurchill/publications/pdf/necec17cribbage.pdf)
- **Whitehouse thesis:** at a fixed budget, PIMC is "sensitive to the ratio between determinizations and MCTS iterations per determinization", with a peak as D varies. There is "slightly more benefit to increasing the number of determinizations beyond 30 when the number of UCT iterations is low." (snippet only) — [Whitehouse PhD thesis](https://etheses.whiterose.ac.uk/id/eprint/8117/1/Feb%2016%20-%20FINAL.pdf)
- **Particle counts in strong engines:**

  | Engine | Worlds / particles |
  |---|---|
  | Obscuro | 256 |
  | ZS21 | 200 or more |
  | Penumbra (RBC) | 4,096 unweighted particles (each a set of up to 128 states) |
  | StrangeFish2 (RBC) | all boards, "or for as large of a random sample as time allows" |

  Sources: [Obscuro](https://arxiv.org/html/2506.01242); [arXiv 2106.06068v2](https://arxiv.org/html/2106.06068v2); [arXiv 2110.01810](https://ar5iv.labs.arxiv.org/html/2110.01810); [StrangeFish2 README](https://github.com/ginoperrotta/reconchess-strangefish2)
- **Weighting the root sample:**
  - Obscuro's Resolve prior α(J) = ½·(reach-weighted) + ½·uniform beat uniform 53.3% (10,000 games). — [Obscuro](https://arxiv.org/html/2506.01242)
  - obscuro-chess, posterior-weighted (α = 1) vs uniform (α = 0) sampling: −0.86 ± 1.66 cp over 2,044 paired positions (not significant). Reach weighting β = 1 vs 0: +2.25 ± 1.61 cp (not significant, slightly worse). — [obscuro-chess README](https://github.com/opowell/obscuro-chess)
- **VR-MCCFR (Schmid et al. 2018):** rewriting sampled values with state-action baselines (control variates) stays unbiased. It cuts empirical variance by "about three orders of magnitude", speeds convergence about 10×, and allows CFR+ with sampling for about 100×. "Given a perfect baseline, the variance… can be reduced to zero." (abstract) — [arXiv 1809.03057](https://arxiv.org/abs/1809.03057)
- **Importance sampling in RBC:** Marmot used outcome sampling to "importance sample histories that are consistent with the current history". It ranked 6th of 21 in 2019. — [Gardner et al. 2020](http://proceedings.mlr.press/v123/gardner20a/gardner20a.pdf)
- **Uncertainty size and outcome:** in RBC 2019, bot rank "tends to improve with the ability to reduce the number of possible opponent states", though minimizing them is not sufficient. StrangeFish's median was 19 states, ranked 6th on that metric, but it won. — [Gardner et al. 2020](http://proceedings.mlr.press/v123/gardner20a/gardner20a.pdf)

### Inferences
- **Why the optimum is small when search is the bottleneck:** decision noise has two parts, world-sampling variance and per-world search error. Each extra world costs a full engine search.
  - With PIMC + Stockfish, our ~8-16 worlds sits at Misty's regime (32) only if per-world search is cheap.
  - Since our decisions rest on about 8 worlds, the binomial SE of a 50%-danger event is √(0.25/8) ≈ 0.18. That is too noisy to separate a hidden-attack move from a safe alternative.
  - Two remedies follow: evaluate many more worlds more cheaply (depth-1/qsearch, Misty-style), or remove the danger term from the sampled part entirely (below).
- **Variance-reduction methods ranked for our planner** (inference; standard Monte Carlo technique, not FoW-tested):
  1. **Rao-Blackwellize the danger term.** Compute "is the destination or a hanging piece attacked, and what is the qsearch swing" over *all* tracker worlds (up to 100k; bitboard attack tests cost microseconds) or over the belief model's analytic marginal. Sample only the residual positional value with the 8-16 Stockfish worlds. This directly targets "belief said 50% danger, planner still moved".
  2. **Common random numbers / paired comparison.** Evaluate every candidate move on the *same* world set and compare per-world differences. Variance of the difference ∝ Var(a) + Var(b) − 2Cov(a, b), which is small when worlds affect both moves alike. Check that the planner never mixes world sets across moves (e.g., when deadlines truncate the world loop for some moves only).
  3. **Control variate from a cheap evaluator.** Value ≈ cheap_qsearch(all N worlds) + mean over sampled worlds of [stockfish − cheap_qsearch]. The correction has low variance when the two are correlated. This is the VR-MCCFR baseline idea applied to PIMC.
  4. **Stratified sampling** on decision-relevant features: e.g., stratify worlds by "attacker present on the move's landing square / king zone or not", or by where the opponent's queen is, so rare high-impact strata are always represented, then reweight by stratum probability.
  5. **Importance sampling toward danger worlds** with likelihood-ratio weights. Unbiased but higher variance if the proposal is poor; stratification is the safer version.
  6. **Clustering worlds** by observation-relevant features (e.g., identical opponent piece placement on squares within reach of our candidate moves) to deduplicate engine calls. Worlds that differ only in distant pieces give near-identical evals, so the effective world count rises at no cost.
  7. **Adaptive sample size.** Add worlds only for the top 2-3 candidates when their paired difference is within about 2 SE (racing / successive halving). Spend the rest of the budget elsewhere.
- **Belief weighting:** Obscuro's half-belief, half-uniform root (53.3%) and obscuro-chess's null result for full posterior sampling together suggest tempering our learned belief toward uniform when choosing root worlds. Using the raw belief is not supported. This is consistent with the Skat note's overconfidence pitfall.

### Gaps
- I found no FoW, RBC or Kriegspiel study of stratified, importance-weighted or clustered world sampling, nor of control variates in PIMC. All methods above are standard Monte Carlo technique applied by inference.
- The Cribbage and Whitehouse figures are from search snippets, not verified full text.
- No published "worlds needed vs decision-flip rate" curve for 8×8 FoW chess. It could be measured offline by re-running the planner with 8/16/32/64 worlds on logged positions and recording argmax stability.
