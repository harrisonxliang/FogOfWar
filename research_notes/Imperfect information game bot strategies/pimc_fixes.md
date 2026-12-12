# Improving PIMC / determinization search, and choosing one action robustly across sampled worlds

Scope note: primary-source numbers below were read from the papers' full text unless marked "(abstract/snippet only)". The "Inferences" bullets apply the findings to the FoW-chess bot described in the brief: 8-32 sampled boards, depth 3-7 alpha-beta per board, opponent omniscient in each world, weighted-mean aggregation plus a small worst-case term, and a king-risk penalty.

---

## 1. PIMC failure modes and the Long/Sturtevant/Buro/Furtak (2010) predictors: when does PIMC work, and where does FoW chess fall?

### Takeaway
Frank & Basin's two errors (strategy fusion, non-locality) do exist, but they only cost games when particular tree structures appear. Long et al. (2010) predict that PIMC is strong when leaf correlation is high, bias is extreme, and the disambiguation factor is high (hidden information is revealed quickly). PIMC is weak in poker-like games with low correlation and df≈0. FoW chess is mixed. Positions where one move decides the game (a king capture, a hanging piece) lower local leaf correlation. Information sets grow and shrink rather than shrinking steadily, which breaks the df model. Strongly biased positions (after a material swing) help PIMC.

### Cited Findings
- **Strategy fusion:** PIMC assumes it can play a different strategy in each world, but a player cannot tell those worlds apart and must play one strategy. It only causes an *error* when two conditions both hold: (1) one subtree contains moves whose values are anti-correlated across worlds, and (2) some other root move is guaranteed good in all worlds. Otherwise PIMC merely overestimates the value. — [Long et al. AAAI 2010](https://cdn.aaai.org/ojs/7562/7562-13-11092-1-2-20201228.pdf)
- **Non-locality:** a node's value can depend on parts of the tree outside its subtree, because the opponent uses private information to steer play toward regions that favor them. A min player who looks uninformed can infer the world from max's earlier choice, while PIMC models that min player as moving randomly. — [Long et al. 2010](https://cdn.aaai.org/ojs/7562/7562-13-11092-1-2-20201228.pdf)
- **Definitions:**
  - Leaf correlation (lc): the probability that sibling terminal nodes have the same payoff.
  - Bias (b): the probability that correlated leaves favor one player.
  - Disambiguation factor (df): how fast a player's information set shrinks each time they move.
  - All three can be estimated in real games with random playouts: measure correlation and bias at "pre-terminal" nodes, and df as the shrink ratio of the consistent-world count between a player's turns. — [Long et al. 2010](https://cdn.aaai.org/ojs/7562/7562-13-11092-1-2-20201228.pdf)
- **Synthetic-tree setup:** depth 8, 8 worlds per player, 10,000 trees per parameter triple, PIMC vs a CFR equilibrium player. — [Long et al. 2010](https://cdn.aaai.org/ojs/7562/7562-13-11092-1-2-20201228.pdf)
- **Synthetic-tree results:**
  - PIMC is worst when leaf correlation is low, both in absolute terms and relative to random play. The authors' explanation: with anti-correlation near the leaves, PIMC "always believes that the critical decisions are going to come 'later'", so it treats early moves as unimportant.
  - Extreme bias helps PIMC somewhat.
  - Low df gives good absolute PIMC scores only because random play also does well in such games; PIMC's gain over random grows with df.
  - At df 0.7-0.9, low correlation even helps PIMC, because the game becomes perfect-information quickly.
  - [Long et al. 2010](https://cdn.aaai.org/ojs/7562/7562-13-11092-1-2-20201228.pdf)
- **Measured values in real games:**
  - Skat and Hearts: correlation 0.8 to nearly 1.0, df ≈ 0.6. That region of the synthetic space predicts PIMC loses only about 0.1 points per game (payoffs in [-1,1]) against equilibrium and gains about 0.4 over random.
  - Kuhn poker: lc = 0.5, b = 0.5, df = 0. As player 2, PIMC is exploited by a best response: −0.166, against an equilibrium value of +0.056.
  - [Long et al. 2010](https://cdn.aaai.org/ojs/7562/7562-13-11092-1-2-20201228.pdf)
- **Real-game cost of PIMC's theoretical flaws:**
  - Skat: about 15% of games are still undecided with 3 tricks left. In those, PIMC loses 0.42 tournament points (TP) per deal against a CFR solution, which works out to 0.063 TP per deal overall, or about 11.3 TP over 180 deals, against a TP standard deviation of 778.
  - Bridge: Ginsberg's lattice search, which fixes part of PIMC's problem for declarer play, gained only 0.1 IMP per deal.
  - [Long et al. 2010](https://cdn.aaai.org/ojs/7562/7562-13-11092-1-2-20201228.pdf)
- **Within-game variation:** Long et al. note that a game is not a single point in parameter space but "a cloud of parameters depending on the strength of each hand". They suggest detecting per-position which technique to use. — [Long et al. 2010](https://cdn.aaai.org/ojs/7562/7562-13-11092-1-2-20201228.pdf)
- **Frank & Basin (AAAI 1998), bridge problem set:** Monte Carlo sampling solves only 66% of problems. Their vector minimaxing and payoff-reduction minimaxing (PRM) both outperform it, and PRM solves over 95%. (abstract only) — [Frank, Basin, Matsubara AAAI 1998](https://mlanthology.org/aaai/1998/frank1998aaai-finding)
- **ISMCTS results by domain (Cowling et al. 2012):**
  - In Phantom (4,4,4), "the effects of strategy fusion are particularly detrimental", so ISMCTS beats determinization.
  - In Dou Di Zhu, overall strength is equal: determinized UCT 43.6%, ISMCTS 42.3%, cheating (perfect-information) UCT 56.5%.
  - But in the 1,421 of 5,000 deals where cheating UCT was significantly better than determinization, i.e. where hidden information matters, ISMCTS is significantly better than determinization. In the other deals, determinization is better.
  - [Cowling, Powley, Whitehouse IEEE TCIAIG 2012](https://eprints.whiterose.ac.uk/75048/1/CowlingPowleyWhitehouse2012.pdf)
- **FoW chess information sets:** a player's set of consistent positions can rise "from hundreds up to millions and then back down to hundreds, in a matter of a few moves". The game is "highly tactical", with positions where one side has near-perfect information and can run a winning sequence. — [Zhang & Sandholm, Obscuro, arXiv 2506.01242 / ICLR 2026](https://arxiv.org/pdf/2506.01242v2)
- **EPIMC on Dark Chess (4×4):** postponing the perfect-information evaluator to depth 2-3 helps a lot. It does not help in games where most observations are public (a card game, Battleship). — [Arjonilla, Saffidine, Cazenave, CoG 2024](https://arxiv.org/pdf/2408.02380)

### Inferences
- **How FoW chess scores on the Long et al. predictors:**
  - Bias is often extreme once material is won, which favors PIMC.
  - Leaf correlation near tactical flashpoints is low: one move captures the king or loses a piece. This is where Long et al. predict PIMC's worst errors, and it matches the brief's observation that blunders concentrate where the best move differs across boards.
  - Disambiguation is non-monotone (information sets re-expand), so the df model fits poorly. On the EPIMC evidence, private observations make FoW/dark chess one of the games where determinization flaws matter.
  - Overall prediction: FoW chess sits between Skat (good for PIMC) and poker (bad for PIMC). That is consistent with a 2% vs 10% blunder gap.
- **Why the brief's "strategy fusion negligible within 3 ply" result is plausible, and what it leaves out:** Long et al.'s condition (2), a move good in all worlds, is often absent in sharp tactical positions. The bigger structural error for this bot is probably non-locality / opponent omniscience: each world's opponent "sees" our pieces. That is a paranoid assumption, examined in Section 3.
- **Cheap diagnostic:** classify positions as in Cowling's Dou Di Zhu analysis, i.e. true-board engine move ≠ PIMC move (the high value-of-perfect-information positions). Then measure each candidate fix only on that subset. Cowling found the alternative algorithm better on that subset and worse elsewhere, so a gated hybrid could beat both.

### Gaps
- No published measurement of lc/b/df for full 8×8 FoW chess or Kriegspiel was found.
- I did not read the full text of Frank & Basin's AIJ 1998 critique, only the AAAI 1998 abstract with the 66% vs >95% figure.

---

## 2. Fixes to PIMC and their measured gains and costs

### Takeaway
The fixes with the largest measured gains in mature PIMC bots were better world sampling (inference), not better search. Learned inference in Skat added 4-10 TP per game over no inference, and policy-based inference added up to 5 TP per game over Kermit's. Search-side fixes (αμ, EPIMC, ISMCTS) give small to moderate gains, and they cost one to two orders of magnitude more CPU unless heavily engineered. For a chess-like game with private observations, EPIMC at depth 2-3 and Obscuro's subgame solving show large gains, but at a cost in seconds per move.

### Cited Findings

**αμ search (Cazenave & Ventos, bridge)**
- **What it changes:**
  - It searches M "Max moves" ahead over the set of worlds still possible, and forces the same Max move in all worlds that are indistinguishable at that point. This removes strategy fusion for those M levels.
  - Each node returns a Pareto front of world-outcome vectors, not a scalar.
  - It still assumes the opponents have perfect information.
  - With M = 1 it is exactly PIMC. As M approaches the full game with all worlds, it "solves the strategy fusion and the non locality problems".
  - [Cazenave & Ventos, arXiv 1911.07960](https://arxiv.org/pdf/1911.07960)
- **Measured gain:** bridge 3NT declarer play against PIMC defenders, 500 deals restricted to "undecided" deals where PIMC wins 30-70%:

  | Deck | Worlds | M = 1 (PIMC) | M = 2 | M = 3 |
  |---|---|---|---|---|
  | 52 cards | 20 | 60.2% | 63.0% | 62.0% |
  | 52 cards | 40 | 62.4% | 62.4% | 63.2% |
  | 36 cards | 20 | 46.4% | 47.8% | 48.2% |

  αμ chose a different move from PIMC only 1-3% of the time (169-388 of 13,000 decisions). Doubling the number of worlds (20 → 40) helped PIMC about as much as M = 3 did. — [Cazenave & Ventos](https://arxiv.org/pdf/1911.07960)
- **Cost:**
  - M = 1: 0.096 s per move.
  - M = 3 with no transposition table or cuts: 18.678 s per move (~195× slower).
  - M = 3 with transposition table plus early and root cuts: 1.228 s (~13× slower than PIMC). The authors call this "fifteen times faster" than the uncut M = 3 version.
  - Implementation: Pareto-front dominance, vectors over worlds, and a transposition table storing fronts. Moderate to high complexity.
  - [Cazenave & Ventos](https://arxiv.org/pdf/1911.07960)

**Extended PIMC / EPIMC: "PIMC with Postponing Reasoning" (Arjonilla, Saffidine, Cazenave, CoG 2024)**
- **What it changes:**
  - Instead of applying the perfect-information evaluator at the root's children, it builds an imperfect-information subgame of depth d over sampled worlds.
  - Leaves are scored by the perfect-information evaluator averaged over worlds.
  - The subgame is then solved respecting information sets, by Information Set Search or CFR+.
  - With d = 1 it is PIMC.
  - [arXiv 2408.02380](https://arxiv.org/pdf/2408.02380)
- **Theory:** increasing d never increases strategy fusion in the worst case, some d strictly reduces it, and for finite games some d eliminates it. — [arXiv 2408.02380](https://arxiv.org/pdf/2408.02380)
- **Measured gain:**
  - Opponent is PIMC with a fixed 1 s budget; 500 games per point.
  - Dark Chess (4×4) at a 100 s budget: 80% / 65% / 45% win rate at d = 3 / 2 / 1.
  - At 1000 s, d = 3 wins close to 100% in Dark Chess and Dark Hex.
  - No gain in games where most observations are public (Card Game, Battleship).
  - d = 3 beat IS-MCTS, OOS and recursive PIMC (IIMC) on every benchmark. d = 2 matched or beat IS-MCTS on Dark Chess and Phantom Tic-Tac-Toe.
  - The authors say "a depth of 2 is sufficient, in most cases, to beat the state-of-the-art online algorithms."
  - [arXiv 2408.02380](https://arxiv.org/pdf/2408.02380)
- **Caveats and cost:**
  - EPIMC's budget was swept (0.1-1000 s) against a fixed 1 s PIMC, so "win rate" mixes algorithm quality with the time advantage. The d = 1 vs d = 3 comparison at equal budget is the clean one.
  - The leaf evaluator was random rollout. A minimax leaf evaluator was not tested in Dark Chess because of its cost.
  - The authors recommend Information Set Search over CFR+ for the subgame solve because it is cheaper.
  - [arXiv 2408.02380](https://arxiv.org/pdf/2408.02380)

**Information Set MCTS (Cowling, Powley & Whitehouse 2012)**
- **What it changes:** builds one tree over information sets. Each iteration samples one determinization and descends only through actions legal in it. This removes strategy fusion at our own nodes and shares statistics across worlds.
  - SO-ISMCTS: single observer.
  - SO-ISMCTS + POM: adds partially observable moves.
  - MO-ISMCTS: one tree per player, for games whose moves are partially observable.
  - The paper states that SO-ISMCTS + POM "solves the strategy fusion problem" that arises when opponent moves are treated as fully observable.
  - [Cowling et al. 2012](https://eprints.whiterose.ac.uk/75048/1/CowlingPowleyWhitehouse2012.pdf)
- **Measured results:**
  - ISMCTS wins in Lord of the Rings: The Confrontation, where deep search is needed and ISMCTS uses the budget more efficiently.
  - ISMCTS wins in Phantom (4,4,4), where strategy fusion hurts.
  - Dou Di Zhu is a tie (43.6% vs 42.3%), because the information-set tree has an "orders-of-magnitude larger branching factor".
  - [Cowling et al. 2012](https://eprints.whiterose.ac.uk/75048/1/CowlingPowleyWhitehouse2012.pdf)
- **Cost:** similar per iteration to determinized UCT, but it needs an MCTS framework with rollouts or a value function. It is not a drop-in for an alpha-beta engine. — [Cowling et al. 2012](https://eprints.whiterose.ac.uk/75048/1/CowlingPowleyWhitehouse2012.pdf)

**Inference-improved PIMC in Skat (Kermit → Solinas 2019 → Rebstock 2019)**
- **Kermit (Buro et al. IJCAI 2009):** uses count-based soloist/defender inference and was "judged as comparable to expert human players". Its playing strength saturated at about 160 sampled states per move (Furtak & Buro 2013). — as reported in [Solinas, Rebstock, Buro AAAI 2019](https://arxiv.org/pdf/1903.09604)
- **Solinas et al. AAAI 2019: what changed.**
  - A deep network trained on 20 million human games predicts the location of each individual card from the bidding and cardplay history.
  - A world's probability is the product of the per-card probabilities. All consistent worlds (up to ~42 million) are scored, and PIMC samples worlds from that distribution, using one network forward pass per information set.
  - [Solinas et al. 2019](https://arxiv.org/pdf/1903.09604)
- **Solinas et al.: measured gain.** Tournament points per game (TP/G), 2,500 matches per pairing:
  - Full-history inference (BDCI) vs no inference: +7.6 to +9.4 (suit), +3.7 to +4.0 (grand), +8.9 to +10.8 (null).
  - BDCI vs Kermit's inference: +3.4 to +4.7 (suit), +0.9 to +2.1 (grand, not significant), +4.1 to +4.8 (null).
  - One standard deviation is about 1.0-1.4 TP/G.
  - Soloist win rate in suit games: 81.5% (BDCI) vs 78.0% (none).
  - [Solinas et al. 2019](https://arxiv.org/pdf/1903.09604)
- **Solinas et al.: cost.** 0.286 s vs 0.093 s per move at 320 states (3.1× slower). — [Solinas et al. 2019](https://arxiv.org/pdf/1903.09604)
- **Policy-Based Inference (Rebstock, Solinas, Buro, Sturtevant, CoG 2019): what changed.** A world's probability is the product of the opponent's and partner's learned-policy probabilities for every observed action, times the chance probabilities. It samples 20k-100k configurations. — [Rebstock et al. arXiv 1905.10911](https://ar5iv.labs.arxiv.org/html/1905.10911)
- **Policy-Based Inference: measured gain.** 5,000 matches, paired t-test at p = 0.05:
  - vs card-location inference (CLI): +2.32 (suit), +0.64 (grand, not significant), +1.57 (null).
  - vs Kermit: +5.13 (suit), +3.12 (grand), +2.37 (null).
  - Cost: about 5× slower per move than CLI.
  - No temperature or smoothing term is described.
  - [Rebstock et al.](https://ar5iv.labs.arxiv.org/html/1905.10911)

**Bridge (GIB and later)**
- **GIB (Ginsberg 2001):** the first full PIMC bridge program, claimed expert-level by 2001; "most of the strength came from PIMC search". Its lattice (set-valued) alpha-beta for declarer play added only about 0.1 IMP per deal. — [Long et al. 2010](https://cdn.aaai.org/ojs/7562/7562-13-11092-1-2-20201228.pdf)
- **Frank & Basin's payoff-reduction minimaxing:** on single-suit bridge problems it solved >95% vs 66% for Monte Carlo sampling. (abstract only) — [AAAI 1998](https://mlanthology.org/aaai/1998/frank1998aaai-finding)

**Kriegspiel**
- **Parker, Nau & Subrahmanian:** information-set search with statistical sampling of the belief state at depth 1-3, 30 s per move. The "overconfident" variant beat their earlier best Kriegspiel algorithm (HS) at every depth, though not always with statistical significance: +0.194 ± 0.038 at depth 1, +0.122 at depth 2, +0.012 at depth 3 (scores in [-1,1]). — [Parker, Nau, Subrahmanian, "Paranoia versus Overconfidence in Imperfect-Information Games"](https://www.cs.umd.edu/~nau/papers/parker2010paranoia.pdf)
- **Ciancarini & Favini (IJCAI 2009; AIJ 2010):** three MCTS variants beat the strongest known minimax-based Kriegspiel program while using less domain knowledge. (abstract only; no numbers retrieved) — [Ciancarini & Favini, AIJ 174(11) 2010](https://cris.unibo.it/handle/11585/93679); [IJCAI 2009](https://ijcai.org/proceedings/2009/86)

**FoW chess: Obscuro (Zhang & Sandholm 2025/ICLR 2026), the state of the art and not PIMC**
- **What it does:**
  - Maintains the full set P of consistent positions (usually |P| ≤ 10^6) and samples "no more than a few hundred" positions from it.
  - Builds an imperfect-information subgame over the sample using KLUSS (knowledge-limited unfrozen subgame solving) and solves it with PCFR+ / one-sided GT-CFR.
  - Uses Stockfish 14 as the leaf evaluator.
  - Plays a purified mixed strategy: only the top m ≤ 3 actions, and mixing only when the computed strategy is "safe".
  - [arXiv 2506.01242](https://arxiv.org/pdf/2506.01242v2)
- **Results:**
  - 85.1% (+834 =33 −133) against the previous FoW AI (ZS21).
  - 97% against humans rated 1450-2006.
  - 80% (+16 −4) against the top-rated human (2318).
  - [arXiv 2506.01242](https://arxiv.org/pdf/2506.01242v2)
- **Ablations (Obscuro vs the version with one feature turned off, 5 s per move):**
  - KLUSS off (other infosets' strategies frozen): Obscuro scored 58.0%.
  - Purification off: Obscuro scored 70.2%, so unrestricted mixing hurts a lot.
  - Stockfish evaluation vs a simple material-plus-visible-squares evaluation: Obscuro scored 81.9% against the simple-eval version.
  - The simple-eval version still beat ZS21 55.0%.
  - Doubling the time per move gains about 52-57%.
  - [arXiv 2506.01242](https://arxiv.org/pdf/2506.01242v2)

**Hearthstone / card games with opponent models**
- **SDMCTS (Bitan & Kraus):** determinized MCTS that samples hidden information from a learned predictor of human decisions. It reached an 88.97% win ratio against humans in the card game Cheat, and performance rose as predictor accuracy rose. (snippet only) — [arXiv 1709.09451](https://arxiv.org/pdf/1709.09451)
- **Hearthstone hand prediction:** several Hearthstone determinized-MCTS bots predict the opponent's hand or deck (bigram card co-occurrence; Dockhorn et al.). No clean isolated win-rate gain for hand prediction was retrieved. — [Świechowski et al. arXiv 1808.04794](https://arxiv.org/pdf/1808.04794)

### Inferences
- **Where the gains are:** the sampling distribution, not the search algorithm. The bot already has a calibrated belief model. The Skat evidence suggests the next gain comes from (a) conditioning that belief on the opponent's *observed actions*, i.e. policy-based likelihood, and (b) sampling more worlds. Kermit saturated at about 160 states, and Magic about 40 determinizations (Section 3). 8-32 boards is well below both.
- **Cheapest EPIMC/αμ-like fix:** a depth-2 "postponed" layer, i.e. αμ with M = 2.
  - Generate our K candidates × opponent replies on each board.
  - Score leaves with the existing engine at reduced depth.
  - Force our move to be the same across boards. Also force the opponent's reply to be the same across boards that are indistinguishable *to the opponent*; by default the opponent sees everything in that world.
  - The bridge numbers suggest only 1-3% of decisions change, so measure on the high-value-of-perfect-information subset.
- **Obscuro as the ceiling:** it shows what full subgame solving over a few hundred samples achieves. Its 58% from KLUSS alone, measured within an already strong system, suggests modeling what the *opponent* doesn't know matters a lot in FoW chess. Per-world-omniscient opponents assume the opposite.

### Gaps
- **Wbridge5, Jack, and newer bridge engines** (BEN, NukkAI): no primary quantitative sources on their search/aggregation fixes were found within budget.
- **Later αμ improvements and EPIMC follow-ups** (2025-2026): not checked.
- **Buro et al. IJCAI 2009:** the specific numbers were not read directly; Kermit facts come via Solinas 2019.
- **Hearthstone:** no isolated, quantified gain from hand-prediction-weighted determinization was found.

---

## 3. Robust aggregation across determinizations: mean vs voting vs maximin/regret, and paranoid vs overconfident opponent assumptions

### Takeaway
No primary source shows majority voting or maximin beating a likelihood-weighted mean when evaluations are on a common scale. In the RBC tournament, voting and plurality bots ranked below the expected-value bot with tuned min/max terms. In Kriegspiel, a "paranoid" (worst-history) model collapses toward random play when every information set contains some losing world. An "overconfident" model consistently beat it. Defensive weighting of low-probability threats (Fianchetto) is the most-cited useful form of risk-aversion.

### Cited Findings
- **Ensembles of UCT trees (Fern & Lewis, ICAPS 2011):**
  - A visit-weighted average of root scores ("RP rule") was the most robust combiner.
  - An unweighted average was "less robust in some domains".
  - Plurality voting, instant-runoff and Borda count "were sometimes better than this unweighted average, but never significantly outperformed the simpler RP rule and were often worse".
  - Ensembles did not improve performance per unit time on a single core.
  - [Fern & Lewis 2011](https://web.engr.oregonstate.edu/~afern/papers/icaps11_uct.pdf)
- **Magic: The Gathering ensemble determinization:** trees are combined by summing visits across determinization trees. With a fixed 10,000 simulations, the best number of determinizations was 20-100 (they chose 40 × 250). The same result was found for Dou Di Zhu. — [Cowling, Ward, Powley, Ensemble Determinization in MCTS for Magic: The Gathering](https://eprints.whiterose.ac.uk/75050/1/EnsDetMagic.pdf)
- **Parker, Nau & Subrahmanian: the two opponent models.**
  - Paranoid: the opponent always makes the worst move for us, an information-set analog of minimax.
  - Overconfident: the opponent moves at random.
  - [Parker et al.](https://www.cs.umd.edu/~nau/papers/parker2010paranoia.pdf)
- **Parker et al.: why paranoid play fails.**
  - In games "with large and diverse information sets, usually every information set will contain histories that are losses, hence paranoid play will evaluate all of the information sets as losses… paranoid play becomes equivalent to random play".
  - A paranoid player also rejects a move that wins in thousands of histories if it loses in one and an alternative never loses.
  - [Parker et al.](https://www.cs.umd.edu/~nau/papers/parker2010paranoia.pdf)
- **Parker et al.: Kriegspiel head-to-head** (500 games, 30 s per move). Overconfident play beat paranoid play in all 9 depth pairings, with mean scores from +0.084 to +0.278. Against HS:

  | Depth | Paranoid | Overconfident |
  |---|---|---|
  | 1 | −0.066 ± 0.02 | +0.194 ± 0.038 |
  | 2 | +0.032 | +0.122 |
  | 3 | +0.024 | +0.012 (inconclusive) |

  [Parker et al.](https://www.cs.umd.edu/~nau/papers/parker2010paranoia.pdf)
- **Parker et al.: sample size vs depth.** Under a fixed time budget, the samples held about 1,683 histories at depth 1, 321 at depth 2 and only 67 at depth 3. The authors suggest depth 3 "examine[s] insufficient samples to do much better than play randomly". — [Parker et al.](https://www.cs.umd.edu/~nau/papers/parker2010paranoia.pdf)
- **Parker et al.: when paranoia wins.** Only in low-hidden-information settings: imperfect-information kalah with hidden factor 0, and hidden factors 0.2-0.4 at branching factor 2. Overconfidence's advantage grows as hidden information grows. — [Parker et al.](https://www.cs.umd.edu/~nau/papers/parker2010paranoia.pdf)
- **Reconnaissance Blind Chess (closest chess-like evidence), NeurIPS 2022 standings (Elo):**
  1. StrangeFish2 (1762): tracks all boards, estimates position strength and likelihood for each, and picks moves "to maximize the expected outcome of the current turn". Gains came from better board-value heuristics on top of Stockfish and "prioritized sub-sampling of tracked positions" under time pressure.
  2. Fianchetto (1644): Lc0-based. It increases the weight on defensive sensing and moving "to detect opponent attacking moves that have been given a low probability", tuned per opponent. It also prefers closed openings "with the rationale that closed positions tend to have lower uncertainty and smaller information set sizes".
  3. Kevin (1623): neural opponent model of moves and senses; maximizes expected value over histories.
  4. Châteaux (1621).
  5. ROOKie (1551): votes among tracked boards. Each board gives equal-weight votes to up to 5 moves and votes against moves leaving the king in check. It senses to maximize vote consensus.
  6. Oracle (1465): picks the move "recommended by Stockfish most across all possible board states", i.e. plurality.
  - 8th, JKU-CODA (1283): learned likelihood weights; picks "the best combination of worst-case and weighted-average evaluation".
  - [Gardner et al., PMLR 220, NeurIPS 2022 RBC tournament](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- **StrangeFish's aggregation:** the original StrangeFish (2019 winner) and StrangeFish2 score each move on each board and combine weighted mean, min and max, with tunable weights. (secondary/README) — [StrangeFish2 project summary](https://science.ecosyste.ms/projects/22645); [Stöhr et al. 2024](https://www.scitepress.org/Papers/2024/123542/123542.pdf)
- **Exploitability cycle in RBC:** Fianchetto > Kevin > Châteaux > Fianchetto. The organizers read this as showing exploitability when strategies are not equilibrium-like. — [Gardner et al.](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- **Obscuro's move selection:** purification (sample only from the top 1-3 actions, and mix only when "safe") was worth a 70.2% head-to-head score over unrestricted mixing. Deterministic-ish selection is better than full mixing in practice, but some mixing is retained against exploitation. — [arXiv 2506.01242](https://arxiv.org/pdf/2506.01242v2)

### Inferences
- **Keep the weighted mean as the backbone.** Voting discards the size of the evaluation gaps, and no source shows it winning when scores are commensurable. The best RBC bot was expected-value-based; voting and plurality bots ranked 5th-6th.
- **Keep any worst-case term small and likelihood-thresholded.** Parker's collapse argument applies directly: with 8-32 boards, some board almost always shows a disaster for any move. A pure min degenerates toward random play and favors passive moves.
  - Better: a min over boards with likelihood ≥ τ, or a CVaR (mean of the worst α-mass) rather than a raw min.
  - This is an inference; no source compares CVaR to min directly.
- **Turn king-risk into a targeted penalty.** Rather than a general variance penalty, penalize moves that leave the king capturable on any board above a low probability floor, as ROOKie's veto and Fianchetto's low-probability-threat weighting do. The brief already has a king-risk penalty, which is consistent with this.
- **Per-world omniscient opponents are a "paranoid" assumption.** Each world's opponent finds that world's refutation, even when the real opponent cannot know which world it is in. Parker's evidence predicts this over-penalizes active moves in high-uncertainty positions.
  - Cheap test: cap opponent search depth in each world.
  - Alternative test: blend the per-world minimax value with the value under the opponent's belief-weighted reply. Pick the opponent's reply by averaging over *our* hidden-piece uncertainty from the opponent's viewpoint, i.e. a one-level "opponent also doesn't know" model.
  - Obscuro's KLUSS gain supports modeling the opponent's ignorance.

### Gaps
- No primary source found that tests minimax-regret, or an explicit mean − λ·variance rule, against the weighted mean in a PIMC game bot.
- No source tests CVaR or a thresholded min.
- The exact StrangeFish mean/min/max weights were not retrieved; they are in the GitHub repo ginoperrotta/reconchess-strangefish2.
- The Soejima, Kishimoto & Watanabe (2010) majority-voting result for Go root parallelization was seen only second-hand and is not used here.

---

## 4. Inference: weighting determinizations by opponent-action likelihood

### Takeaway
Bayesian reweighting of worlds by the likelihood of the opponent's observed actions is the best-quantified PIMC improvement:
- Skat: +4 to +10 TP/G over uniform sampling, and up to +5 TP/G over the expert-level Kermit.
- Policy nets trained on human or strong-bot games beat hand-built count heuristics.

Costs are 3-5× per move. The main pitfall, overconfidence against opponents who play off-model, is noted as future work but was not quantified.

### Cited Findings
- **PIMC with inference (Solinas Algorithm 1):** compute p(s|h) for every state in the information set, normalize, sample n states and average move values. "Even if players could evaluate all states, evaluations would still need to weighed by state likelihoods to obtain accurate move values." — [Solinas et al. 2019](https://arxiv.org/pdf/1903.09604)
- **Two approaches to modeling the opponent:**
  - Per-card location network: one forward pass per information set; a factorized approximation of p(s|h). — [Solinas 2019](https://arxiv.org/pdf/1903.09604)
  - Per-action policy networks: p(s|h) ∝ ∏ π_opp(a_t | infoset_t(s)) × chance. Each observed opponent action is scored by a policy net *as if the opponent held state s's private information*. — [Rebstock et al. 2019](https://ar5iv.labs.arxiv.org/html/1905.10911)
- **Measured inference quality (TSSR, how much likelier than uniform the true state is to be sampled):** policy inference has significantly higher TSSR than Kermit's or card-location inference in all game types and roles. — [Rebstock et al.](https://ar5iv.labs.arxiv.org/html/1905.10911)
- **Gains and their dependence on the game:** gains are largest where skill matters (suit and null games). They are small or insignificant in grand games, where the soloist wins 92% regardless. — [Solinas 2019](https://arxiv.org/pdf/1903.09604); [Rebstock 2019](https://ar5iv.labs.arxiv.org/html/1905.10911)
- **Pitfalls named by the authors:**
  - "State probability distributions could be smoothed to account for opponents who often make mistakes or play clever moves to confuse inference."
  - Policy inference fell from +2.32 to +1.24 TP/G over card-location inference in a 6-way mixed-defense test, i.e. when partners and opponents were not the modeled policy.
  - [Solinas 2019](https://arxiv.org/pdf/1903.09604); [Rebstock 2019](https://ar5iv.labs.arxiv.org/html/1905.10911)
- **Opponent models in RBC (Gardner et al.):**
  - Kevin (3rd) predicts opponent moves *and senses* with a ResNet+LSTM trained by imitation on StrangeFish2 logs, and weights histories by the predictions.
  - JKU-CODA uses a Siamese-network "contextual preference ranking" for board probabilities.
  - Fianchetto models the board distribution with Lc0 but deliberately up-weights low-probability attacking lines, a hedge against model overconfidence.
  - [Gardner et al.](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- **SDMCTS (Cheat):** performance improves with predictor accuracy. (snippet) — [arXiv 1709.09451](https://arxiv.org/pdf/1709.09451)
- **Exploitability against off-model opponents:** Parker et al. found that both the paranoid and the overconfident model's performance "depended greatly on how well the model corresponded to the opponent's behavior". — [Parker et al. 2006 abstract via search](https://www.cs.umd.edu/~nau/papers/parker2006overconfidence.pdf)

### Inferences
- **Adding opponent-move likelihood to the belief model.** If the calibrated belief model does not already condition on opponent moves, multiply each consistent board's weight by π(observed opponent move | that board, from the opponent's information set). This is the Rebstock recipe.
  - Cheap proxy: softmax over a shallow engine search's scores of the opponent's legal moves in that world, with temperature T.
  - Hedge overconfidence with a floor: mix with uniform (ε) or temper with T ≥ 1.
  - Tune ε/T by log-likelihood of the true board on held-out games, using TSSR as the metric.
- **The trap is double-counting.** If the belief model was trained on game histories that include opponent moves, policy reweighting re-applies the same evidence. Check calibration after combining.
- **Inference may matter most in the blunder-heavy positions.** When the best move differs across boards, small shifts in board weights flip the decision. In Skat, inference gains were largest where hands were contested, not foregone.

### Gaps
- No published ablation of temperature, epsilon or smoothing on likelihood-weighted PIMC was found. The overconfidence pitfall is named but not quantified in the Skat papers.
- No Kriegspiel or FoW paper isolating the gain from opponent-move likelihood weighting was found.

---

## 5. Avoiding high-uncertainty states / valuing information in PIMC-style bots

### Takeaway
In RBC, simply minimizing the number of possible boards did not predict success. The winner had among the higher board counts of the strong bots. What mattered was gathering information that changes the decision. Fianchetto steers toward closed, lower-uncertainty openings. No primary source was found that adds a value-of-information term to PIMC move selection (as opposed to sensing) in a game with no explicit sense action, like FoW chess.

### Cited Findings
- **RBC uncertainty and performance:** the median number of possible boards after sensing was 32 for StrangeFish2, the winner, ranked 10th of 15 on this metric. Top bots all stayed under about 35, but "the number-of-possible-board-states rank does not appear to be strongly correlated with tournament rank… simply minimizing uncertainty is insufficient. Accounting for the impact of exactly what one will do with an observation appears to be critical". — [Gardner et al.](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- **Decision-aware sensing:**
  - StrangeFish2 picks the sense that maximizes expected outcome averaged over possible observations and resulting move choices, i.e. value of information tied to the move decision.
  - ROOKie senses to "maximize expected consensus in votes".
  - Oracle senses to find checks, otherwise to minimize the expected number of boards (ranked 6th).
  - [Gardner et al.](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf); [StrangeFish2 summary](https://science.ecosyste.ms/projects/22645)
- **Fianchetto's uncertainty avoidance:** an opening book favoring closed positions to lower uncertainty and information-set size, and opponent-specific defensive weighting. — [Gardner et al.](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- **Engine agreement:** top RBC bots agree with Stockfish's top-3 move only about 50-74% of the time. The organizers suggest bots may gain from being more aggressive than in chess, or from "frequently protect[ing] against attacks that are not actually possible given the true board state". — [Gardner et al.](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- **Visibility in evaluation:** Obscuro's simple evaluator (material plus number of squares visible to each player) beat the previous state-of-the-art FoW AI 55.0% when paired with KLUSS search. Visibility is a meaningful evaluation feature in FoW chess. — [arXiv 2506.01242](https://arxiv.org/pdf/2506.01242v2)
- **Uncertainty and PIMC's room to improve:** in Dou Di Zhu, the deals where hidden information matters (cheating ≫ determinized) are exactly where the information-set-aware method outperformed determinization. — [Cowling et al. 2012](https://eprints.whiterose.ac.uk/75048/1/CowlingPowleyWhitehouse2012.pdf)

### Inferences
- **FoW chess has no sense action, so information comes from moves.** A cheap analog of StrangeFish2's decision-aware sensing: for each candidate move, estimate how much the post-move observation would split the current board set into groups with *different best replies*. That is a "decision-relevant disambiguation" bonus, not raw entropy reduction.
  - Implementation: reuse the per-board best-move table already computed. For each candidate move, group boards by the squares it would reveal, and count how many best-move disagreements are resolved.
  - This is an inference; no primary source tests it in FoW chess.
- **Add visibility as an evaluation feature.** A visible-square-count term (Obscuro's simple eval) and a "closed position" preference (Fianchetto) are CPU-free ways to steer away from high-uncertainty states.
- **Adapt sample size and depth to uncertainty.** Spend extra samples and depth only in positions where per-board best moves disagree (high value of perfect information). Parker's depth-vs-sample collapse and Kermit's 160-state saturation both say sample count is the binding constraint in such positions.

### Gaps
- **POMCP (Silver & Veness 2010)** and POMDP value-of-information methods were not researched within the tool budget. No primary source was found applying them to chess variants beyond Fianchetto's "POMDP" description.
- No source quantifies the gain from an explicit information-gain term in move selection (as opposed to sensing) for Kriegspiel or FoW chess.
- I did not open the original StrangeFish (2019) and Penumbra (Clark 2021, arXiv 2110.01810) papers for ablations of their sensing and aggregation choices.
