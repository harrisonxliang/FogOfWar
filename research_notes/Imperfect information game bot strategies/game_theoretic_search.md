# Game-theoretic and learning-based search for large imperfect-information games (what transfers to a CPU-only FoW-chess bot)

Scope note: primary sources were read through arXiv HTML/ar5iv where possible. The Pluribus Science paper, the Libratus Science paper, and the NeurIPS-2022 RBC tournament paper could only be fetched as compressed PDFs that would not parse. Pluribus and Libratus numbers below therefore come from CMU press releases, Sandholm's lecture slides, and the depth-limited-solving paper, and are flagged where unverified.

## Q1. Libratus and Pluribus (Brown & Sandholm): safe/nested subgame solving, depth-limited solving, action abstraction, what mattered most, compute

### Takeaway
The leap from abstraction-only poker bots came from real-time subgame solving: solving the current subgame more finely than the blueprint, while keeping it safe against an opponent who can steer play into it. Depth-limited solving made this cheap. Instead of one value per leaf, the opponent at each leaf chooses among a handful (4-10) of continuation strategies. That let a 4-core-CPU bot (Modicum) beat bots built with about 250k-2M core hours, and let Pluribus run on 28 cores.

### Cited Findings
- **Libratus (2017):** beat top pros by 147 mbb/hand, with 99.98% statistical significance. Each human lost individually. — [Sandholm lecture slides](https://www.cs.cmu.edu/~sandholm/cs15-888F26/Lecture_17_Libratus_and_subgame_solving.pdf); [CMU news](https://www.cmu.edu/news/stories/archives/2017/december/ai-inner-workings.html)
- **Libratus architecture, three modules:**
  - A blueprint from an abstraction.
  - Nested safe subgame solving, solved with CFR+. It was applied from the third betting round onward and in response to every subsequent opponent bet, including off-tree bet sizes added into the subgame.
  - A "self-improver" that watched opponents' bet sizes to find holes in the blueprint and filled them in overnight.

  — [Safe and Nested Subgame Solving (Brown & Sandholm, arXiv 1705.02955)](https://arxiv.org/pdf/1705.02955); [CMU news](https://csd.cmu.edu/news/carnegie-mellon-reveals-inner-workings-victorious-poker-ai)
- **Libratus compute:** ran on PSC's Bridges supercomputer, using 14 of 28 cores per node because that was fastest. Blueprint runs typically used 1+195 nodes for 1-8 weeks. The team used about half of Bridges during the competition. — [Sandholm lecture slides](https://www.cs.cmu.edu/~sandholm/cs15-888F26/Lecture_17_Libratus_and_subgame_solving.pdf). CMU cites about 15 million core hours for strategy development and 1,400 CPU cores in live play. — [CMU Pluribus news](https://www.cmu.edu/news/stories/archives/2019/july/cmu-facebook-ai-beats-poker-pros.html)
- **Safety concept:** naive "unsafe" subgame solving assumes the opponent reaches the subgame with blueprint probabilities, which an opponent can exploit. Safe variants (Resolve, Maxmargin, Reach-Maxmargin) add a gadget: at the subgame root, the opponent can "exit" and take its blueprint (alternate) value, so the new strategy can't be worse than the blueprint against any opponent infoset. Obscuro (Q4) reuses exactly the Resolve/Maxmargin gadgets. — [arXiv 1705.02955](https://arxiv.org/pdf/1705.02955); [Obscuro](https://arxiv.org/html/2506.01242)
- **Depth-limited solving (Modicum, NeurIPS 2018): mechanism.** At the depth limit the opponent chooses among several continuation strategies for the rest of the game, so our strategy must be robust to all of them.
  - Round 1 used **10** strategies, built "self-generatively" by repeatedly adding an approximate best response.
  - Round 2 used **4** strategies built by biasing: the blueprint, plus fold-, call-, and raise-biased versions where the biased action's probability is multiplied by 10 and the strategy renormalized.

  — [Brown, Sandholm, Amos, arXiv 1805.08195](https://ar5iv.labs.arxiv.org/html/1805.08195)
- **Why single-value leaves fail:** in Rock-Paper-Scissors+, every state has equilibrium value 0. Plugging in a single equilibrium value at the depth limit gives no information to recover the 40/40/20 equilibrium, because a single value assumes the opponent never adapts. — [arXiv 1805.08195](https://ar5iv.labs.arxiv.org/html/1805.08195)
- **Modicum compute and solver budgets:**
  - Blueprint: 700 core hours and 16 GB RAM.
  - Play: a 4-core CPU, about 20 s per hand.
  - Per-round search: 30 s of MCCFR preflop, 10-30 s on the flop, 150-1,000 CFR+ iterations on the turn, and 300-2,000 on the river.
  - Leaf values: 3 rollouts per leaf of the stored continuation strategies, or a small DNN (2x64 hidden units).
  - Comparison: Baby Tartanian8 used about 2M core hours and 18 TB RAM. Slumbot used about 250k core hours and 2 TB.

  — [arXiv 1805.08195](https://ar5iv.labs.arxiv.org/html/1805.08195)
- **Modicum ablation (mbb/game):**

  | Variant | vs Baby Tartanian8 | vs Slumbot |
  |---|---|---|
  | Blueprint only | −57±13 | −11±8 |
  | Naive depth-limited solving (single-value leaves) | −10±8 | −1±15 |
  | Full depth-limited solving | +6±5 | +11±9 |

  Real-time solving is the biggest jump, and multi-strategy leaves add more. — [arXiv 1805.08195](https://ar5iv.labs.arxiv.org/html/1805.08195)
- **Pluribus (2019):**
  - Blueprint from self-play: 8 days, 12,400 core hours.
  - Live play: 28 cores. Libratus by comparison used about 15M core hours and 1,400 live cores.
  - Search: a depth-limited imperfect-information solve of a lookahead subgame, considering continuation strategies at leaves.
  - Mixing: it "computes how it would act with every possible hand" and balances its strategy across them so it is unpredictable. A pro (Elias) said its "major strength is its ability to use mixed strategies."
  - Tested in 10,000 hands against 13 pros and 5,000-hand matches per pro (Elias, Ferguson).

  — [CMU news](https://www.cmu.edu/news/stories/archives/2019/july/cmu-facebook-ai-beats-poker-pros.html)
- **Pluribus continuation strategies:** CMU news says the algorithm "only needs to consider five continuation strategies per player at each leaf." The supplementary materials state the earlier depth-limited search had the searcher play the blueprint while the opponent chose among continuation strategies, which gave opponents more power. Pluribus changed this so both players choose. — [CMU news](https://www.cmu.edu/news/stories/archives/2019/july/cmu-facebook-ai-beats-poker-pros.html); [Pluribus supplement](https://noambrown.github.io/papers/19-Science-Superhuman_Supp.pdf). My recollection is that the Science paper text says k=4 (blueprint plus fold-, call-, and raise-biased), but I could not verify this. The count conflicts between sources.

### Inferences
- In poker, what made the biggest difference was (1) solving in real time at all, versus playing a static abstraction (about 47-68 mbb/g in Modicum's ablation), and (2) giving the opponent choice at leaves, versus fixed leaf values. Action abstraction mattered mainly as an engineering necessity, and nested solving fixed off-tree actions.
- **FoW-chess analogue of multiple continuation strategies.** Instead of one Stockfish number per leaf, evaluate a leaf under a few opponent "styles": standard eval, an eval where the opponent knows our hidden pieces (pessimistic), and an eval where they don't. Then let the opponent pick per infoset. This prevents the search from exploiting a fixed leaf value that the opponent could dodge.
- Poker's solver budgets (hundreds to about 2,000 CFR+ iterations on small subgames, seconds per decision on 4 cores) show the scale at which a CPU bot can do equilibrium search.

### Gaps
- Exact Pluribus figures I recall but could not verify from the unparsable PDF: under 512 GB RAM for the blueprint, about $144 cloud cost, 2 CPUs and under 128 GB at play time, and about 48 mbb/game vs pros. Treat as unverified.
- Exact Libratus core-hour total: the 15M figure is from CMU press, not the paper.

## Q2. ReBeL and Student of Games: public belief states, GT-CFR, sound search with learned values; results; compute; feasibility without large training

### Takeaway
ReBeL and SoG turn imperfect-information games into searchable "public belief state" (PBS) games. They run CFR in a depth-limited subgame with a learned counterfactual value network at the leaves, and are provably sound in 2p0s games. Both require massive training (90+ 8-GPU machines; thousands of TPUs) and a value network whose input scales with the number of infostates per public state. ReBeL's authors explicitly call recon-chess-like games (little common knowledge) intractable. The transferable parts without training are GT-CFR's interleaving of tree growth with CFR, and using a hand-built evaluator (Stockfish) in place of the value net, which is exactly what Obscuro does.

### Cited Findings
- **ReBeL PBS:** a "joint probability distribution over the agents' possible infostates." ReBeL builds a depth-limited subgame at each PBS, solves it with CFR-D using a value net at leaves, and samples a leaf PBS to continue self-play. It provably converges to Nash in 2p0s games. For safe test-time play it picks a random CFR iteration and assumes all players play that iteration's policy. — [ReBeL, arXiv 2007.13544](https://ar5iv.labs.arxiv.org/html/2007.13544)
- **ReBeL results (mbb/game):** +45±5 vs Slumbot, +9±4 vs BabyTartanian8, and +165±69 vs pro Dong Kim (statistically significant). — [ReBeL](https://ar5iv.labs.arxiv.org/html/2007.13544)
- **ReBeL in Liar's Dice:** 1,024 search iterations. Exploitability was 0.015-0.024 (CFR-D) vs 0.001-0.002 for full-game CFR. — [ReBeL](https://ar5iv.labs.arxiv.org/html/2007.13544)
- **ReBeL compute:** HUNL data generation on 90 DGX-1 machines (8xV100 each), or up to 128 machines in the general setup. Liar's Dice used 1 GPU for training and 60 CPU threads for data generation. — [ReBeL](https://ar5iv.labs.arxiv.org/html/2007.13544)
- **ReBeL limitation:** "the input to its value and policy functions currently grows linearly with the number of infostates in a public state." Recon Chess is named as intractable for this reason, because it has little common knowledge. — [ReBeL](https://ar5iv.labs.arxiv.org/html/2007.13544)
- **Student of Games (Science Advances 2023): GT-CFR.**
  - Starts from the current PBS and its children. Each iteration does ⌈1/c⌉ public-tree CFR updates, with leaves evaluated by a counterfactual value-and-policy network (CVPN).
  - Then an expansion phase runs simulations that add public states. Expansion action selection is a 50/50 mix of PUCT and CFR's average policy.
  - Expansion adds the top-k children by prior: k=1 in perfect-information games, k=∞ in imperfect-information games.
  - SoG(s,c) means s expansion simulations with c simulations per regret update, so GT-CFR iterations = s/⌈c⌉. For example, SoG(8000,10) = 800 iterations.

  — [SoG, arXiv 2112.03178v2](https://arxiv.org/html/2112.03178v2)
- **SoG "sound self-play":** searches during data generation use continual re-solving consistent with earlier searches. Recursive queries are added to training with probability 0.1-0.2. — [SoG](https://arxiv.org/html/2112.03178v2)
- **SoG compute:** "a similar amount of TPU resources" to AlphaZero, which used 3,500 concurrent actors on TPUv4. Training ran 3M steps in chess, 1M in Go, 1.1M in poker, and up to 17M in Scotland Yard. — [SoG](https://arxiv.org/html/2112.03178v2)
- **SoG results:**
  - Chess: SoG(60k,10) is +420 Elo on the paper's scale, vs AlphaZero +592, Stockfish (16 threads, 4 s) +530, and Stockfish (4 threads, 1 s) +382.
  - Go: SoG +1970 vs AlphaZero +3139; more than 1,100 Elo above Pachi at 100k simulations.
  - Poker: +7±3 mbb/hand vs Slumbot. LBR fails to exploit it (SoG wins 434±9 mbb/hand vs LBR).
  - Scotland Yard: about 55% vs PimBot (a determinization/MCTS bot) even with PimBot at 10M simulations. PimBot does not improve with more search at that point.

  — [SoG](https://arxiv.org/html/2112.03178v2)
- **SoG on determinization:** such methods "are not guaranteed to converge to an optimal strategy over time." — [SoG](https://arxiv.org/html/2112.03178v2)

### Inferences
- A general game-theoretic agent (SoG) beat a determinization specialist (PimBot) in a hidden-information pursuit game, but only by about 55%. The edge from soundness over determinization is real but modest in head-to-head play against a strong determinization bot.
- Full PBS/CVPN machinery is infeasible here. FoW chess has huge infostates with no compact public-range representation, and we have no TPU budget.
- What is feasible:
  - GT-CFR-style anytime loop: grow a small tree while running CFR+ on it.
  - Stockfish/alpha-beta as the leaf evaluator, in place of the CVPN.
  - Warm-starting regrets toward the evaluator's best move.
  - Obscuro (Q4) is the existence proof that this works without any learned value function.

### Gaps
- SoG exploitability numbers (Leduc, small Scotland Yard) are only in figures; not extracted.
- I found no attempt to apply ReBeL/SoG directly to FoW/dark chess.

## Q3. DeepNash (Stratego): R-NaD, no search, bluffing and information hiding, deployment-time tweaks, results

### Takeaway
DeepNash reached human-expert level in Stratego (84% vs top Gravon humans, 97-100% vs bots) with a model-free policy trained by Regularized Nash Dynamics and no search at play time. It relied heavily on deployment-time engineering:
- Thresholding low-probability actions (below 3%) and discretizing probabilities, because equilibrium policies put small mass on blunders that get exploited over long games.
- A two-step "value bounds" safety lookahead.
- Memory and anti-repetition heuristics.

Its play showed emergent bluffing and identity-hiding.

### Cited Findings
- **R-NaD algorithm, iterated three steps:**
  1. Reward transformation relative to a regularization policy (η = 0.2).
  2. Replicator-style dynamics (implemented with V-trace and NeuRD updates) run to a fixed point.
  3. The fixed point becomes the new regularization policy.

  The paper claims this converges to an approximate Nash equilibrium rather than cycling. — [DeepNash, arXiv 2206.15378](https://ar5iv.labs.arxiv.org/html/2206.15378)
- **DeepNash compute:**
  - 768 TPU nodes for learners and 256 for actors.
  - Batch of 768 trajectories, up to 7.21M learner steps, learning rate 5e-5.
  - Trajectories capped at 3,600 steps.

  — [DeepNash](https://ar5iv.labs.arxiv.org/html/2206.15378)
- **Gravon results:** 42/50 wins (84%) over two weeks in April 2022. 2022 rating 1799 (3rd). All-time rating 1778 (3rd). — [DeepNash](https://ar5iv.labs.arxiv.org/html/2206.15378); [DeepMind blog](https://deepmind.google/discover/blog/mastering-stratego-the-classic-game-of-imperfect-information/)
- **Results vs bots:**

  | Bot | Games | DeepNash win rate |
  |---|---|---|
  | Probe | 30 | 100% |
  | Master of the Flag | 30 | 100% |
  | Demon of Ignorance | 800 | 97.1% |
  | Asmodeus | 800 | 99.7% |
  | Celsius | 800 | 98.2% |
  | Celsius1.1 | 800 | 97.9% |
  | PeternLewis | 800 | 99.9% |
  | Vixen | 800 | 100% |

  — [DeepNash](https://ar5iv.labs.arxiv.org/html/2206.15378)
- **Deployment-time tweak, thresholding and discretization:**
  - Actions with probability below ε = 0.03 are dropped and the policy renormalized (left unchanged if nothing would remain).
  - Probabilities are rounded to multiples of 1/n: n = 32 for piece setup, 16 for play.
  - Rationale: the Nash policy "often gives a small but non-zero probability to moves which are clear blunders," and in games up to about 2,000 moves an opponent who prolongs play can exploit them.
  - The same projection is applied during a fine-tuning phase of training.

  — [DeepNash](https://ar5iv.labs.arxiv.org/html/2206.15378)
- **Other test-time heuristics:**
  - Anti-repetition limits on back-and-forth threats.
  - An "eagerness" transform of the no-attack ratio, r′ = 1−(1−r)^2.
  - A memory heuristic, e.g., assuming a Spy would attack a known Marshal.
  - A **value-bounds heuristic**: a two-step lookahead with "safe" actions and margin 0.05. It removes actions whose upper-bound value falls below the current state value, assuming the best case for its own attacks and the worst-case response. It intervened on under 1.5% of turns.

  The authors state the memory and value-bounds heuristics "do not significantly improve the winrate" against DeepNash without them, but avoid mistakes seen against humans. No ablation is given for thresholding. — [DeepNash](https://ar5iv.labs.arxiv.org/html/2206.15378)
- **Information behavior:**
  - Value of information: down a 7 and an 8 in material but ahead in information, value estimate 0.403 (about 70% win), and it won.
  - Identity hiding: it declined to capture a 6 with its 9 to keep the 9's identity hidden.
  - Bluffing: a Scout bluffing as a 10 won a Spy. A "negative bluff" (an unknown 10 mistaken for a weaker piece) won an 8.

  — [DeepNash](https://ar5iv.labs.arxiv.org/html/2206.15378)

### Inferences
- Even an equilibrium learner needed "purification-lite" at deployment. Both DeepNash (cut actions below 3%) and Obscuro (play only top 1-3 stable actions) found that raw equilibrium mixing includes low-probability bad moves that cost more than the unpredictability gains. For a bot whose evaluator is noisy, mixing should be restricted to near-equal-value top moves.
- DeepNash's value-bounds rule (cut moves whose best case is worse than the current value, assuming worst-case replies) is a cheap safety filter directly applicable to a PIMC bot.
- Information hiding as a valued resource (declining captures that reveal piece identity) requires an evaluator or search that models what the opponent knows. Plain per-board evaluation can't see it. This is relevant for FoW, where moves reveal squares.

### Gaps
- No ablation of thresholding/discretization; R-NaD needs huge compute, so it is not applicable on CPU.

## Q4. Obscuro (Zhang & Sandholm 2025, FoW chess): KLUSS, one-sided GT-CFR, mixing and purification, opponent-knowledge depth, ablations

### Takeaway
Obscuro is the strongest FoW-chess AI: 85.1% vs the prior SOTA (ZS21), 97% vs humans rated 1450-2006, and 80% (16-4) vs the #1-rated human. It uses no learning: subgame solving plus PCFR+ on a tree grown by one-sided GT-CFR, with Stockfish 14 (depth 11, MultiPV) at leaves, on a 6-core desktop CPU.

The most important ablations:
- Purification (play only 1-3 stable top actions) vs mixing among all stable actions: 70.2% for purification.
- 2-KLUSS (re-optimizing order-2 nodes the opponent thinks possible) vs freezing them (KLSS): 58.0%.
- Smaller gains from one-sided expansion and the weighted root: 53.3% each.
- Even a simple material + visible-squares eval with the new search beats ZS21 at 55%.

### Cited Findings
- **Possible-position tracking and sampling.**
  - The possible-position set P is enumerated exactly each move. Usually |P| ≤ 10^6; in human games it averaged 17,264 positions.
  - Obscuro samples a subset I of "no more than a few hundred". Pseudocode: `MinInfosetSize` = 256, sampled until |I| = min{|P|, 256}.

  — [Obscuro, arXiv 2506.01242](https://arxiv.org/html/2506.01242)
- **KLUSS subgame construction.**
  - Starts from I (our infoset sample) and takes I² (nodes the opponent considers possible given those) and I³. Nodes outside the downward closure of I³ are pruned.
  - Uses order k = 2. Nodes in I² \ I¹ are **unfrozen** (re-optimized), whereas ZS21's KLSS froze them to the blueprint.
  - Newly added nodes assume the opponent has perfect information, with alternate value min{ṽ(h), v*}: ṽ is Stockfish's eval and v* is Obscuro's expected value from the previous search.
  - Uses gift estimates from counterfactual values. Common-knowledge closures can reach about 10^18 states, too large to enumerate, which is why low-order knowledge is used.

  — [Obscuro](https://arxiv.org/html/2506.01242)
- **Resolve vs Maxmargin and the root prior.**
  - Maxmargin is used if the opponent always exits the Resolve gadget (the current strategy is safe), otherwise Resolve. It can switch several times within one move.
  - Resolve's root distribution is α(J) = ½·(y(J)/Σy + 1/m): half the previous iteration's opponent reach probabilities, half uniform over the m opponent infosets.

  — [Obscuro](https://arxiv.org/html/2506.01242)
- **One-sided GT-CFR.**
  - Equilibrium solver: PCFR+, using the last iterate rather than the average (timing randomness provides mixing). Typical Nash gap is about half a pawn.
  - Only the expanding player explores, using ½ (uniform over the current CFR support) + ½ PUCT point mass (C = 1). The other player follows its current CFR strategy. The expanding player alternates.
  - Theorem 1: it still converges to ε-Nash.
  - New infosets initialize regret to put all weight on Stockfish's best child.
  - Threading: 1 CFR thread and 2 expansion threads share the tree; CFR runs lock-free.

  — [Obscuro](https://arxiv.org/html/2506.01242)
- **Search statistics (human games, 3+2 blitz):**
  - Average depth 10.7 plies.
  - About 1.07M nodes and 14,404 infosets per search; about 181k nodes and 3,162 infosets carried over from the previous search.
  - Hardware: a 6-core Intel i5 desktop. Ablations used 5 s/move with 5 cores per side.
  - CFR iteration counts are not reported.

  — [Obscuro](https://arxiv.org/html/2506.01242)
- **Move selection and purification.**
  - Plays only from the top m actions (1 ≤ m ≤ 3, `MaxSupport` = 3).
  - Mixing is allowed only when the strategy is "safe" (guarantees at least the pre-turn value) and when using Maxmargin. Under Resolve, it plays the top action deterministically.
  - Only "stable" actions are eligible: actions in the support at every iteration after half the time budget. Excluded mass goes to the top action.

  — [Obscuro](https://arxiv.org/html/2506.01242)
- **Headline results:**

  | Opponent | Games | Score |
  |---|---|---|
  | ZS21 (prior SOTA) | 1,000 | 85.1% (+834 =33 −133) |
  | Humans rated 1450-2006 | 100 counted | 97% (+97 −3) |
  | #1 chess.com FoW blitz player (2318) | 20 | 80% (16-4), about +241 Elo, p = 0.0118 |
  | Random opponent | 1,000 | 1,000 wins |

  — [Obscuro](https://arxiv.org/html/2506.01242)
- **Ablations (5 s/move; score of the full system vs the ablated one):**

  | Ablation | Games | Full system's score |
  |---|---|---|
  | Purification off (mix all stable actions) | 1,000 | 70.2% |
  | KLUSS off (freeze I² \ I¹, as in KLSS) | 1,000 | 58.0% |
  | Two-sided instead of one-sided GT-CFR | 10,000 | 53.3% |
  | Uniform instead of weighted Resolve root | 10,000 | 53.3% |
  | Simple eval (material + visible squares) | 1,000 | 81.9% |

  - Two-sided GT-CFR alone with all other improvements off still beats ZS21 72.6%.
  - Simple-eval Obscuro beats ZS21 55.0% (10,000 games).

  — [Obscuro](https://arxiv.org/html/2506.01242)
- **Time scaling, each doubling vs the previous (10k games each):** 56.4% (1/8 s vs 1/16 s), 56.5%, 56.7%, 54.0%, 53.7%, 52.3%, 52.4%, 52.3% (16 s vs 8 s). Diminishing but persistent gains. — [Obscuro](https://arxiv.org/html/2506.01242)
- **Why mixing matters in FoW chess:**
  - A pure strategy known to the opponent reduces the game to regular chess, which "will result in a rapid loss against any competent opponent."
  - Example: after 1.c4 d5, mixing 2.Qa4 and 2.Nc3 wins about a pawn in expectation.
  - Endgame example: mixing 2.Bc4+ and 2.Bh3+ wins on the spot with 50% probability.
  - Bluffs observed, e.g., Bxd6 when Black can't tell whether the queen defends d6.

  — [Obscuro](https://arxiv.org/html/2506.01242)
- **Equilibrium, not exploitative:** "Obscuro does not know or attempt to model the opponent." It may underperform an exploiter against weak players and can lose in 2 moves (1.c4 d5 2.Qa4+ d4). — [Obscuro](https://arxiv.org/html/2506.01242)
- **Volatility and self-play stats:**
  - Most games vs the world #1 were decided by a side "blundering material" from lack of information.
  - Self-play: White scored 57.5% over 10k games.
  - First-move mix for White: d4 66.4%, c4 29.6%, e4 1.9%. Black: Nc6 32.5%, c6 25.1%, e6 20.7%, Nf6 15.9%.

  — [Obscuro](https://arxiv.org/html/2506.01242)
- **Prior SOTA, ZS21:** "Subgame solving without common knowledge" works with low-order knowledge and prunes unreachable nodes. The authors prove it can increase exploitability "as is" and give three ways to restore safety. A depth-limited version gave "the first strong AI for ... dark chess." — [Zhang & Sandholm 2021, arXiv 2106.06068](https://arxiv.org/abs/2106.06068)

### Inferences
- **Where the game-theoretic value comes from.** Our sampled boards differ only in the opponent's pieces, and the opponent knows its own pieces exactly. So in a subgame built only from our infoset (I¹), every opponent node is a separate opponent infoset: the opponent is effectively perfect-information, and the solve degenerates to per-board minimax, roughly PIMC.
  - This plausibly explains our finding that strategy fusion within 3 ply is negligible.
  - The gain appears only when the subgame includes **I²**: alternative versions of *our* position that the opponent can't tell apart from the true one. The opponent's reply must then be identical across them, which creates bluffs and "they can't see this coming" moves.
  - KLUSS-off costing 58% is the direct evidence that this order-2 layer matters.
- **Cheap CPU recipe implied by Obscuro:**
  1. Sample about 256 boards from P (we can weight by our calibrated belief model; Obscuro's half-prior, half-uniform root mixing beat uniform 53.3%).
  2. For each, generate a few alternative positions of our pieces consistent with the opponent's observation history (I²).
  3. Build a 2-4 ply tree with opponent infosets keyed by the opponent's observation.
  4. Evaluate leaves with our alpha-beta/Stockfish.
  5. Run CFR+/PCFR+ for the time budget, warm-started at the evaluator's best move.
  6. Play the top action, or mix among at most 2-3 near-equal stable actions only when safe.
- **Purification is the single biggest ablation.** Over-mixing is worse than near-deterministic play with occasional limited mixing, which supports keeping our deterministic PIMC baseline and adding only limited randomization.
- The simple-eval result (55% vs ZS21) suggests search structure matters about as much as eval quality. Our existing evaluator plus belief model is likely sufficient input.

### Gaps
- Per-move CFR iteration counts and exact I² sizes are not reported in the text I read.
- No ablation of Obscuro against a PIMC/determinization baseline. Its baseline was ZS21, itself a subgame solver.
- No direct comparison vs RBC-style bots (e.g., Fianchetto/StrangeFish derivatives).

## Q5. Why mixed/unpredictable strategies matter vs deterministic play; evidence that deterministic PIMC bots get exploited; does randomization help vs non-adaptive bots?

### Takeaway
Theory and the systems above agree that equilibrium play in hidden-information games is mixed, and that deterministic play is exploitable by an adaptive opponent who learns it. Obscuro's FoW-specific example shows a known pure strategy collapses FoW chess into regular chess. But the empirical evidence that *deterministic PIMC bots get exploited by other bots* is thin:
- PIMC/Stockfish-based bots (StrangeFish) won RBC competitions.
- SoG beat a determinization bot only about 55%.
- Obscuro itself found heavy mixing harmful (70.2% for purification).

Against a fixed, non-adaptive opponent, a best response is pure. Randomization's value there comes only from (a) the opponent's policy being information-limited in ways a PIMC model misses (bluffs), and (b) hedging against model error. It does not come from unpredictability itself.

### Cited Findings
- **PIMC's two known flaws:**
  - Strategy fusion: per-world solutions make different decisions in the same information state.
  - Non-locality: PIMC ignores the opponent's knowledge.

  Proposed fixes include ISMCTS (Whitehouse's thesis says it outperforms PIMC), αμ for Bridge, and Extended PIMC, which postpones the perfect-information resolution. For finite games there is a depth that eliminates strategy fusion entirely. — [Arjonilla & Saffidine 2024, arXiv 2408.02380](https://ar5iv.labs.arxiv.org/html/2408.02380); [Whitehouse thesis](https://etheses.whiterose.ac.uk/id/eprint/8117/1/Feb%2016%20-%20FINAL.pdf); [αμ, arXiv 1911.07960](https://arxiv.org/pdf/1911.07960)
- **SoG on determinization:** determinization "is not guaranteed to converge to an optimal strategy over time." SoG beat PimBot about 55% in Scotland Yard. — [SoG](https://arxiv.org/html/2112.03178v2)
- **RBC competition winners:**
  - 2019 NeurIPS winner StrangeFish tracked many sampled boards and scored moves with a weighted mix of best-case, worst-case, and average Stockfish scores plus RBC heuristics.
  - The 2019 runner-up kept per-piece square distributions plus a chess engine.

  — [2024 SciTePress paper](https://www.scitepress.org/Papers/2024/123542/123542.pdf)
- **2020 RBC winner Penumbra (DSMCP):** won against 33 programs by reducing uncertainty, e.g., identifying the opponent, rather than by game-theoretic mixing. — [Clark, arXiv 2110.01810](https://www.arxiv.org/pdf/2110.01810)
- **Pluribus:** pros cited its consistent use of mixed strategies as its "major strength." — [CMU news](https://www.cmu.edu/news/stories/archives/2019/july/cmu-facebook-ai-beats-poker-pros.html)
- **DeepNash:** equilibrium policies put mass on blunders, so it thresholds below 3%. — [DeepNash](https://ar5iv.labs.arxiv.org/html/2206.15378)
- **Obscuro:** purified play beat full mixing 70.2%. It mixes only among at most 3 stable actions and only when safe. It is deterministic under Resolve. — [Obscuro](https://arxiv.org/html/2506.01242)
- **Obscuro on pure strategies:** a pure strategy known to the opponent reduces FoW to chess. Mixing 2.Qa4/2.Nc3 after 1.c4 d5 gains about a pawn. — [Obscuro](https://arxiv.org/html/2506.01242)

### Inferences
- **Against non-adaptive bot opponents:** a fixed opponent policy induces a single-agent decision problem, where some pure action is optimal. Randomizing can't beat the best response to the true opponent model. The practical gain from equilibrium-style search against bots comes from modeling the opponent as information-limited, which yields better pure choices (attacks they can't see, threats they can't parry because they don't know the threat exists). It does not come from randomness.
- A PIMC bot with per-board minimax implicitly assumes the opponent sees everything (strongly pessimistic), similar to Obscuro's assumption at new nodes. That suppresses bluff-type moves. This is a non-locality cost, distinct from strategy fusion.
- Our negative result with a ghost-board opponent model is consistent with these risks. Modeling the opponent with a single wrong belief is worse than either pessimistic or equilibrium modeling. Equilibrium-style I² modeling uses a distribution over the opponent's beliefs and lets the solver choose robustly. Robust optimization against an opponent choosing among a few models (Q1's depth-limited idea) is a safer middle ground.
- Cheap unpredictability can still be worthwhile against adaptive humans or learning bots. For example, mix among moves within a small eval margin (DeepNash-style threshold) at a near-zero cost in expected value.

### Gaps
- I found no controlled study showing a deterministic PIMC chess-variant bot being exploited by another bot purely through its determinism.
- I could not read the NeurIPS-2022 RBC tournament results (PDF unparsable), e.g., whether Fianchetto (StrangeFish-based) won. A search snippet says Fianchetto builds on StrangeFish's code with faster batched evaluation, but the source was not verified.

## Q6. CPU-cheap approximations: small matrix/subgame solving with regret matching/CFR+, iteration and board counts in practice, evidence small subgame solving beats PIMC averaging

### Takeaway
Successful systems use subgames of a few hundred root states and hundreds to a few thousand CFR+ iterations:
- Obscuro: 256 sampled positions, about 14k infosets, about 1M nodes in seconds on 6 cores.
- Modicum: 150-2,000 CFR+ iterations per turn/river decision on 4 cores.
- ReBeL: about 1,024 iterations.
- SoG: about 800 GT-CFR iterations.

The cleanest evidence that a small solved subgame beats simpler approaches is Modicum's ablation (blueprint −57 → depth-limited +6 mbb/g vs BT8) and Obscuro's dominance at very short time controls (1/16-1/8 s per move still scales). There is no direct "small subgame vs PIMC" FoW-chess experiment. In FoW the gain depends on including the opponent's uncertainty about us (I²), not just our uncertainty about them.

### Cited Findings
- **Budgets in practice:**

  | System | Root states / tree size | Iterations | Hardware |
  |---|---|---|---|
  | Obscuro | ≤256 sampled positions; about 14k infosets, 1.07M nodes, depth 10.7 | not reported | 6-core i5 desktop |
  | Modicum | — | 150-1,000 (turn), 300-2,000 (river) CFR+ | 4-core CPU |
  | ReBeL (Liar's Dice) | — | 1,024 | — |
  | SoG | SoG(8000,10) | 800 GT-CFR | — |

  Sources: [Obscuro](https://arxiv.org/html/2506.01242); [arXiv 1805.08195](https://ar5iv.labs.arxiv.org/html/1805.08195); [ReBeL](https://ar5iv.labs.arxiv.org/html/2007.13544); [SoG](https://arxiv.org/html/2112.03178v2)
- **Obscuro implementation choices:** PCFR+ last iterate, typical Nash gap about half a pawn even so, regret warm-start on Stockfish's best child. — [Obscuro](https://arxiv.org/html/2506.01242)
- **Obscuro at tiny time budgets:** each doubling from 1/16 s up adds about 56% score, so the method is effective even at sub-second budgets. — [Obscuro](https://arxiv.org/html/2506.01242)
- **Modicum ablation:** real-time depth-limited solving beats both blueprint-only and naive single-value leaf solving (−57 / −10 / +6 mbb/g vs BT8). — [arXiv 1805.08195](https://ar5iv.labs.arxiv.org/html/1805.08195)
- **Obscuro ablation:** the subgame variant that re-optimizes the opponent's-uncertainty layer (KLUSS) beats a frozen one at 58%. — [Obscuro](https://arxiv.org/html/2506.01242)

### Inferences
- **The naive root matrix game is not a game.** A matrix of "our move × sampled board" with the opponent choosing the board would be a minimax-over-boards worst-case model, not an equilibrium. With a belief over boards it reduces to expected-value PIMC. Boards are chance, not opponent choices. The game structure needs opponent *actions* constrained by opponent *information*. Minimal correct cheap version:
  - **Root:** our infoset (sampled boards b ~ belief, about 64-256).
  - **I²:** for each b, a few (e.g., 4-16) alternative placements of our pieces consistent with what the opponent has observed, weighted uniformly or by a crude prior of what the opponent believes.
  - **Ply 1:** our move a, the same for all true b (one infoset).
  - **Ply 2:** the opponent's reply r, chosen per opponent infoset. The key is (their board, their observation after a), shared across our real and alternative positions.
  - **Leaves:** alpha-beta value at modest depth. Optionally ply 3 for our follow-up, where the king-capture tactics live.
  - Solve with CFR+ or PCFR+ for about 200-2,000 iterations. Each iteration is a cheap pass over cached leaf values; leaf evals dominate cost, about |boards|×|I²|×|moves|×|replies|. Prune moves to the top-k from the PIMC pass (e.g., 8-12) and replies to the top-k per board (e.g., 6-10).
- **Cost estimate (my estimate, not sourced):** 128 boards × 4 alt positions × 10 our moves × 8 replies ≈ 41k leaf evals. That is feasible in seconds if each alpha-beta leaf takes about 50-100 µs at shallow depth. CFR on a cached matrix of this size runs 1,000 iterations in milliseconds.
- **What to expect:** with no I² layer, the solve equals PIMC with a perfect-information opponent. That matches our observation that strategy fusion within 3 ply is negligible. Any gain must come from I² (opponent uncertainty) and from depth 2-4 interactions. Obscuro's numbers suggest the I² layer is worth roughly a 58:42 score edge over a frozen version, though not necessarily over PIMC.
- **Lower-cost alternatives if full CFR is too much:**
  1. Depth-limited robustness: the opponent picks the worst of a few leaf-eval models (Modicum-style).
  2. A DeepNash-style value-bounds safety filter.
  3. Limited mixing among stable near-equal top moves (Obscuro-style purification; mixing among 2-3 moves only when safe).
  4. A half-belief, half-uniform root weighting when the opponent's reach probabilities are uncertain (Obscuro root ablation, 53.3%).
- **MCCFR on the tiny subgame is unnecessary.** At these sizes full-width CFR+/PCFR+ over cached leaves is faster and lower-variance. MCCFR was used in poker only for large preflop/flop subgames (Modicum: 30 s MCCFR preflop).

### Gaps
- I found no published experiment directly comparing a small root CFR subgame against PIMC averaging in FoW or dark chess. Obscuro's baselines were ZS21 and its own ablations.
- Obscuro's per-move CFR iteration counts and I² sizes are not reported, so I can't calibrate "how many alt positions are enough".
- I found no CPU-only learned-value approach (ReBeL-lite) for chess variants.
