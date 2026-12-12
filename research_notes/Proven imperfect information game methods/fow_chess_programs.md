# Published Fog-of-War chess programs: Obscuro (Zhang & Sandholm 2025/ICLR 2026) and ZS21 (Zhang & Sandholm, NeurIPS 2021)

Source notes. Primary sources were read in full:
- Obscuro: arXiv 2506.01242, v2 of 28 Feb 2026 (HTML), including all appendices and the pseudocode (Figs. 8-12). The ICLR 2026 version is listed at [ICLR poster page](https://iclr.cc/virtual/2026/poster/10008679).
- ZS21: arXiv 2106.06068, v2 of 3 Dec 2021 (the NeurIPS 2021 camera-ready), including Appendix D (the dark chess agent) and Algorithm 15.

Section numbers below follow v2 of the Obscuro paper. In v1 (2 Jun 2025) the appendix was numbered B.3.1-B.3.7 rather than C.2-C.8. I checked every headline number used here (85.1, 70.2, 58.0, 53.3, 72.6, 81.9, 55.0, 10.7 plies, 1,070,552 nodes, 17,264 positions, MinInfosetSize, 6-core, k=3, C=1): each is the same in v1 and v2.

URLs used:
- O = https://arxiv.org/html/2506.01242v2
- Z = https://arxiv.org/html/2106.06068
- F = https://arxiv.org/abs/2611.35759 (Fan & Farina, Nov 2026, independent C++ reimplementation of Obscuro's search)

---

## Q1. How exactly does Obscuro grow its tree (one-sided GT-CFR)?

### Takeaway
Each expansion step walks down from the subgame root. At nodes of the non-exploring player it samples that player's current PCFR+ strategy. At nodes of the exploring player it samples ½·(uniform over the current support) + ½·(a one-hot PUCT argmax that uses a variance term). It expands one history (a game-tree node, not an infoset) by adding all of its children at once, each valued by Stockfish. The exploring player alternates after every expansion step. Unexpanded histories in an infoset that is already expanded keep their heuristic value as leaves: in effect they "inherit" nothing from the infoset's strategy until they are expanded themselves.

### Cited Findings
- **Overall loop.** Construct the KLUSS subgame from the saved tree plus newly sampled positions, compute an approximate equilibrium, use it to expand the tree, repeat until the time budget runs out, then select a move. The method is "inspired by" GT-CFR (Schmid et al. 2023, Student of Games): the tree is solved by an iterative equilibrium finder and expanded by an expansion policy at the same time. — [O §3, §3.2](https://arxiv.org/html/2506.01242v2)
- **Exploring player.** One player is the "exploring player", and the role alternates: P1 on odd iterations, P2 on even ones. The non-exploring player plays its current PCFR+ strategy y^t. The exploring player plays a perturbed strategy x̃^t. A leaf is then selected by sampling a path under (x̃^t, y^t). — [O §3.3](https://arxiv.org/html/2506.01242v2)
- **Difference from GT-CFR.** In original (two-sided) GT-CFR both players use the exploring strategy. Obscuro gives it to only one player, which keeps the expansion more focused. This is called "one-sided GT-CFR". — [O §3.3, §C.4](https://arxiv.org/html/2506.01242v2)
- **Exploration formula.**
  - x̃_sample(a|I) = ½ x̃_Max(a|I) + ½ x̃_PUCT(a|I).
  - x̃_Max is uniform over the support of the current CFR strategy: ∝ 1{x^t(a|I) > 0}.
  - x̃_PUCT(a|I) = 1{a = argmax_a' Q̄(I,a')}.
  - Q̄(I,a) = u(x^t,y^t | I,a) + C·σ^t(I,a)·√N^t(I) / (1 + N^t(I,a)), with C = 1.
  - σ^t(I,a) is the empirical variance of u(x^t,y^t | I,a) over previous expansion visits to I. Two prior samples, −1 and +1, are included so σ is never zero.
  - N^t(I) counts expansion visits to infoset I; N^t(I,a) counts how often action a was selected there.
  — [O §C.4](https://arxiv.org/html/2506.01242v2)
- **Statistics are kept per infoset.** Both the visit counts and the variance statistics are per infoset (I, a), not per history. The PUCT value uses the conditional value u(x^t,y^t | I,a) under the current profile. — [O §C.4](https://arxiv.org/html/2506.01242v2)
- **Game tree, not public tree.** One-sided GT-CFR runs on the game tree itself, not on the public tree as in the original GT-CFR, because "the amount of common knowledge is very low". — [O §C.4](https://arxiv.org/html/2506.01242v2)
- **Pseudocode, DoExpansionStep (Fig. 12).**
  1. Start at the subgame root.
  2. While the current node h is Expanded:
     - If h is terminal or "New" (CFR has not yet iterated on it), return without expanding.
     - Otherwise build π̃(a|h): use the exploration strategy if h belongs to the exploring player, else the opponent's current strategy π_{−i}(a|h).
     - Sample a ∝ π̃ and move to h ← ha.
  3. Expand h: add all of its children to Γ, and put h into the infoset it belongs to.
  4. If that infoset does not exist yet, create it and initialize its current strategy as a pure strategy on a* = argmax_a ṽ_j(ha), i.e. the child Stockfish rates best.
  5. Mark h Expanded.

  The expander thread alternates DoExpansionStep(▲) and DoExpansionStep(▼). — [O Fig. 12](https://arxiv.org/html/2506.01242v2)
- **Root of a Resolve gadget.** At the root, when ▼ is using Resolve, π̃(·|h) "may not be a distribution", and sampling is ∝ π̃. — [O Fig. 12](https://arxiv.org/html/2506.01242v2)
- **How unexpanded histories are valued (Fig. 11).** In the CFR traversal MakeUtilities, a node that is not Expanded, or is terminal, contributes π_{−i}(h)·ṽ_i(h) to the counterfactual value of its parent sequence (I,a). ṽ is "the Stockfish evaluation or terminal node value". So an unexpanded history is a leaf carrying its static heuristic value, even when other histories in the same infoset have been expanded. — [O Fig. 11](https://arxiv.org/html/2506.01242v2)
- **Pruning during traversal.** The traversal recurses into child ha only if player i acts at h or π_{−i}(ha) > 0. ("No need to explore nodes to which the opponent does not play.") — [O Fig. 11](https://arxiv.org/html/2506.01242v2)
- **Initialization of a new infoset's strategy.** Without it there is an instability. A node's Stockfish value is roughly the max over its children, but a uniform initial strategy would value it at the average of its children. So the first strategy is set as all weight on the best Stockfish child. — [O §C.5](https://arxiv.org/html/2506.01242v2)
- **Convergence (Theorem 1).** One-sided GT-CFR can leave nodes unexpanded: a node reached by neither player is never expanded (Fig. 4 example). Even so, the average strategy converges to an ε-Nash equilibrium of any finite two-player zero-sum game. — [O §C.4, Theorem 1](https://arxiv.org/html/2506.01242v2)
- **Depth reached.** Average search depth was 10.7 plies, with 1,070,552 nodes and 14,404 infosets per search, at 5 s/move on 5 cores per side. — [O App. D](https://arxiv.org/html/2506.01242v2)

### Inferences
- The sampling walk runs over histories, but every decision in it uses infoset-level strategies and statistics. In C++ the natural layout is one node record per history, with a pointer to a shared infoset record that holds the regrets, current strategy, N, N(a), and a running mean/variance of Q per action.
- Taking ½ uniform-over-support plus ½ PUCT-argmax means that roughly half of the exploring player's samples go to moves already in the equilibrium support. Unsupported moves are reached only through the PUCT argmax, which is driven by variance and visit counts.
- The "New" check stops an expansion from descending into children that CFR has not yet traversed. The expander therefore cannot run more than one CFR iteration ahead of the solver.

### Gaps
- The paper does not say how infoset keys are computed in practice (hashing of observation sequences) or how a newly expanded history is matched to an existing infoset.
- It is not stated whether the PUCT term uses the variance or the standard deviation: the paper says "empirical variance".
- The ratio of expansions to CFR iterations is not reported. It is set implicitly by running 2 expander threads against 1 solver thread.
- I did not pull the exact original two-sided GT-CFR parameters from Schmid et al. 2023. The Obscuro paper describes them only as "both players use the exploring strategy".

---

## Q2. How does Obscuro value leaves, and how many evaluations does it make?

### Takeaway
On expansion of node z, Obscuro calls Stockfish 14 once, in MultiPV mode at depth 1. That single call scores all of z's children, and the result is clamped to [−1, +1] "in the same manner as ZS21": tanh(cp / 6 pawns). The paper reports no leaf-evaluation rate. My inference from the tree size is roughly 30k Stockfish calls per 5-second move.

### Cited Findings
- **Stockfish call.** Expanding a non-terminal leaf z adds all of its children. To value them, Obscuro runs "Stockfish 14, in MultiPV mode, at depth 1 on node z, which gives evaluations for all children of z in a single call", and clamps the result to [−1, +1] as ZS21 did. Doing one call per expanded node instead of one per child (a) picks up Stockfish's low-depth extensions and (b) cuts the call overhead. — [O §C.5, fn. 17](https://arxiv.org/html/2506.01242v2)
- **The evaluation is a perfect-information value.** The node heuristic is "an estimate of the perfect-information value of z". — [O §3.3](https://arxiv.org/html/2506.01242v2)
- **ZS21's clamp.** ZS21 ran Stockfish 13 at depth 1 and clamped the reward to [−τ, τ] via x ↦ tanh(x/τ) with τ = 6 pawns. — [Z App. D.1](https://arxiv.org/html/2106.06068)
- **Draws in ZS21.** Draw rules are ignored when detecting transpositions. If a node could be drawn (an observation repeated three times, or 50 moves without an observed pawn move or capture), the value of that node and of all its descendants is capped at 0, so the agent avoids possible draws only when it is winning. — [Z App. B.1](https://arxiv.org/html/2106.06068)
- **Weak evaluator.** A hand-crafted evaluation using only material difference and the number of squares visible to each player gave "SE Obscuro". Obscuro beat SE Obscuro 81.9% (+787 =63 −150, 1,000 games). SE Obscuro still beat ZS21 55.0% (+5258 =486 −4256, 10,000 games). — [O §4.1 item 6](https://arxiv.org/html/2506.01242v2)
- **Throughput figures in the paper.** The only throughput-related numbers are the tree statistics: 1,070,552 nodes and 14,404 infosets on average per 5-second search, and 181,421 nodes and 3,162 infosets carried over from the previous search. — [O App. D](https://arxiv.org/html/2506.01242v2)

### Inferences
- **Rough Stockfish call rate.** About 1.07M − 0.18M ≈ 0.89M new nodes per 5-second move. With chess branching around 30-35 legal moves, that is roughly 25k-30k expansions, so about 25k-30k Stockfish depth-1 MultiPV calls per move, or about 5-6k calls per second over 2 expander threads. This is my arithmetic, not a reported number.
- Stockfish 14 uses an NNUE network. The paper calls it "Stockfish 14's neural network-based evaluation function" in §4.1 item 6. Depth-1 MultiPV still includes quiescence search.
- **If Stockfish is not available in our arena.** The SE result shows that search with a material-plus-visibility evaluation is still stronger than ZS21: about +35 Elo by my conversion of 55.0%. It is weaker than full Obscuro by about 262 Elo (my conversion of 81.9%).

### Gaps
- No Stockfish settings are reported (hash size, threads, NNUE on or off, how MultiPV was set to "all moves"). Nor is it stated whether mate scores are mapped to ±1.
- It is not stated exactly what Obscuro does on ties or with mate scores when clamping, beyond "the same manner as ZS21".

---

## Q3. What is KLUSS concretely, how are order-2 opponent infosets built and sampled, and what does it cost?

### Takeaway
KLUSS does not sample opponent infosets. They come from the tree carried over from the previous move.

- I is the set of nodes in the saved tree that are consistent with our new observation. The subgame keeps the downward closure of I² (I plus every opponent infoset that touches I, together with those infosets' other nodes and all their descendants).
- Our own (▲) strategies in the I²∖I region are re-optimized ("unfrozen"). In KLSS they were frozen.
- Only our own infoset is topped up: if it has fewer than 256 positions, uniform random positions from the exactly enumerated set P are added. Each added position gets a singleton opponent infoset (the opponent is assumed to have perfect information there), with alternate value min(Stockfish(s), v*).
- Resolve and Maxmargin gadgets share one tree below the root. The root mixes the two smoothly, depending on whether Resolve "enters" anywhere.

### Cited Findings
- **Knowledge orders.** The connectivity graph G links nodes in the same infoset of either player. The order-k set I^k is the set of nodes at distance < k from I, so I¹ = I and I^∞ is the common-knowledge set. If the true node h ∈ I, then ▲ knows h ∈ I, ▲ knows ▼ knows h ∈ I², and so on. — [O §B.2](https://arxiv.org/html/2506.01242v2)
- **k-KLSS (ZS21).**
  1. Remove all nodes outside the downward closure of I^{k+1}.
  2. Freeze ▲-nodes in closure(I^{k+1})∖closure(I^k) to the blueprint, turning them into chance nodes.

  ZS21 used k = 1. Freezing let its LP-based solver scale, because that region then depends only on ▼'s strategy. — [O §C.6](https://arxiv.org/html/2506.01242v2); [Z §4](https://arxiv.org/html/2106.06068)
- **2-KLUSS (Obscuro).** The one change: ▲-nodes in closure(I²)∖I are unfrozen and re-optimized. "2-KLUSS essentially amounts to pretending that closure(I²) = closure(I^∞)." — [O §C.6](https://arxiv.org/html/2506.01242v2)
- **Why unfreezing is cheap with CFR.** A CFR solver keeps the full tree anyway, so freezing saves nothing. With partial pruning (Brown & Sandholm 2015), "CFR iterations usually take sublinear time in the size of the game tree". — [O §C.6 remark 2](https://arxiv.org/html/2506.01242v2)
- **Why unfreezing helps.** Keeping the I²∖I nodes lets them be expanded, so bluffs can play out over many moves. In ZS21, those nodes dropped out of the tree once the search horizon passed, so bluff opportunities could only be found "locally". — [O §C.6 remark 4](https://arxiv.org/html/2506.01242v2)
- **Safety.** KLSS and KLUSS are not safe in the worst case. They are "often sound in practice" (ZS21; Liu et al. 2023). Liu et al.'s "safe KLSS" requires a value guarantee against every opponent strategy y, drops all nodes outside closure(I¹), and constrains the strategy strongly towards the blueprint, so Obscuro does not use it. — [O §3.1, §C.6 remarks 1 and 5](https://arxiv.org/html/2506.01242v2)
- **ConstructSubgame, step by step (Fig. 9).**
  1. P ← all positions consistent with the observation sequence, found by "simply enumerating all possibilities".
  2. I ← nodes in Γ consistent with the observations.
  3. For each opponent infoset J ⊆ closure(I²), set the alternate value v_alt(J) ← u(x,y|J) − ĝ(J).
  4. While |I| < min{|P|, MinInfosetSize}, with MinInfosetSize = 256: add a random s ∈ P∖I to I, with ▼-infoset J = {s} and v_alt(J) ← min{ṽ(s), v*}.
  5. Set the prior α(J) = ½(y(J)/Σ_J' y(J') + 1/m).
  6. Create a new root where ▼ selects J ∈ J₀.
  7. Make h_J a chance node that picks h ∈ J with probability ∝ π_{−▼}(h).
  8. Attach a PRM+ regret minimizer R_J over [0,1] (the Resolve enter/exit decision).
  9. Delete every node not reachable from the new root.

  — [O Fig. 9](https://arxiv.org/html/2506.01242v2)
- **Saved state between moves.** Obscuro keeps the list of all possible states given its observations, the search tree, and the current profile (x,y). That profile is the blueprint for the next solve. On the first move no blueprint is needed: it solves from the root. — [O §C.1, §B.2](https://arxiv.org/html/2506.01242v2)
- **Sampled roots, and the size of P.** "Although P is small enough to fit in memory (usually |P| ≤ 10^6) ... the program instead samples a small subset I ⊆ P at random, whose size is no more than a few hundred positions." The average number of possible positions was 17,264. — [O §3, App. D](https://arxiv.org/html/2506.01242v2)
- **Alternate values and gifts.**
  - Instead of best-response values u*(x|J), Obscuro uses the on-profile value u(x,y|J) as the alternate value.
  - The gift estimate is ĝ(J) = Σ_{J'a' ⪯ J} [u^cf(x,y;J'a') − u^cf(x,y;J')]^+. It uses counterfactual values, not counterfactual best responses.
  - The reason given is stability, because the blueprint is inaccurate deep in the tree.

  — [O §C.2](https://arxiv.org/html/2506.01242v2)
- **Nonuniform Resolve prior.** Standard Resolve picks the root infoset J uniformly. Obscuro uses α(J) = ½(y(J)/Σ y(J') + 1/m), an even mix of uniform and the blueprint's reach distribution. Resolve stays correct for any fully mixed prior. — [O §C.3](https://arxiv.org/html/2506.01242v2)
- **Resolve vs Maxmargin.** Maxmargin maximizes the minimum margin M(x',J) = u*(x'|J) − u*(x|J). Resolve maximizes the average margin truncated at 0. Obscuro uses Maxmargin when ▼ always exits in the Resolve gadget (the current strategy is "safe") and Resolve otherwise. The switch can happen several times during one search. — [O §B.2, §C.1](https://arxiv.org/html/2506.01242v2)
- **Shared gadget tree and the root mixture (Fig. 10).** Both gadgets share the tree below the root layers. The root opponent distribution is π_▼(J) = p_max·α(J)·π^resolve(J) + (1−p_max)·π^maxmargin(J), where p_max = max_J π^resolve(J). — [O §C.1, Fig. 10](https://arxiv.org/html/2506.01242v2)
- **Why common knowledge is unaffordable.** Infosets in FoW chess are often as large as 10^6 and can reach 10^9; common-knowledge sets can reach 10^18 (lower bound built in §E.1). The two positions in Fig. 1 are linked by a shortest path of 9 in the knowledge graph. — [O §2, §E.1](https://arxiv.org/html/2506.01242v2)

### Inferences
- **Cost of KLUSS.** Beyond enumerating P, the cost is bounded by the size of the carried-over tree (about 181k nodes / 3.2k infosets) plus at most 256 root samples, each needing a Stockfish call for its alternate value. Order-2 structure is never enumerated from P. It exists only where the previous search had built opponent infosets.
- **Positions added fresh.** Their ▼-infosets are singletons, so the opponent is treated as omniscient there, and the min{ṽ(s), v*} cap stops the agent from getting optimistic about positions it has never searched.
- **The "enumerate P" step is a cost the paper excludes.** Footnote 20 states that position enumeration is not counted in the 5 s/move AI-vs-AI time limit.

### Gaps
- No timing is given for enumerating P or building the subgame.
- No numbers are given for how often Resolve vs Maxmargin is active, or for typical |J₀|.

---

## Q4. Equilibrium computation, move selection, purification, time management, threading

### Takeaway
- **Solver.** PCFR+ with alternating updates, played as the last iterate (no averaging).
- **Threads.** One lock-free CFR thread plus two locked expander threads share one tree.
- **Stopping.** The expanders stop first, then CFR runs alone for an extra slice of time.
- **Move choice.** Purify the strategy: play only the top action under Resolve. Under Maxmargin, mix among at most 3 "stable" actions (in the support continuously since the halfway iteration). The time budget is "heuristic" on the remaining clock, with no formula given.

### Cited Findings
- **PCFR+, last iterate.** Obscuro uses predictive CFR+ (Farina, Kroer & Sandholm 2021) and plays the last iterate (x^T, y^T), not the average. Two reasons: (1) stopping time is already random through processor-speed jitter, which in effect mixes over the last few iterates; (2) PCFR+ is conjectured to converge in the last iterate. The measured Nash gap of the last iterate in the expanded game was "approximately equivalent to half a pawn". — [O §3.2, §C.7](https://arxiv.org/html/2506.01242v2)
- **Solver loop (Fig. 10).** RunSolverThread loops RunCFRIteration(▲), then RunCFRIteration(▼), then the RM+ updates of the Resolve entry minimizers R_J. RunCFRIteration does one traversal (MakeUtilities). Then it processes the Visited infosets bottom-up: it backs up the counterfactual values to the parent sequence, updates the regret minimizer, and resets. — [O Fig. 10](https://arxiv.org/html/2506.01242v2)
- **Threads and locking.** One thread runs CFR and two threads expand the tree, sharing it. The expanders use locks to avoid expanding the same node twice. The CFR thread takes no locks and works only on the already-expanded part. — [O §3.4](https://arxiv.org/html/2506.01242v2)
- **Time budget and stopping.** "The time budget is set heuristically based on the amount of time remaining on the player's clock." When it is used up, the expansion threads stop first, and the equilibrium thread stops "after a delay", so that a more precise equilibrium is computed on a fixed tree. — [O §3.4](https://arxiv.org/html/2506.01242v2)
- **Purification rule.**
  - Under Maxmargin (all margins nonnegative), mixing among up to 3 actions is allowed. Under Resolve, the top action is played deterministically.
  - A non-top action may be mixed only if it was in the support of x^t at every iteration t > T_{1/2}, where T_{1/2} is the iteration count when half the time budget had elapsed ("stable" actions).
  - Probability mass of excluded actions moves to the top action.
  - The main text describes this as "1 ≤ m ≤ 3 ... only allow mixing when the algorithm believes its computed strategy is safe ... x^T can guarantee expected value at least as good as what the algorithm thought possible before the turn".

  — [O §3.5, §C.8, Fig. 8](https://arxiv.org/html/2506.01242v2)
- **Pseudocode detail.** Fig. 8 line 13 implements "if using Resolve, purify completely" as the test p_max = 0. Note that Fig. 8 line 21 literally says "sample a* ∼ π(·|I)" after building π_play, which looks like a typo for π_play. — [O Fig. 8](https://arxiv.org/html/2506.01242v2)
- **Opponent model.** Obscuro does not model the opponent and plays an approximate equilibrium. — [O §E.6](https://arxiv.org/html/2506.01242v2)

### Inferences
- With alternating updates, a lock-free solver, and the expanders gated by the "New" flag, a single-threaded version can interleave the threads in a fixed order with little change in behavior. The FTT reimplementation (Q7) did exactly that.
- The T_{1/2} stability rule needs a per-action "continuously in support since T_{1/2}" flag at the root infoset only.

### Gaps
- No PCFR+ hyperparameters are given (prediction = last instantaneous regret is the standard choice, but it is not stated), and no discounting.
- No formula for time allocation, and no length for the post-expansion CFR-only delay.
- The paper says "CFR" iterations use partial pruning (§C.6), but the exact pruning rule is not given beyond π_{−i}(ha) > 0 in Fig. 11.

---

## Q5. Results and ablations, with numbers

### Takeaway
Obscuro scored 85.1% against ZS21 (about +303 Elo by my conversion), 97/100 against humans rated 1450-2006 on chess.com, and 16-4 against the #1 human (rated 2318).

Ablations, each scored by full Obscuro at 5 s/move:

| Version without… | Obscuro's score |
|---|---|
| purification | 70.2% |
| KLUSS (i.e. with 1-KLSS freezing) | 58.0% |
| one-sided expansion (i.e. two-sided GT-CFR) | 53.3% |
| nonuniform Resolve prior | 53.3% |
| Stockfish (i.e. the SE evaluator) | 81.9% |

GT-CFR alone, with all four improvements switched off, already beats ZS21 72.6%. Each doubling of think time is worth about 45 Elo at 1/16-1/2 s and about 16 Elo at 4-16 s.

### Cited Findings
- **vs ZS21.** 1,000 games: 85.1% (+834 =33 −133). — [O §4](https://arxiv.org/html/2506.01242v2)
- **vs humans of varying strength.** Time control 3+2. 117 games played, 17 excluded (disconnections, opponents leaving, opponents losing on purpose). Over the remaining 100: 97% (+97 =0 −3). Opponents were rated 1450-2006 (chess.com FoW). — [O §4](https://arxiv.org/html/2506.01242v2)
- **vs the #1 human.** 20 games at 3+2 over two days, against a player rated 2318 and ranked #1 on the chess.com FoW blitz leaderboard (16 Aug 2024): 80% (+16 =0 −4), +241 Elo, p = 0.0118 (exact binomial). Games: https://lichess.org/study/sja93Uc0 ; curated games vs other humans (including all 3 losses): https://lichess.org/study/1zHFym7e — [O §4](https://arxiv.org/html/2506.01242v2)
- **Ablation setup.** All ablations at 5 s/move. Each is Obscuro vs Obscuro with one technique off, unless stated otherwise. — [O §4.1](https://arxiv.org/html/2506.01242v2)
  1. Purification off (mixing among all stable actions, even with negative margin or more than 3 of them): Obscuro scored 70.2% (+662 =79 −259), 1,000 games.
  2. KLUSS off (infosets not touching our infoset frozen, as in 1-KLSS): 58.0% (+532 =96 −372), 1,000 games.
  3. One-sided GT-CFR off (two-sided expansion as in Schmid et al. 2023): 53.3% (+4535 =1583 −3882), 10,000 games.
  4. Nonuniform Resolve prior off (uniform prior): 53.3% (+4595 =1478 −3927), 10,000 games.
  5. Two-sided GT-CFR only (items 1-4 all off) vs ZS21: 72.6% (+711 =30 −259), 1,000 games. This isolates GT-CFR + CFR against ZS21's LP solver and iterative deepening.
  6. Weaker evaluation: Obscuro vs SE Obscuro 81.9% (+787 =63 −150), 1,000 games; SE Obscuro vs ZS21 55.0% (+5258 =486 −4256), 10,000 games.

  "All results ... are highly statistically significant (z > 5)."
- **Time scaling (§4.2, Fig. 3).** 10,000 games per match, each version against the version with half its time:

  | Time per move | Score vs half the time |
  |---|---|
  | 1/8 s | 56.4% |
  | 1/4 s | 56.5% |
  | 1/2 s | 56.7% |
  | 1 s | 54.0% |
  | 2 s | 53.7% |
  | 4 s | 52.3% |
  | 8 s | 52.4% |
  | 16 s | 52.3% |

  Obscuro also won 1,000 of 1,000 games against a random player. — [O §4.2](https://arxiv.org/html/2506.01242v2)
- **Self-play and opening statistics.**
  - In 10,000 self-play games at 5 s/move, White scored 57.5% (+4935 =1623 −3442).
  - Every game of 12 plies or fewer was decided by an uncovered Qa4+/Qa5+.
  - First-move distribution, White: d4 66.4%, c4 29.6%, e4 1.9%, Nc3 1.4%, c3 0.4%, Nf3 0.2%.
  - First-move distribution, Black: Nc6 32.5%, c6 25.1%, e6 20.7%, Nf6 15.9%, c5 4.8%, d5 0.9%.

  — [O §E.3, Table 1](https://arxiv.org/html/2506.01242v2)
- **Game and search statistics.** Over a 1,000-game sample at 5 s/move: average game length 116.6 plies; search depth 10.7 plies; tree 1,070,552 nodes and 14,404 infosets; carried-over tree 181,421 nodes and 3,162 infosets; 17,264 possible positions on average. — [O App. D](https://arxiv.org/html/2506.01242v2)

### Inferences
- **My Elo conversions** (400·log10(p/(1−p))):

  | Comparison | Elo |
  |---|---|
  | vs ZS21 | +303 |
  | KLUSS ablation | +56 |
  | purification ablation | +149 |
  | one-sided GT-CFR ablation | +23 |
  | Resolve-prior ablation | +23 |
  | GT-CFR-only vs ZS21 | +169 |
  | Stockfish vs simple eval | +262 |
  | SE Obscuro vs ZS21 | +35 |

  Time doublings are worth about +45 Elo below 1/2 s, +26-28 Elo at 1-2 s, and +16 Elo at 4-16 s. Summing the doublings, 1/16 s → 16 s is worth about 240 Elo.
- **Ranking of components.** Stockfish-quality leaf evaluation (+262) and purification (+149) matter most. The GT-CFR/CFR replacement of ZS21's LP and iterative deepening comes next (+169 vs ZS21). KLUSS unfreezing (+56) follows, then one-sided expansion and the Resolve prior (+23 each).
- **Purification.** It is the biggest single algorithmic gain, and it is cheap to implement.

### Gaps
- There are no ablations of C (the PUCT constant), MinInfosetSize = 256, MaxSupport = 3, the alternate-value and gift changes of §C.2, or the best-child initialization of §C.5.
- There is no ablation with fewer threads or cores.
- There is no result for Obscuro vs ZS21 at equal compute, and ZS21's time setting in the 1,000-game match is not given.

---

## Q6. ZS21: method and results

### Takeaway
ZS21 (NeurIPS 2021) introduced k-KLSS and played dark chess with depth-limited, nested 1-KLSS. Its components:
- an exact LP-based equilibrium solver, with nonuniform iterative deepening that prefers checks, captures, promotions and high-valued moves;
- 200 sampled root particles drawn from the exactly tracked infoset;
- an entropy-based information-seeking penalty;
- transposition merging;
- a reach-Maxmargin → reach-Resolve fallback;
- Stockfish 13 at depth 1 squashed by tanh(cp/600).

It ran on 6 CPU cores. It beat its depth-1 baseline 59.5-40.5 and lost 1-9 to the then #1 human, for an estimated rating of about 2000.

### Cited Findings
- **k-KLSS.** Fix ⊕'s strategy outside closure(I^k), then do ordinary subgame solving.
  1. Nodes outside closure(I^{k+1}) are pruned.
  2. Payoffs of the frozen ⊕-nodes in closure(I^{k+1})∖closure(I^k) are folded into the row of ⊕'s empty sequence, and those nodes are discarded.
  3. For k = 1, transpositions in I may be merged, with a small amount of incorrectness.

  — [Z §4](https://arxiv.org/html/2106.06068)
- **Safety theory.**
  - Proposition 3: 1-KLSS applied at every infoset can raise exploitability by a factor linear in game size.
  - Theorem 4: folding the solves back into the blueprint gives non-increasing exploitability.
  - Theorem 5: solving only on an ancestor-closed independent set of G′ is safe.
  - Theorem 9: 1-KLSS from an NE blueprint at every infoset yields an "affine equilibrium", which cannot be exploited by any NE opponent strategy.

  — [Z §4.1-4.3](https://arxiv.org/html/2106.06068)
- **Medium-sized games.** Blueprints were made deliberately weak (ε-uniform, ε = 0.25), then nested 1-KLSS with Maxmargin was applied at every infoset, solved with Gurobi. Exploitability fell in every game except the toy 100-matching-pennies. Kuhn poker went from .0124 to .0015 (ratio 8.3); 4-card Goofspiel (random order) went from .171 to .077; Leduc variants improved only about 1.01-1.09×. — [Z §7, Table 1](https://arxiv.org/html/2106.06068)
- **Dark chess agent.** Depth-limited 1-KLSS with only a value function (no blueprint, no continuation strategies); nested, rerun every turn. Its acknowledged weakness: nodes fall off the end of the tree, which "equates to always assuming that the opponent knew the exact state of the game d timesteps ago". — [Z §6](https://arxiv.org/html/2106.06068)
- **Tree growth (iterative deepening).** Solve the trunk exactly (LP), then expand internal leaves in the support of either player. If h is in the support of both players, expand all children of h. Otherwise expand only the "most interesting" child: checks, captures and promotions first, then the highest ũ(ha). Do not expand nodes that neither player reaches. On the d-th iteration, only nodes at depth ≤ d may be expanded unless both players support them, so newly sampled roots can catch up. — [Z App. D.2, D.3, Alg. 15](https://arxiv.org/html/2106.06068)
- **Particles.**
  - ZS21 keeps the exact infoset I, transpositions merged; it "rarely exceeds size 10^7".
  - When the tree's I′ has at most L particles, it samples L − |I′| new roots uniformly from I∖I′ (L = 200). The opponent is assumed to know the exact node there, with alternate payoff min(ũ(h), û).
  - An information-seeking penalty with M = 10^7 is added to keep |I| manageable. ZS21 App. D.3 states it as 2^{−H(a)}|I|/M, but Alg. 15 line 20 writes B[Ia, ∅] ← (1 − 2^{−H(a)})|I|/M. These two forms disagree; I report both as written.

  — [Z App. D.3, Alg. 15](https://arxiv.org/html/2106.06068)
- **Gadget choice.** First try reach-Maxmargin, with gift estimate Σ(u*(x|I′a′) − u*(x|I)) from the blueprint. If any margin is negative, switch to reach-Resolve with uniform root weights. — [Z App. D.4](https://arxiv.org/html/2106.06068)
- **Results.**
  - Ran on one machine with 6 CPU cores.
  - 100-game match vs a baseline (the same algorithm with imperfect-information search only to depth 1, then perfect-information Stockfish iterative deepening): 59.5-40.5.
  - One author, rated about 1700, won 2 of 20+ games.
  - Lost 1-9 to FM Luis Chan ("luizzy", rated 2416, then #1 on FoW blitz). It often gained a big advantage in the opening and middlegame, then threw it away in the endgame "by playing too pessimistically".
  - Estimated strength about 2000.

  — [Z §7](https://arxiv.org/html/2106.06068)
- **Obscuro's summary of ZS21.** ZS21 uses 1-KLSS, an LP-based equilibrium solver and iterative deepening. Obscuro inherits ZS21's Resolve/Maxmargin switching and its root-sampling rule. — [O §C.1, §C.6, §4.1 item 5](https://arxiv.org/html/2506.01242v2)

### Inferences
- ZS21's endgame pessimism and short-horizon bluffing are exactly what Obscuro's unfreezing (bluffs that persist across moves) and Resolve prior address.
- ZS21's "interestingness" ordering (checks, captures, promotions first) is a cheap alternative to PUCT for a CPU-limited build.

### Gaps
- The full baseline-agent appendix and the commented-games link in ZS21 were not retrieved.
- ZS21's per-move time and tree size are not reported.

---

## Q7. Is code available? What follow-up work exists (2025-2026)?

### Takeaway
No code for Obscuro or ZS21 has been released. An independent paper (Fan & Farina, Nov 2026) states this explicitly and built its own single-threaded C++ reimplementation with node budgets. That reimplementation reproduces Obscuro's self-play statistics closely, and it is beaten by a learned transformer policy (FTT): 59.6% at 1M nodes, 55.7% at 3M nodes. Other follow-ups are theoretical (FoW endgames, gadget equilibrium refinement) or concern other games.

### Cited Findings
- **Code.** Neither the paper nor the arXiv listing links code (no GitHub URL appears in the v2 text, which I checked). The slides of Sandholm's CMU 15-888 lecture (F25) add no implementation details beyond the paper. — [O](https://arxiv.org/html/2506.01242v2); [Lecture 13 slides](https://www.cs.cmu.edu/~sandholm/cs15-888F25/Lecture_13_KLUSS_fow-chess.pdf)
- **No code, stated independently.** "Our C++ reimplementation of the search of Zhang and Sandholm, whose authors have released no code." — [F App. D.3](https://arxiv.org/abs/2611.35759)
- **Publication.** Obscuro appeared at ICLR 2026. The OpenReview forum (id afaakBqkvb) was blocked by a bot-challenge, so reviews were not read. — [ICLR 2026 poster](https://iclr.cc/virtual/2026/poster/10008679)
- **What the FTT reimplementation keeps.** The exact set of possible positions; the 2-KLUSS subgame over the kept tree; PCFR+ with the Resolve and Maxmargin gadgets; one-sided GT-CFR; Stockfish 14 at depth 1. — [F App. D.3](https://arxiv.org/abs/2611.35759)
- **How it differs from the paper.**
  - The budget is a node count, not time.
  - One thread interleaves the solver and the two expanders "in a fixed order".
  - Their rule variant ends the game when a mover leaves its own king attacked.
  - Repetition and the 50-move rule are not modelled in the tree.
  - Two unspecified choices were tuned to match Obscuro's opening statistics.

  — [F App. D.3](https://arxiv.org/abs/2611.35759)
- **Validation of the reimplementation at 1M nodes.**

  | Statistic | Reimplementation | Paper |
  |---|---|---|
  | White score | 0.570 | 0.575 |
  | Tree nodes | 999,639 | 1,070,552 |
  | Infosets | 12,858 | 14,404 |
  | Draws | 0.257 | 0.162 |
  | Game length (plies) | 105.1 | 116.6 |
  | Average possible positions | 135,055 | 17,264 |

  Of 7,168 games, 49 had no result because the set of possible positions passed 10^9, and 2 because the engine gave no answer within two hours. — [F App. D.3](https://arxiv.org/abs/2611.35759)
- **FTT final policy (one forward pass per move) vs the reimplementation** (256 color-swapped pairs per size). — [F Table 6](https://arxiv.org/abs/2611.35759)

  | Tree size (nodes) | FTT score |
  |---|---|
  | 1,000 | 87.4% |
  | 3,000 | 84.5% |
  | 10,000 | 79.3% |
  | 30,000 | 73.9% |
  | 100,000 | 64.8% |
  | 300,000 | 59.1% |
  | 1,000,000 | 59.6% ± 2.0 |
  | 3,000,000 | 55.7% ± 2.1 |

  FTT training was 5,000 iterations of imitating a full-board chess policy, then 40,000 self-play iterations (2.1×10^10 transitions; 1,024 environments × 512 steps). — [F §4.2, App. B.4/Table 4](https://arxiv.org/abs/2611.35759)
- **Endgame theory.** Gehnen & Stannat (Jan 2026) give the first theoretical analysis of FoW endgames: KQ vs K is always a win; KR vs K cannot force a win; KRR vs K can. — [arXiv 2601.18813](https://arxiv.org/abs/2601.18813)
- **Gadget equilibria.** Equilibria of gadget games are equivalent within the gadget but perform very differently in the full game. The paper proposes gadget-game sequential equilibria, reports more than 50% exploitability reduction on benchmarks, and gives "insights into the surprising superiority of the resolving gadget over the max-margin gadget". It is not evaluated on FoW chess. — [arXiv 2601.17131](https://arxiv.org/abs/2601.17131)
- **Ataraxos (Nature 2025).** A superhuman Stratego AI using RL plus test-time search under hidden information, at far lower compute than earlier efforts. It cites Obscuro but does not play FoW chess. — [arXiv 2511.07312](https://arxiv.org/abs/2511.07312)

### Inferences
- **Strength vs tree size.** FTT's scores imply the reimplementation gains strength steeply up to about 100k-300k nodes and only a little beyond. 300k nodes (59.1%) is statistically indistinguishable from 1M nodes (59.6%). For a 2-core budget, a tree of a few hundred thousand nodes may capture most of the value of search, although this is measured against a single opponent type.
- **Memory risk.** The |P| > 10^9 failures show that exact enumeration of P can blow up memory or time in some games. With 4 GiB, a cap or approximation on P is needed: ZS21 used its information-seeking penalty, and a sampling fallback is another option.

### Gaps
- No public FTT or reimplementation code link was confirmed; I did not check whether one is released.
- Reviews on OpenReview were not accessible.

---

## Q8. Compute gaps vs our arena (180+2, 2 CPU cores, 4 GiB, no GPU, offline)

### Takeaway
Obscuro needs no GPU, and its human matches used a 6-core desktop. At 3+2, with about 58 own moves per game, it gets about 5 s/move, the same setting as all its statistics. Our arena gives 2 cores instead of 3 working threads (1 CFR + 2 expanders). Obscuro's ablations even ran on 5 cores per side. Our compute is therefore roughly ⅓-½ of theirs per move. By their time-scaling curve that costs only about 16-26 Elo. Two larger risks for us are having no Stockfish NNUE evaluator (about −262 Elo for a simple evaluator) and P blowing up in memory.

### Cited Findings
- Human matches ran on "a single desktop machine with a 6-core Intel i5 CPU". Ablations and other matches ran on a 64-core AMD EPYC using 10 cores (5 per side). — [O App. D](https://arxiv.org/html/2506.01242v2)
- The implementation uses 3 threads: 1 CFR and 2 expanders. — [O §3.4](https://arxiv.org/html/2506.01242v2)
- The human games used 3 minutes + 2 s/move, "the most popular time control" on chess.com at the time. — [O §4](https://arxiv.org/html/2506.01242v2)
- The average game is 116.6 plies (58.3 moves per side). At 5 s/move the tree averages 1.07M nodes. Enumerating P is excluded from the 5 s. — [O App. D, fn. 20](https://arxiv.org/html/2506.01242v2)
- Each time doubling is worth 52.3-54.0% at 1-16 s/move. — [O §4.2](https://arxiv.org/html/2506.01242v2)
- Obscuro "ran on regular consumer hardware" and is "completely based on real-time search". — [O §5](https://arxiv.org/html/2506.01242v2)
- A single-threaded reimplementation running 1M-node budgets reproduced Obscuro's tree statistics. — [F App. D.3](https://arxiv.org/abs/2611.35759)

### Inferences
- **Time per move.** 180 s / about 58 moves + 2 s increment ≈ 5.1 s/move. That matches Obscuro's 5 s/move ablation setting, so its published numbers are representative for our time control. P-enumeration time comes on top.
- **Compute.** Going from 3 threads to 2 cores is about 0.6-0.7× the work; going from 5 cores to 2 is 0.4×. With 16-26 Elo per doubling in the 1-4 s range, the shortfall is roughly −15 to −35 Elo against an equal-algorithm Obscuro. My estimate of the tree we could reach is 300k-600k nodes per move, and by the FTT data (300k vs 1M nodes) that loses little.
- **Memory.** 1M nodes per tree fits in 4 GiB if nodes are compact (about 64-128 bytes per history: a pointer or offset to the infoset, the child range, Stockfish value, flags). Infoset records with per-action regrets and statistics are about 14k × ~30 actions. P averaged 17k positions (135k in the reimplementation) but can exceed 10^9, so P needs a hard cap.
- **Evaluator.** If a Stockfish binary can be bundled offline, depth-1 MultiPV calls at about 5-6k/s across both cores is the target load. Without it, a material-plus-visibility evaluator still gives a "beats ZS21" level bot (SE Obscuro +35 Elo vs ZS21) but loses about 262 Elo to full Obscuro.
- **Cheapest high-value components:**
  1. purification with the T_{1/2} stability rule and MaxSupport = 3 (+149 Elo);
  2. KLUSS unfreezing of I²∖I (+56);
  3. one-sided expansion and the ½ uniform + ½ blueprint Resolve prior (+23 each);
  4. best-child initialization of new infosets.

### Gaps
- No published results for Obscuro on 2 cores or under 4 GiB.
- No reported Stockfish call latency, so the evaluator load estimate above is inferred.
