# Robust decision-making, information management, deception and decision noise for a Fog-of-War chess bot

Scope and relation to earlier notes. This file extends `research_notes/Imperfect information game bot strategies/` (especially `opponent_modeling_information.md`, plus `pimc_fixes.md` §3/§5 and `game_theoretic_search.md` Q5). Those files already cover these items in detail, which are only referenced here, not repeated:
- Parker/Nau/Subrahmanian paranoid-vs-overconfident tables.
- Penumbra's paranoia/caution grid.
- StrangeFish2's 0.7·mean + 0.3·min aggregation, decision-aware sensing and sneak-attack terms.
- Obscuro's purification ablation (70.2%) and KLUSS ablation.
- DeepNash's thresholding and the 9-versus-6 information-over-material example.
- SPARTA's deviation threshold.
- Fern & Lewis ensemble combining.

New primary material read for this file:
- Favini's Kriegspiel PhD thesis (Darkboard): full text extracted.
- Obscuro arXiv HTML, Appendices C.5–C.8 and E.1–E.7 (bluff and mixing examples).
- RAMCP abstract and introduction.
- Abstract-level sources on robust and risk-sensitive MCTS, ambiguity-averse decision theory, Bayesian persuasion, least-inferable policies, the optimizer's curse, common random numbers, and plan stability.

Our constraints throughout: 180 s + 2 s/move, 2 CPU cores, no network. At ~50–60 moves per side that is roughly 4–5 s per move. "Cheap" below means it reuses the per-world move scores the bot already computes. "Expensive" means it needs a second belief tracker or extra searches.

Our measured symptoms, used to judge each mechanism:
- (S1) Walk-ins to hidden attacks in moves 20–40.
- (S2) About 54 pawns lost per 100 moves to attackers in the fog.
- (S3) A uniform-over-worlds security penalty halves walk-ins on replayed positions but is neutral in 50 self-play games.
- (S4) Belief-weighted versions of the penalty are worse.
- (S5) The same position replayed gives a different move about 50% of the time.

---

## Q1. Safe/robust decision rules: maximin, paranoid vs overconfident, ambiguity-averse/DRO/CVaR, safe exploitation, robust Nash response; evidence in large games; how risk aversion should vary with game state

### Takeaway
Pure worst case over worlds (paranoia, maximin) is repeatedly shown to fail in large hidden-information games. Mild, *targeted* pessimism is neutral to positive:
- Penumbra: 10% paranoia was best.
- StrangeFish2: 30% min weight.
- Darkboard: an explicit per-piece "material safety" term.
- Obscuro: assume a perfect-information opponent only for unmodeled states.

Decision theory gives the right shape for our case. Maxmin expected utility over a *small set of priors* (for example {belief, uniform}) is a principled middle ground between "trust the belief" and "assume the worst world". It also explains why the uniform penalty beat the belief-weighted one (S3/S4): the uniform prior protects against a belief that is wrong in the tail.

Safe exploitation (Ganzfried & Sandholm) and Obscuro's "mix only if safe" share one usable rule that needs no opponent prediction: **only take on extra risk up to the surplus you currently hold over your guaranteed value.** Risk aversion should rise when ahead (concave win-probability utility) and fall when behind or short of time. I found no FoW/Kriegspiel ablation of state-dependent risk.

### Cited Findings

**Large-game evidence on pessimism (new detail beyond prior notes)**
- Darkboard, the strongest Kriegspiel program of its era (best ICC Elo 1814, top 20; 5,724 games in 2006: 52% W / 17% D / 31% L), used an explicit *material safety* coefficient per friendly piece in [0,1]. It is computed from the "age matrix" around the piece (how long since each nearby square was known empty) and the piece's protection level, with a flag that lowers safety for the piece just moved. The author states it "does not represent a probability of the piece being captured… its result simply provides a reasonable measure of the urgency with which the piece should be protected or moved away from danger." — [Favini PhD thesis, §4.5.1 and §4.6](https://amsdottorato.unibo.it/id/eprint/2403/1/favini_gianpiero_tesi.pdf)
- Favini's first MCTS Kriegspiel attempt (random opponent-piece placement plus random playouts) won under 2% against the minimax Darkboard. Two of the three diagnosed causes concern defence:
  - The generated boards "did not account for the high correlation between different pieces, that is, pieces protecting other pieces. Kriegspiel players generally protect their pieces quite heavily."
  - Random opponent moves "underestimated the opponent's ability to coordinate an attack and hardly paid attention to its own defense."
  
  — [Favini thesis, §5.6](https://amsdottorato.unibo.it/id/eprint/2403/1/favini_gianpiero_tesi.pdf)
- The successful MCTS version (Darkboard 2.0, "approach C") replaced playouts with a weighted average over an opponent-piece probability model. It reached ICC average Elo 1626 vs 1543 for Darkboard 1.0 (7,121 games, avg opponent 1646). Favini attributes its strength to UCT selection "favoring the paths of least danger and highest reward." — [Favini thesis, §5.9, Table 5.1](https://amsdottorato.unibo.it/id/eprint/2403/1/favini_gianpiero_tesi.pdf); [Ciancarini & Favini, IJCAI 2009](https://ijcai.org/proceedings/2009/86)
- Obscuro's default for a newly sampled state with no prior computation is pessimistic: "the opponent is assumed to have perfect information." Its main machinery instead models what the opponent knows, which enables bluffing (see Q3). — [Zhang & Sandholm, Obscuro, App. C.1, §3.1](https://arxiv.org/html/2506.01242)
- Obscuro's own documented loss path is a two-move king loss: "can lose in two moves (1. c4 d5 2. Qa4+ d4)." So "any player can beat it as White with positive probability." The authors accept this exploitable risk rather than play fully safe. — [Obscuro, App. E.6](https://arxiv.org/html/2506.01242)

**Ambiguity-averse and robust decision rules (theory)**
- Gilboa–Schmeidler maxmin expected utility (MMEU) ranks acts "according to the minimal expected utility over a set of probabilities." α-maxmin expected utility "interpolates between optimistic and pessimistic evaluation." Choquet expected utility contains MMEU as a special case. — [Casadesus-Masanell et al., JET 2000](https://pages.stern.nyu.edu/~dbackus/Exotic/1Ambiguity/CasadesusMasanell%20et%20al%20JET%2000.pdf) (via search summary)
- Minimax regret (Savage) is the main alternative to maxmin. Halpern & Leung's "minimax weighted expected regret" uses *weighted* sets of probabilities, down-weighting implausible priors rather than treating all members of the set equally. — [Stoye, Axioms for minimax regret](https://stoye.economics.cornell.edu/docs/AxiomsRegret.pdf); [Halpern & Leung, weighted regret](https://www.cs.cornell.edu/home/halpern/papers/mwr.pdf)
- Distributionally robust POMDPs maximize worst-case reward over an ambiguity set of transition-observation distributions (moment-based set; value function remains piecewise-linear convex in the belief; solved by heuristic search value iteration). — [Nakao, Jiang, Shen, DR-POMDP](https://arxiv.org/abs/1906.05988)
- A caveat for "worst case over beliefs": in robust POMDPs, Saghafian argues "the set of beliefs about the state… cannot be used as an information state" even under rectangularity. Robustness over beliefs is not a free drop-in for a belief-based planner. — [Saghafian, Robust POMDPs](https://scholar.harvard.edu/sites/scholar.harvard.edu/files/saghafian/files/rpomdp-submitted_web.pdf)
- Ambiguity can also be placed on the belief itself: one group-DR-RL formulation "hold[s] a belief over task mixtures and find[s] the worst possible belief within the set." — [Group DR-RL, arXiv 2210.12262](https://arxiv.org/pdf/2210.12262.pdf) (search summary; details unverified)

**Robust and risk-sensitive tree search (abstract-level)**
- RAMCP formulates "the risk-sensitive planning problem as a two-player zero-sum game, in which an adversary perturbs the agent's belief over the models." RAMCP-F converges "without having to rebuild the search tree as the underlying belief… is perturbed." RAMCP-I is cheaper, has no guarantees, but performs comparably. Tested only on bandits and a patient-treatment MDP. — [Sharma, Harrison, Tsao, Pavone, RAMCP](https://arxiv.org/abs/1901.02577)
- Risk-averse Bayes-adaptive MCTS (Rigter, Lacerda, Hawes, NeurIPS 2021) optimizes CVaR by recasting it as a two-player game against an adversary perturbing probabilities. It claims to be the first MCTS adaptation to CVaR in sequential decisions. — [arXiv 2102.05762](https://arxiv.org/abs/2102.05762)
- CVaR-MCTS adds empirical CVaR of rollout returns to UCT selection with a dual-updated risk threshold, with PAC tail-safety guarantees. — [arXiv 2508.05441](https://arxiv.org/abs/2508.05441)
- An entropic-risk MCTS exposes one parameter β that tunes behaviour from risk-neutral (β→0) to risk-averse. — [arXiv 2601.17667](https://arxiv.org/pdf/2601.17667)
- None of these risk-sensitive MCTS papers is evaluated on an adversarial board game. I found no CVaR-vs-min-vs-mean comparison in Kriegspiel, RBC or FoW chess.

**Safe exploitation / restricted response (what transfers without opponent prediction)**
- Ganzfried & Sandholm (2015): exploitation is safe only up to the "gifts" the opponent has given, i.e. the accumulated value above the equilibrium guarantee. Their algorithms bank gifts and risk at most that amount. They need an exact equilibrium. Jeary & Turrini (2023) relax this to ε-equilibria and test only on generalized Kuhn poker. — [Jeary & Turrini 2023](https://arxiv.org/pdf/2307.12338); original in [Ganzfried thesis CMU-CS-15-104](https://www.csd.cmu.edu/sites/default/files/phd-thesis/CMU-CS-15-104.pdf) (not read in full)
- Obscuro implements the same principle internally. Its strategy is "safe" when it guarantees at least the expected value it believed it had before the turn. It mixes (takes variance) only when safe, and plays the top action deterministically otherwise. — [Obscuro, §3.5, App. C.8](https://arxiv.org/html/2506.01242)
- Restricted Nash response and data-biased response (Johanson & Bowling) are covered in the prior notes. All require an opponent model, which the user rules out. — see `opponent_modeling_information.md` §1

**Risk attitude vs game state**
- Ordinal MCTS (rank-based backups) prefers win-rate-maximizing actions. The authors observe standard score-averaging MCTS "plays more safely—often too cautious and averse to risking any potentially deadly effect." The objective's shape alone changes risk behaviour. — [Ordinal MCTS, arXiv 2101.10670](https://arxiv.org/pdf/2101.10670) (search summary)
- StrangeFish2 drops its worst-case weight to 0 and goes aggressive below 60 s of clock. Obscuro gates risk on being "safe". Both are covered in the prior notes, §5. — [StrangeFish2 source](https://github.com/ginoperrotta/reconchess-strangefish2); [Obscuro](https://arxiv.org/html/2506.01242)
- I found no game-AI study that varies risk aversion with material lead and measures the effect.

### Inferences
- **Why uniform beat belief-weighted (S3/S4), in decision-theory terms.** The uniform penalty is MMEU-like behaviour with a non-informative prior: it does not let the belief model rule out the world with the hidden attacker. The belief model was presumably fit to typical play, so it is least reliable in exactly the rare-attacker tail that causes walk-ins. Belief weighting moves the penalty mass *away* from those worlds. This matches the prior notes' StrangeFish2 `min_board_weight=0.02` floor and Fianchetto's up-weighting of "low-probability" attacks, both hedges against a miscalibrated tail.
- **Concrete component R1: two-prior MMEU security term.** penalty(move) = max(E_uniform[loss of moved piece], E_belief[loss]), or the α-MEU blend α·max + (1−α)·mean of the two.
  - Cost: zero beyond the current penalty (both expectations come from the same per-world capture check).
  - Expected impact: keeps the walk-in reduction of the uniform version while not over-penalizing in positions where the belief is sharp and correct.
- **Why the penalty was neutral in self-play (S3).** Parker's degeneration argument applies: a penalty applied to *all* moves from ply 0 makes every active move look risky, so the bot trades activity for safety. Against a copy of itself, which shares the same walk-in weakness, the activity loss may cancel the safety gain. A regret form is better than an absolute penalty. Penalize a move by how much *more* expected material it exposes than the safest move with a comparable mean score. Moves that are all equally exposed are then not penalized, which avoids Parker's "all moves look terrible" collapse.
- **Component R2: "risk budget" rule (G&S/Obscuro gift banking, no opponent model needed).** Let V0 be the value the bot expected before the opponent's last move and V the current robust value. Allow moves whose worst-α-world loss exceeds the safe move's by at most max(0, V − V0) + ε. Equivalently, raise the security weight when the bot has *no* surplus.
  - Cost: bookkeeping only.
  - This is the principled replacement for a flat penalty weight.
- **Component R3: state-dependent risk via utility shape.** Map evaluations to win probability with a logistic before averaging over worlds. The averaging is then automatically risk-averse when ahead (concave region) and risk-seeking when far behind (convex region). The codebase reportedly already has a win-probability utility, default off. Add the clock rule: drop the security weight below ~20 s, mirroring StrangeFish2.
- **CVaR vs min.** With N sampled worlds, CVaR_α (mean of the worst ⌈αN⌉ worlds) is a smoother, sample-noise-tolerant min. α≈0.1–0.2 corresponds to Penumbra's best paranoia setting. It is untested in any chess variant (gap), but it costs nothing given per-world scores.
- **What not to do.** Full RAMCP, DR-POMDP or CVaR-MCTS solvers are too expensive and untested in games. Their useful core, "evaluate under an adversarially perturbed belief within a small set", is exactly what R1/CVaR capture cheaply.

### Gaps
- No primary source compares CVaR, thresholded min, MMEU over priors, or minimax regret against mean/min blends in Kriegspiel, RBC or FoW chess.
- Could not read the full Ganzfried & Sandholm 2015 paper. Their quantitative Kuhn-poker results are not recorded here.
- RAMCP and risk-averse BAMCP results were seen only at abstract level. The RAMCP PDF text extraction failed beyond the abstract.
- No study of state-dependent (ahead/behind) risk weighting with an ablation in any hidden-information board game.

---

## Q2. Information gathering: value of information in RBC, entropy-reduction move selection, and when scouting pays in FoW chess

### Takeaway
The prior notes established that decision-relevant VoI (StrangeFish2), not raw uncertainty reduction, wins in RBC. The new evidence is Darkboard, the one strong Kriegspiel bot with an explicit information term in its *move* evaluation, which is our setting: no sense action. It minimized a "chessboard entropy" that is *not* Shannon entropy. It is the sum, over squares, of "how bad it would be if an enemy piece were there" × "how long since I last knew this square". That is a threat-weighted staleness measure, close to what our walk-in problem needs.

The FoW translation: scouting pays when it refreshes stale squares *from which our valuable pieces could be attacked*. In FoW, a piece's vision equals its move set, so defending, attacking and seeing are the same act.

### Cited Findings
- **Darkboard's information term.** "the evaluation function is designed to make information desirable (precisely, it is designed to make the lack of information undesirable)."
  - Chessboard entropy E rises after every opponent move and falls after each of the player's moves. Darkboard minimizes the two-ply net ΔE.
  - E = Σ_squares undesirability(square) × f_E(age(square)). Undesirability is the sum of per-piece-type negative constants for every enemy piece that could be on that square; these are "generally small, with the exception of enemy pawns on the player's second or third ranks." f_E is monotone non-decreasing with f_E(0)=0 and models uncertainty growing with time since last observation.
  - "In the beginning, entropy increases steeply no matter what is done; however, in the endgame, the winner is usually the player whose chessboard has less entropy."
  
  — [Favini thesis, §4.5.3](https://amsdottorato.unibo.it/id/eprint/2403/1/favini_gianpiero_tesi.pdf)
- Darkboard's controlled-squares (mobility) term had to be kept small and time-varying: "setting this weight too high will cause the pieces to scatter excessively all over the chessboard, weakening the defensive structure." This is a direct warning about vision-maximizing terms in a Kriegspiel-like game. — [Favini thesis, §4.5.2](https://amsdottorato.unibo.it/id/eprint/2403/1/favini_gianpiero_tesi.pdf)
- RBC: "simply minimizing uncertainty is insufficient. Accounting for the impact of exactly what one will do with an observation appears to be critical." The winner ranked 10th of 15 on board-count reduction. — [Gardner et al., NeurIPS 2022 RBC report](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- StrangeFish2 scores senses mostly by expected outcome of the next move choice. Its coefficients include a worst-outcome weight (0.2) and a negative outcome-variance weight (−0.3), i.e. information valued for risk reduction. (Detail in prior notes.) — [StrangeFish2 source](https://github.com/ginoperrotta/reconchess-strangefish2)
- VOIMCP selectively ignores observation branching when the value of information is low. Decision-relevant VoI is the operative quantity in POMDP planning as well. — [VOIMCP, arXiv 2604.01434](https://arxiv.org/pdf/2604.01434) (abstract)
- In FoW chess, Obscuro's simple evaluation (material + squares visible to each side) already beat the prior state of the art (55.0%). Visibility is a valid, cheap feature. — [Obscuro, §4.1](https://arxiv.org/html/2506.01242)
- Obscuro reports that "most games are decided" when one side "blunders material" from lack of knowledge of the opponent's position. This is consistent with our S1/S2. — [Obscuro, App. E.7](https://arxiv.org/html/2506.01242)

### Inferences
- **Component I1: threat-weighted staleness map (Darkboard-style, belief-free).** Track, per square, the number of plies since it was last visible. Each turn compute
  `Exposure(move) = Σ over our pieces p (after the move) of value(p) × Σ over squares s from which some still-possible enemy piece type could attack p's square along a line/jump not visible to us of f(age(s))`.
  - Subtract Exposure from the score (or use it as the security term's prior instead of the belief).
  - Belief-free: it only uses which enemy piece types remain and what we currently see. So it avoids S4's miscalibration problem and needs no opponent prediction.
  - Cost: bitboard ray scans, microseconds per move.
  - Expected impact on S1: high. A walk-in is precisely "moved piece lands on a square attacked along a line it and its friends cannot see".
- **FoW-specific geometry.** In FoW you see the squares your pieces can move to. A piece moved to t sees attackers on its own move-lines but not on lines it does not move along (a knight on t does not see the diagonal bishop that attacks t). Exposure should therefore count *unseen attack lines into t by piece type* (diagonals, files/ranks, knight jumps, pawn diagonals), not just "squares not visible".
- **When scouting pays.** By analogy with StrangeFish2 and Gardner, scouting is worth it only where the per-world best move *differs* (the decision is information-sensitive) or where unseen lines bear on our high-value pieces (I1). Generic vision-maximization should stay a small term, per Darkboard's "pieces scatter" warning.
- Cheap decision-relevant VoI (prior notes' suggestion): reuse the per-world score table, group worlds by what a candidate move would reveal, and credit the move by the reduction in across-world disagreement about the *next* best move. Moderate cost, one table pass, already detailed in the prior notes.

### Gaps
- Darkboard's entropy term has no reported ablation. Its contribution to the 1814 Elo is unknown.
- No FoW-chess study isolates information-seeking move bonuses.
- The exact undesirability constants and f_E shape were not given numerically in the thesis.

---

## Q3. Information denial and deception: minimizing the opponent's information, hiding valuable pieces, Bayesian persuasion, and evidence that bluffing matters

### Takeaway
Theory says hiding has value exactly when your private information is worth more unrevealed:
- Aumann–Maschler: the informed player's value is the concavification of the non-revealing value.
- Kamenica–Gentzkow: the persuader concavifies over posteriors.
- Least-inferable-policy work turns "leak little" into an explicit, optimizable cost.

Empirically, Obscuro (FoW chess) wins material through bluffs that work *because the opponent cannot know where our pieces are*. Its documented examples are uncertainty-exploiting captures and tactics, not predictions of specific opponent mistakes. DeepNash shows the same in Stratego (prior notes). For us, the cheap translation is a symmetric visibility term: penalize our valuable pieces being visible to the opponent (estimated over our sampled worlds), and value attacks that come from squares the opponent cannot see. Full belief-manipulation (persuasion) needs an opponent-belief tracker and is expensive.

### Cited Findings

**Theory of concealment and information design**
- Aumann–Maschler: in zero-sum repeated games with incomplete information on one side, the value at prior p is "the concavification of the value function of the non-revealing game at p." The informed player's ability to choose what to reveal is worth exactly the gap between the non-revealing value and its concave envelope. — [arXiv 2512.01581 (statement of A–M result)](https://arxiv.org/pdf/2512.01581); [Renault survey](https://publications.ut-capitole.fr/id/eprint/3139/1/rgincoinfo.pdf)
- Extensions note the informed player "may elect not to reveal any information at that stage" as one of its two uses of information. — [Markov-chain game with incomplete information, arXiv 1210.7221](https://arxiv.org/pdf/1210.7221) (search summary)
- Bayesian persuasion (Kamenica & Gentzkow, AER 2011): a sender commits to a signal structure. The optimal signal "concavifies the objective function in the space of posterior beliefs," and Bayes plausibility (posteriors average to the prior) is the only constraint. — [Kamenica & Gentzkow](https://web.stanford.edu/~gentzkow/research/BayesianPersuasion.pdf); [Dworczak & Kolotilin, arXiv 1910.11392](https://arxiv.org/html/1910.11392v3)
- Costly persuasion with cost proportional to expected entropy reduction keeps the concavification logic. — [Gentzkow & Kamenica, "Costly Persuasion" (AEA 2014)](https://aeaweb.org/conference/2014/retrieve.php?pdfid=417) (search summary)

**Least-inferable / opacity planning (operational "leak little")**
- Karabag, Ornik & Topcu, "Least inferable policies for MDPs." The agent completes a task while minimizing an observer's ability to infer its policy. Leakage per transition is "transition information", based on Fisher information (reciprocal of the trace of the inverse FIM). They minimize total expected leakage under a reachability constraint via convex optimization. The agent "must provide as few informative observations as possible to the observer while completing its task." — [arXiv 1809.06482](https://arxiv.org/pdf/1809.06482)
- Hibbard et al. minimize an adversary's confidence in the agent's task specification. Opacity work uses conditional entropy of a secret given the observer's partial observations as the leakage measure and optimizes it with policy gradients. — [arXiv 1911.09889](https://arxiv.org/pdf/1911.09889); [arXiv 2511.02704](https://arxiv.org/pdf/2511.02704)

**Game evidence that bluffing and hiding win material (FoW chess)**
- Obscuro early-game bluff (Fig. 7B): White plays Bxd6 against a pawn defended by the queen because "Black does not know the location of the white queen (for example, it could be on d1 instead)," so Black "cannot recapture without risking losing the queen." — [Obscuro, App. E.4](https://arxiv.org/html/2506.01242)
- Obscuro risky queen maneuver (Fig. 7C): down a minor piece, it runs Qg8–g1–a1–a7–a8 to hunt the king. The authors say it "heavily exploits the opponent's imperfect information," and if Black knew, "Black could easily either defend the attack or launch a counterattack." — [Obscuro, App. E.5](https://arxiv.org/html/2506.01242)
- Obscuro probabilistic tactic (Fig. 7D): after 1.Rxe6! Kxe6, "mixing evenly between 2.Bc4+ and 2.Bh3+ wins on the spot with 50% probability." The authors state this guarantee holds against any player. — [Obscuro, App. E.5](https://arxiv.org/html/2506.01242)
- Obscuro's FoW figures mark squares the opponent knows are occupied "but not by which piece." Partial information about *piece identity* is a distinct, exploitable layer. — [Obscuro, App. E.1](https://arxiv.org/html/2506.01242)
- StrangeFish2 rewards only "sneaky" (non-capturing) aggressive moves, and the RBC organizers hypothesize benefit from pieces placed where they "enable attacks if temporarily unseen." DeepNash declined material to protect a piece's identity. (Details in prior notes §3.) — [StrangeFish2](https://github.com/ginoperrotta/reconchess-strangefish2); [Gardner et al.](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf); [DeepNash](https://arxiv.org/pdf/2206.15378)
- Kriegspiel umpire messages (captures announced with square, checks announced with direction) leak information by rule. Notification rules set how much stealth is worth. — [Favini thesis, App. on PGN umpire codes](https://amsdottorato.unibo.it/id/eprint/2403/1/favini_gianpiero_tesi.pdf); [Penumbra paper](https://www.arxiv.org/pdf/2110.01810)

### Inferences
- **Why this is not "predicting the opponent".** The Obscuro bluffs are justified by the opponent's *information set* (what any opponent could know), not by a model of a particular opponent's tendencies. The Bxd6 bluff is good because recapturing is bad *on average over the opponent's uncertainty about our queen*. That is a property of the game state, consistent with the user's constraint.
- **Component D1: own-exposure term (cheap, mirror of I1).** For each sampled world w, compute the set of our pieces visible to the opponent (on squares the opponent's pieces in w can move to). Penalize Σ_w Σ_visible value(p)·c, possibly only for Q/R/K. This is the "keep valuable pieces on squares the opponent cannot see" heuristic, and it also directly reduces S2: unseen pieces cannot be deliberately targeted, only stumbled upon.
  - Cost: one attack-set computation per world, already done for the security penalty.
  - Risk: Darkboard's "scatter" lesson applies in reverse. Too much hiding means passive play. Keep the weight small and test.
- **Component D2: unseen-attacker credit (offensive mirror).** Credit moves that create attacks on enemy material from squares the enemy cannot see in most worlds, provided the move is not a capture that reveals the attacker (StrangeFish2's `require_sneak`). The bot already snipes at top-team rate, so this is low priority. Its main value is consistency with D1, so the bot does not prefer visible attackers.
- **Bayesian persuasion as a bot component is expensive.** Choosing moves to shape the opponent's posterior needs a model of the opponent's belief about *our* pieces: a second belief tracker over our own piece configurations as the opponent sees them. Obscuro does this inside KLUSS. A cheap, belief-free proxy: prefer moves after which *more of our own possible configurations remain consistent with what the opponent saw*. This is "least inferable" in the Karabag sense, implementable as "do not move pieces through opponent-visible squares unnecessarily" and "prefer quiet moves over captures when equal" (captures reveal the capturer's square).
- **Concavification intuition for move choice.** Hiding is most valuable when our private information (for example where the queen is) changes the opponent's best response a lot. Shielding the queen's location matters most when it is near the opponent's king or near its own hanging pieces. D1 weights should therefore scale with piece value *and* proximity to action, not uniformly.

### Gaps
- No FoW/Kriegspiel/RBC ablation of an explicit "own-visibility" or least-inferable term.
- No study quantifying how often Obscuro's wins come from bluffs vs straightforward tactics. The authors give examples, not frequencies.
- Least-inferable-policy and opacity methods are tested only on small MDPs/gridworlds (abstract level). No game application found.

---

## Q4. Mixed strategies and unpredictability: when randomization provably helps, and practical bot schemes

### Takeaway
Randomization helps against an opponent that can learn or adapt to your policy, and in specific tactical spots where mixing guarantees a probabilistic win against *any* opponent (Obscuro's 50% fork example). Against a fixed opponent, a pure best response suffices (prior notes). Practical schemes all *restrict* mixing to a vetted set:
- Obscuro mixes among ≤3 stable actions and only when safe.
- DeepNash thresholds at 3%.
- QRE/softmax gives a principled temperature.

For our bot the issue is the opposite of under-randomization: S5 says the bot already randomizes ~50% of the time, but through *noise*, not deliberate choice. Mixing should happen only among moves that pass a robustness filter and are within a noise margin.

### Cited Findings
- Obscuro: a strong agent "must at least somewhat play a mixed strategy," because otherwise "an adversary who knows the strategy… can easily exploit that knowledge." — [Obscuro, §2](https://arxiv.org/html/2506.01242)
- Obscuro opening mixing: after 1.c4 d5, White mixes 2.Qa4 "with low probability" and 2.Nc3 "with high probability," which wins "almost a full pawn (in expectation)." First-move frequencies as White: d4 66.4%, c4 29.6%, e4 1.9%, Nc3 1.4%, Nf3 0.2%. As Black: Nc6 32.5%, c6 25.1%, e6 20.7%, Nf6 15.9%, c5 4.8%, d5 0.9%. — [Obscuro, App. E.2–E.3, Table 1](https://arxiv.org/html/2506.01242)
- Obscuro's restrictions: sample from the top m ≤ 3 actions; m > 1 only if the strategy is safe; only actions that stayed in the support "for every iteration" in the second half of search ("stable"), explicitly to stop "transient fluctuations in the strategy" from choosing the move. Turning purification off cost 70.2% head-to-head. — [Obscuro, §3.5, App. C.8, §4.1](https://arxiv.org/html/2506.01242)
- Quantal response equilibrium (McKelvey & Palfrey 1995): logit choice probabilities ∝ exp(λ·payoff). As λ→∞ play approaches Nash. A QRE is a fixed point of quantal response functions. — [Wikipedia: QRE](https://en.wikipedia.org/wiki/Quantal_response_equilibrium); [Goeree–Holt–Palfrey QRE primer](https://www.its.caltech.edu/~trp/QRE%20Primer.pdf)
- DeepNash thresholding (ε=0.03) and discretization remove tiny-probability moves "without making the policy… too deterministic, which would make it exploitable." (Prior notes.) — [DeepNash](https://arxiv.org/pdf/2206.15378)

### Inferences
- **Component M1: robust-set softmax.** (1) Compute the robust score (R1/CVaR plus I1/D1 terms). (2) Keep only moves within margin δ of the best robust score, where δ ≈ the across-sample standard error of the score difference (see Q5). (3) Sample from that set with logit temperature T (or uniformly among the top 2–3, Obscuro-style).
  - Gate (3) on the R2 "safe" condition: deterministic when there is no surplus, mixing when there is.
  - Cost: negligible.
  - Expected impact: small Elo change against fixed bots, modest protection against learning opponents and humans. Its main value is turning S5's uncontrolled noise into controlled mixing among vetted moves.
- **Component M2: opening mixing.** A small randomized opening table (2–3 sound choices per early position) costs nothing and removes the "known pure strategy collapses FoW to chess" exposure Obscuro describes. Obscuro's own frequencies show strong agents spread across multiple first moves. This is an existence proof of mixing, not a book to imitate.
- **Probabilistic tactics are a real, non-predictive gain.** When two forcing moves each win in a disjoint subset of the opponent's possible defensive setups, mixing between them guarantees ≥50% against any opponent (Obscuro Fig. 7D). A PIMC bot already finds these in per-world scores, but deterministic tie-breaking can make it always pick the same one. M1 handles this.

### Gaps
- No controlled study shows a deterministic chess-variant bot being exploited through determinism alone (also noted in the prior notes).
- No source gives a recommended softmax temperature for game bots in centipawn units.

---

## Q5. Variance and noise in sampled-world decisions: ensembles/bagging, consistency, commitment and plan stability in determinized search

### Takeaway
Our S5 symptom (about 50% move flips on replay) is predicted by decision theory. Taking the argmax of noisy estimates (the optimizer's curse) systematically picks moves whose estimate is inflated by sampling luck. In a hidden-threat setting, the lucky draw is often the one whose sampled worlds happened to omit the attacker, which links S5 directly to S1.

Remedies with evidence:
- Evaluate all candidates on the *same* sampled worlds (common random numbers).
- Shrink or penalize estimates by their uncertainty (Bayesian skepticism, lower-confidence-bound selection).
- Restrict the final choice to moves stable across halves or iterations of search (Obscuro's "stable" set).
- Deviate from the previous plan only beyond a noise margin (SPARTA; plan-repair stability).

Favini explicitly observed the Kriegspiel failure mode: without enough simulations to find a "stable maximum," MC search "will either rush a very dangerous plan or just choose to minimize the risk by moving the same piece back and forth."

### Cited Findings
- **Optimizer's curse.** "if we take these value estimates at face value and select accordingly, we should expect the value of the chosen alternative to be less than its estimate, even if the value estimates are unbiased." The disappointment comes from the selection step itself. The proposed cure is Bayesian modeling of value estimates as "disciplined skepticism." A 2007 correction says the true disappointment is "substantially larger and decreases more slowly" than the original figures. — [Smith & Winkler, Management Science 2006](https://pubsonline.informs.org/doi/10.1287/mnsc.1050.0451); [correction note](https://jimsmith.host.dartmouth.edu/wp-content/uploads/2022/04/pds_correction.pdf)
- **Common random numbers (CRN).** CRN is "a popular and useful variance reduction technique which applies when we are comparing two or more alternative configurations." Nelson & Matejcik (1995) exploit CRN to "reduce the sample size required to attain a fixed precision" in selecting the best alternative. If observations across alternatives are positively correlated, CRN is more efficient. — [Wikipedia: Variance reduction](https://en.wikipedia.org/wiki/Variance_reduction); [Nelson & Matejcik 1995](https://ideas.repec.org/a/inm/ormnsc/v41y1995i12p1935-1945.html); [Sequential Bayesian R&S with CRN, arXiv 1410.6782](https://arxiv.org/pdf/1410.6782)
- **Kriegspiel noise and progress.** "many states have similar values and a program failing to find a good long-term plan will either rush a very dangerous plan or just choose to minimize the risk by moving the same piece back and forth. When a Monte Carlo method does not perform enough simulations to find a stable maximum, it can do either." Short playouts (k=1) won at 1 s/move because more simulations meant "reducing the number of tactical blunders." Longer playouts only pulled ahead at 4–8 s/move. — [Favini thesis, §5.6–5.9](https://amsdottorato.unibo.it/id/eprint/2403/1/favini_gianpiero_tesi.pdf)
- **Obscuro stability mechanisms.**
  - Mixing restricted to actions continuously in the support during the second half of iterations, to suppress "transient fluctuations."
  - New infosets initialized to Stockfish's best child to avoid sudden value "instability."
  - It plays the last iterate, partly because the randomized stopping time effectively mixes among recent strategies.
  
  — [Obscuro, App. C.5, C.7, C.8](https://arxiv.org/html/2506.01242)
- **Deviation threshold.** SPARTA deviates from the blueprint only when the gain exceeds 0.05, which "improves the total score even for a large number of rollouts." (Prior notes.) — [SPARTA](https://arxiv.org/pdf/1912.02318)
- **Plan stability.** Fox, Gerevini, Long & Serina (ICAPS 2006) compare replanning from scratch with repairing the existing plan after changes. Plan repair "achieves more stability than replanning and can produce repaired plans more efficiently." — [Fox et al., "Plan stability: replanning versus plan repair"](https://pureportal.strath.ac.uk/en/publications/plan-stability-replanning-versus-plan-repair/) (abstract)
- **Ensembles.** Visit-weighted root averaging was the most robust UCT ensemble combiner. Voting never significantly beat it. With fixed total simulations, 20–100 determinizations were optimal in Magic/Dou Di Zhu. (Prior notes.) — [Fern & Lewis 2011](https://web.engr.oregonstate.edu/~afern/papers/icaps11_uct.pdf)
- **Strategy fusion** (different per-world decisions within one information set) is the structural source of determinized inconsistency. ISMCTS-style information-set trees are the standard remedy. Re-determinization in Hanabi partially addresses opponent-side leakage. — [Re-determinizing ISMCTS, arXiv 1902.06075](https://arxiv.org/pdf/1902.06075)

### Inferences
- **The S5↔S1 link.** If each decision uses N independently sampled worlds and the hidden attacker is present in a fraction q of plausible worlds, a sample with fewer attacker-worlds than expected makes the dangerous move look best. Argmax then preferentially selects those draws: the optimizer's curse acting on exactly the security-relevant dimension. Reducing decision noise should reduce walk-ins even without changing the penalty. This predicts the replay test: walk-in rate should fall as the flip rate falls.
- **Component N1: common worlds.** Score every candidate move on the identical world set, and with the same opponent-reply search depth per world, so comparisons are paired. The decision then depends on per-world *differences*, which have much lower variance than the separate means. Cost: zero if the architecture already loops worlds outside moves. Check whether the current sampler resamples per candidate or per search iteration.
- **Component N2: lower-confidence-bound selection (skepticism).** Choose argmax of mean_w(score) − c·SE_w(score) over the paired per-world scores, c≈0.5–1. This simultaneously:
  - (a) corrects the optimizer's curse;
  - (b) penalizes moves whose value is world-dependent, i.e. moves that are great unless the hidden attacker exists. This is a principled, belief-light version of the security penalty;
  - (c) reduces flip rate.
  
  Cost: one variance computation. Expected impact: high on S5, moderate on S1. Tune c by the replay flip rate and walk-in rate, then confirm in games.
- **Component N3: split-half stability filter (Obscuro "stable set" for PIMC).** Split the world sample (or the time budget) into two halves, rank moves in each, and only consider moves in the top-k of both halves. Pick by the full-sample robust score among them. Moves that only win in one half are noise. Cost: none extra (same evaluations, re-aggregated). It also gives a direct per-move noise estimate for δ in M1.
- **Component N4: plan hysteresis / commitment.** Store last turn's principal variation. If the PV's continuation move is still legal and its robust score is within δ of the best, play it ("plan repair", in the spirit of Fox et al. and SPARTA). This prevents flip-flopping between half-executed plans, which Favini's "back and forth" observation describes, and preserves coherent multi-move defensive setups. Guard: drop the commitment immediately when new observations (captures, newly seen pieces) change the per-world best reply. Cost: negligible.
- **Spend time where noise matters.** With 4–5 s/move on 2 cores, allocate extra samples to positions where N3 shows disagreement or the LCB gap between the top two moves is below δ. Quick-move positions where the top move is stable across halves. Favini's 1 s vs 4–8 s result and Obscuro's diminishing per-doubling returns (56.4%→52.3%) suggest the marginal sample is worth most in contested positions.
- **Evaluation protocol caution.** The security penalty was neutral over 50 self-play games. At roughly ±7% standard error on score for 50 games, a halving of walk-ins could easily be masked. The replay-position metrics (walk-in rate, flip rate) are lower-variance signals and should gate changes, with games as the final check. This is an inference from basic sampling statistics, not from a cited source.

### Gaps
- No primary source measures move-flip rates or tests LCB/shrinkage selection in a determinized game bot.
- No game-AI study on plan hysteresis/commitment in determinized search was found. The Fox et al. evidence is from classical planning (abstract only).
- No source quantifies how much CRN reduces decision variance in PIMC specifically. The CRN evidence comes from simulation-optimization literature.
