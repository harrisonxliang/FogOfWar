# MIT 6.7980 (Fall 2026) course content and how each topic maps onto a Fog-of-War chess bot

Scope note: earlier project notes already cover Obscuro/KLUSS/one-sided GT-CFR, ReBeL/Student of Games/PBS, Libratus/Pluribus subgame solving, DeepNash/R-NaD, PIMC failure modes and fixes, opponent-likelihood weighting, information gathering and hiding, and RBC/Kriegspiel bots (see `research_notes/Imperfect information game bot strategies/*.md` and `reports/Imperfect information game bot strategies.md`). This file does not repeat them. It inventories what 6.7980 itself teaches and maps each topic to a FoW component, pointing back to the earlier notes where the two overlap.

Method: I downloaded the course index, all 16 posted slide decks, 12 lecture-note PDFs, the syllabus, and the FoW site's JavaScript bundles, then extracted the text locally. The FoW pages (`/fow/`, `/fow/?tab=rules`) are a client-side React app. Their rules text and starter-kit guide live in the bundles `fow/assets/main-By_mfwSY.js` and `fow/assets/starter-guide-content-DTCMv2dG.js`, and all quotes below come from there. I checked a few of the papers the course cites with web searches.

---

## Q1. What is the lecture schedule, and which topics and readings does it cover?

### Takeaway
The course has 20 content lectures in four parts (Foundations, Information/Communication/Alignment, Advanced learning, Complexity), plus 6 supplementary notes and four project-presentation days (Dec 1, 3, 8, 10). There are no problem sets. Grading is 50% project, 30% improving the shared notes on GitHub, and 20% attendance. The material that bears most on FoW is regret minimization and CFR (L04–L08), bandit importance sampling (L06), deep multiagent RL with decision-time planning (L09, which presents Ataraxos and update-equivalent search), team games and the TB-DAG (L12), calibration (L15), kernelized and double-oracle methods for large games (L16), and the refinement notes on sequential irrationality (S5).

### Cited Findings
**Course frame**
- Course description: "multiagent systems through game theory, optimization, and learning theory… Nash equilibria, regret minimization, learning dynamics, and extensive-form games… multiagent deep reinforcement learning; information and mechanism design; team games and hidden-role games; alignment; high-dimensional and kernelized learning; nonconvex games; calibration; and the complexity of finding equilibria." Instructors are Constantinos Daskalakis and Gabriele Farina; Brian Hu Zhang is listed as other staff. — [6.7980 index](https://www.mit.edu/~6.7980/index.html)
- Grading is attendance and participation 20%, improving the material 30%, project 50%. "There are no assigned homework sets." Lecture notes are written in Typst and kept in a public GitHub repo. — [index](https://www.mit.edu/~6.7980/index.html); [repo](https://github.com/gabrfarina/MIT-6.7980-Topics-in-Multiagent-Learning)
- The course states its goals as "the ability to implement learning dynamics to progressively refine strategies, including in imperfect-information domains" and "today learning techniques are typically the fastest way to compute high-quality solutions for large strategic interactions." — [L00 slides](https://www.mit.edu/~6.7980/slides/L00_course_intro.pdf)

**Schedule (date, title, content, and what the slides cite)**
| # | Date | Topic | Content / cited works |
|---|---|---|---|
| 00 | Sep 10 | Course overview | Motivation slides cite Daskalakis–Skoulakis–Zampetakis STOC'21 (constrained min-max complexity), Calvano et al. AER'20 (algorithmic collusion), Athalye et al. ICML'18, Lee et al. 2017. Also describes the FoW project (see Q2). [L00](https://www.mit.edu/~6.7980/slides/L00_course_intro.pdf) |
| 01 | Sep 15 | The Nash equilibrium | Nash existence via fixed points (Nash 1950, Brouwer 1910). [notes](https://www.mit.edu/~6.7980/nfgs_nash.html) |
| 02 | Sep 17 | Brouwer and Sperner | Combinatorial existence proofs. [notes](https://www.mit.edu/~6.7980/brouwer.html) |
| 03 | Sep 22 | Properties of Nash | von Neumann minimax theorem; zero-sum games solved by LP in polynomial time; correlated and coarse correlated equilibria; irrational equilibria in 3-player games (Nau–Canovas–Hansen'04); PPAD preview (Daskalakis–Goldberg–Papadimitriou'06). [notes](https://www.mit.edu/~6.7980/correlated.html), [slides](https://www.mit.edu/~6.7980/slides/L03_nash_properties.pdf) |
| 04 | Sep 24 | Learning in games: foundations | Regret, hindsight rationality, Φ-regret; no-regret implies minimax constructively; external regret leads to CCE; in zero-sum games averages, not last iterates, converge. [notes](https://www.mit.edu/~6.7980/learning_intro.html), [slides](https://www.mit.edu/~6.7980/slides/L04_learning_in_games.html) |
| 05 | Sep 29 | Learning algorithms | FTL (fictitious play, Robinson 1951), regret matching ("Poker breakthroughs used variants of this"), MWU, OGD, FTRL/OMD, optimism (Syrgkanis et al. 2015; Daskalakis–Fishelson–Golowich 2021; Farina et al. 2022), last-iterate limits of OMWU (Cai et al. 2024). [slides](https://www.mit.edu/~6.7980/slides/L05_learning_in_games.html) |
| 06 | Oct 1 | Bandit feedback | Importance-sampling utility estimator, Exp3. [notes](https://www.mit.edu/~6.7980/bandit.html), [slides](https://www.mit.edu/~6.7980/slides/L06_bandit.pdf) |
| 07 | Oct 6 | Modeling extensive-form games | Perfect and imperfect information, perfect recall, Kuhn's theorem, sequence form, tree-form decision processes. [notes](https://www.mit.edu/~6.7980/efg_intro.html), [slides](https://www.mit.edu/~6.7980/slides/L07_efgs.pdf) |
| 08 | Oct 8 | Learning in EFGs | Counterfactual utilities, CFR, CFR+ (RM+, alternation, linear averaging), pruning and warm-start (Brown & Sandholm ICML'17, AAAI'16). [notes](https://www.mit.edu/~6.7980/learning_efg.html), [slides](https://www.mit.edu/~6.7980/slides/L08_efgs_learning.pdf) |
| 09 | Oct 15 | Multiagent deep RL | NFSP (Heinrich & Silver 2016), PSRO (Lanctot et al. 2017), Deep CFR (Brown et al. 2019), self-play policy gradient (Srinivasan et al. 2018), PŁ convergence (Kalogiannis & Farina NeurIPS'25), MMD (Sokota et al. 2023), Rudolph et al. ICLR'26, update-equivalent DTP (Sokota et al. ICLR'24), DeepNash (Perolat et al. Science'22), **Ataraxos** (Sokota et al. Nature 2026), VRPO (Fan & Farina 2026). [slides](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html) |
| 10 | Oct 20 | Taking stock (project ideas) | "Not yet posted." [index](https://www.mit.edu/~6.7980/index.html) |
| 11 | Oct 22 | Information and mechanism design | Stackelberg, optimal CE, Myerson auctions, Bayesian persuasion (Kamenica–Gentzkow), communication equilibria in EFGs (B. H. Zhang). [slides](https://www.mit.edu/~6.7980/slides/L11_mechanism_design.pdf) |
| 12 | Oct 27 | Team and hidden-role games | TME vs TMECor, Δ2P-completeness, Team PSRO (McAleer et al. NeurIPS'23), Team Belief DAG (Zhang–Farina–Sandholm ICML'23), hidden-role equilibria (Carminati et al. EC'24). [slides](https://www.mit.edu/~6.7980/slides/L12_team_games.pdf) |
| 13–14 | Oct 29 / Nov 3 (the index lists swapped dates) | Alignment I & II | Human–AI agreement protocols, conversation calibration (N. Collina), emergent alignment from competing misaligned AIs, safe delegated authorization. [L13](https://www.mit.edu/~6.7980/slides/L13_alignment_I.pdf), [L14](https://www.mit.edu/~6.7980/slides/L14_alignment_II.pdf) |
| 15 | Nov 5 | Forecasting and calibration | ECE, multicalibration, Foster & Vohra 1998, Gordon–Greenwald–Marks 2008: two routes to Φ-regret (fixed points vs calibrated forecasts), Farina & Perdomo 2026. [slides](https://www.mit.edu/~6.7980/slides/L15_calibration_gordon.html) |
| 16 | Nov 10 | High-dimensional games | Combinatorial games, vertex MWU, kernelized MWU (Farina–Lee–Luo–Kroer'22); infinite games, "guess the larger number" (Hanneke–Livni–Moran'21, Daskalakis–Golowich'22), double-oracle style subgame growth. [notes](https://www.mit.edu/~6.7980/kernelized.html), [slides](https://www.mit.edu/~6.7980/slides/L16_large_games.pdf) |
| 17 | Nov 12 | Nonconvex games | Local equilibrium concepts. [slides](https://www.mit.edu/~6.7980/slides/L17_nonconvex_games.pdf) |
| 18–19 | Nov 17, 19 | TFNP/PPAD; PPAD-hardness of Nash | [notes](https://www.mit.edu/~6.7980/tfnp.html), [notes](https://www.mit.edu/~6.7980/ppad_completeness.html) |
| 20–23 | Dec 1, 3, 8, 10 | Project presentations | [index](https://www.mit.edu/~6.7980/index.html) |

**Supplementary notes:** S1 centralized Nash algorithms (after L02); S2 "A second look at the minimax theorem" (after L03); S3 Φ-regret minimization (after L04); S4 learning algorithms II (after L05); S5 sequential irrationality and perfect equilibria (after L08); S6 Markov (stochastic) games (after L08). — [index](https://www.mit.edu/~6.7980/index.html)

**Key content details used in the mappings**
- L07: "General principle: you need to think about what the opponents don't know about you and leverage that to your advantage. Sometimes that means bluffing, to not reveal private information." — [L07 slides](https://www.mit.edu/~6.7980/slides/L07_efgs.pdf)
- L08: CFR runs a local regret minimizer at each decision point, fed counterfactual utilities computed in a single bottom-up pass. Its regret is bounded by the sum of positive local regrets. CFR+ uses RM+, alternation, and weights the average by t. CFR converges at a 1/√T rate and is "easier to parallelize, warm-start." — [L08 slides](https://www.mit.edu/~6.7980/slides/L08_efgs_learning.pdf)
- L06: when only the utility of the action actually played is observed, the estimator g̃ = w/y(a)·e_a is unbiased whenever y(a) > 0, and a shifted variant keeps it bounded. Exp3 is MWU applied to these estimates. — [L06 slides](https://www.mit.edu/~6.7980/slides/L06_bandit.pdf)
- L09 splits the field into two directions: "Deepify game theory" (NFSP, PSRO, Deep CFR) and "Game-theorify deep RL" (policy gradient, PPO, MMD). The slides list the downsides of the first: "Learning a strong best response is expensive… Growing and evaluating a policy population costs memory and simulation." — [L09](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html)
- L09 reports that across 7,000 runs on five benchmarks, MMD, PPO and PPG matched or beat the game-theoretic deep RL methods tested. Entropy coefficients of about 0.05–0.2 worked best, against common PPO defaults of 0–0.01. — [L09](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html). The arXiv/web abstract instead says "over 5600 training runs," likely an earlier version. — [Rudolph et al. arXiv 2502.08938](https://arxiv.org/html/2502.08938v3)
- L09, decision-time planning: "Update-Equivalent Search: Instead of using gadgets and subgame solving… spend the DTP budget to estimate higher quality Q-values (starting from the posterior distribution of the state), and then do one last policy gradient step." — [L09](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html). The ICLR'24 paper argues that PBS-based planning "is ineffective in settings with large amounts of non-public information" and introduces mirror-descent and MMD search. In Hanabi this matches or beats public-information search with two orders of magnitude less search time. — [Sokota et al., arXiv 2304.13138](https://arxiv.org/abs/2304.13138v3)
- L09, Ataraxos (Stratego). A belief network encodes the information state and decodes hidden piece types one at a time. It is trained on final-policy self-play with the true hidden types as labels. Planning then works as follows: "Sample plausible hidden boards. Average rollout values for each candidate move." DTP uses 40 plies × 1,000 rollouts in 1.26 s per move on one H100. Results: 15W–1L–4D (85% effective) against Pim Niemeijer, and 38–2 at a World Championship demo. Training took 16 H100s for one week (RL) plus 4 H100s for four days (belief network), roughly 1/500 of DeepNash's cost. The policy is evaluated from an exponential moving average of its parameters. — [L09](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html). Secondary press gives Nature publication on Sept 30, 2026 ("Scalable decision-making for games of imperfect information"); one outlet reports 39–2 for the demo instead of 38–2. — [aiweekly](https://aiweekly.co/alerts/scalable-decision-making-for-games-of-imperfect-information-nature)
- L09, VRPO: GAE adds variance from sampled future actions that persists at a stochastic equilibrium. Q-boosting reduces it, giving more than 15% lower exploitability. — [L09](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html); [Fan & Farina, arXiv 2605.19235](https://arxiv.org/html/2605.19235v1)
- S5: "Nash equilibrium strategies… are completely indifferent to what happens in parts of the game tree that are reached only if a player makes a mistake… sequentially-irrational Nash equilibria might leave value on the table." Trembling-hand refinements fix this by forcing small positive probabilities. — [S5 notes](https://www.mit.edu/~6.7980/perfection.html)
- L12: the TB-DAG builds a single-player decision problem from what is common knowledge to a team. Its size is at most (b+1)^k · poly(N), where k counts last-infosets ("information asymmetry"). It is polynomial for constant k, and improving on 2^{O(k)} is ruled out under FPT ≠ W[1]. — [L12](https://www.mit.edu/~6.7980/slides/L12_team_games.pdf); [Zhang–Farina–Sandholm ICML'23](https://proceedings.mlr.press/v202/zhang23j.html)
- L12: team games are equivalent to two-player zero-sum games of imperfect recall: "Kuhn's theorem does not apply! (mixed ≠ behavioral for imperfect-recall games)." — [L12](https://www.mit.edu/~6.7980/slides/L12_team_games.pdf)
- L15: Foster & Vohra show that "using past outcomes and private randomization, a forecaster can make its long-run calibration error arbitrarily small on every outcome sequence". Multicalibration generalizes ECE to tests that depend on context. "Multicalibration has a flavor similar to Φ-regret minimization." — [L15](https://www.mit.edu/~6.7980/slides/L15_calibration_gordon.html)
- L16: vertex MWU over the 0/1 vertices of a polytope (for example sequence-form strategies) can be simulated with d+1 kernel evaluations per iteration, independent of the number of vertices. A separate part covers infinite zero-sum games, where each iteration solves the minimax equilibrium of a growing finite subgame (A_t, B_t) to reach an ε-equilibrium of the full game. — [L16](https://www.mit.edu/~6.7980/slides/L16_large_games.pdf)
- S6 introduces Markov games as "the mathematical model underlying multi-agent reinforcement learning" (Shapley 1953), with stationary Markov equilibria and contraction arguments. — [S6 notes](https://www.mit.edu/~6.7980/stochastic_games.html)

### Inferences
- The course is centered on learning dynamics: regret minimization as the engine, equilibrium as the target, decision-time planning as the scaling trick. For FoW, the closest lecture is L09: its Ataraxos pipeline (belief net → sampled boards → per-move rollout values → regularized policy update) has nearly the same shape as our current bot (C++ tracker plus belief net → ~8 sampled worlds → Stockfish → argmax). The main difference is that Ataraxos refines a **regularized policy** over many samples, where we take an **argmax over a mean** of few samples.
- Lectures 11, 13, 14, 17, 18 and 19 are mostly theory or application areas (economics, alignment, complexity) with weak direct links to FoW. They are useful only as framing in a presentation.

### Gaps
- L10 "Taking stock (project ideas)" slides were not posted, so any FoW-specific suggestions given in that lecture are unknown.
- L17 (nonconvex games) PDF text could not be extracted (image-only, 89 characters), so its content beyond the index blurb is unverified.
- The course does not assign a reading list. Papers are cited on slides, so "assigned readings" here means "papers cited in lecture."
- I did not read the Ataraxos Nature paper directly; its figures come from the L09 slides (primary course material) and secondary press.

---

## Q2. What do the FoW project pages say about rules, constraints and suggested approaches?

### Takeaway
FoW is played to king capture with no check rule. You see your own pieces plus every square your pieces could move to (pseudo-legal), and the opponent's move is never announced. Games run 180+2 on 2 physical cores / 4 hardware threads, with 4 GiB, a 15 s untimed init and no network. The bot process is **paused during the opponent's turn**, so it cannot ponder. Rating is Elo with K=8 against similar-Elo opponents, playing both colors. In lecture 0 the staff asked for a variety of approaches and stated that one can get superhuman "without requiring end-to-end deep RL (…no GPUs are required to be strong)." They also stressed "price secrets (eg bluffing) and information gathering."

### Cited Findings
**Rules (Rules tab)**
- "The goal of the game is to capture the opposing king. There is no check or checkmate restriction… If your move leaves your king capturable, you lose immediately… there is no check announcement; your king may be under attack by a piece you cannot see." — [FoW rules](https://www.mit.edu/~6.7980/fow/?tab=rules)
- Castling is allowed out of, through, or into attack; castling into attack loses. Rights are lost if the king or rook ever moved, even if it later returned. — [FoW rules](https://www.mit.edu/~6.7980/fow/?tab=rules)
- Visibility: "You see your own pieces and the destinations of their legal moves, including moves that would expose your king. All other squares are hidden." A pawn reveals the square ahead only when it is empty, so a piece blocking a pawn stays hidden: "You can infer that something blocks the pawn, but not which piece it is." — [FoW rules](https://www.mit.edu/~6.7980/fow/?tab=rules)
- "Both players receive an observation before every ply… including before the opponent moves. The opponent's last move is not announced: a piece that leaves your view may still be on the board. An observation doesn't say whether you can still castle or capture en passant, so your bot must track this itself." — [FoW rules](https://www.mit.edu/~6.7980/fow/?tab=rules)
- Draws: threefold repetition (counting the full position, side to move, castling and e.p.), the 100-ply rule, and a 1,000-ply cap, all automatic. There is **no** insufficient-material draw and **no** stalemate draw: a player with no legal move loses. Moving a king next to the enemy king loses. — [FoW rules](https://www.mit.edu/~6.7980/fow/?tab=rules)

**Protocol, resources, arena (starter guide on the FoW site)**
- Protocol: `fow` / `w 180 2`, then print `ready` within **15 seconds**; initialization is outside the game clock. Each ply brings a 64-char observation (`-` visible empty, `?` unseen). Only the mover then gets a clock line and replies `move e2e4`. Any other stdout line forfeits. The bot gets no final observation at game end. — [FoW site, starter guide](https://www.mit.edu/~6.7980/fow/)
- "Games use **180 seconds + 2 seconds per move**. Your bot's entire process, including child processes and threads, is paused after `ready` and after each move… It cannot compute during the opponent's turn." — [starter guide](https://www.mit.edu/~6.7980/fow/)
- Sandbox (gVisor): 2 physical cores / 4 hardware threads; 4 GiB per bot; 64 processes; 768 MiB writable workspace and 128 MiB /tmp, both in RAM and counted toward memory; 5-minute build; network unavailable. "No changes to memory or files survive into the next game." Libraries default to one thread and "four hardware threads still share two physical cores." No GPUs. — [starter guide](https://www.mit.edu/~6.7980/fow/)
- Runtime: Python 3.14.8, NumPy 2.3.5, python-chess 1.999, PyTorch 2.10 CPU, JAX 0.11.2 CPU, ONNX Runtime 1.24.2 (Python plus native C/C++ SDK at /opt/onnxruntime), g++ 12.2 (C++20), rustc 1.85.1. — [starter guide](https://www.mit.edu/~6.7980/fow/)
- Submission: ZIP the bot folder with `run.sh` at its root (and optionally `build.sh`). Limits are 128 MiB compressed, 512 MiB expanded, 10,000 entries; no symlinks; 30 s between uploads; at most two pending builds. Validation plays one game per color against the baseline at 180+2; timeouts and OOM produce warnings, but crashes, illegal moves and protocol errors fail. — [starter guide](https://www.mit.edu/~6.7980/fow/)
- Elo: teams start at 1500, K=8, one shared rating across all versions; the reference `baseline.py` stays at 1000. "Matchmaking chooses the first team uniformly at random, then favors opponents with similar Elo. Each pair plays both colors." Matches run until the competition deadline. — [starter guide](https://www.mit.edu/~6.7980/fow/)
- Baselines and starters: the Python starter samples uniformly over legal moves; `baseline.py` "prefers captures and omits en passant inference." The neural starter "demonstrates a feedforward policy, a recurrent policy and one-ply value search," exporting to ONNX for fast startup. — [starter guide](https://www.mit.edu/~6.7980/fow/)

**Suggested approaches (lecture 0)**
- "Important to price secrets (eg bluffing) and information gathering." — [L00 slide 31](https://www.mit.edu/~6.7980/slides/L00_course_intro.pdf)
- "We are curious to see a variety of approaches: Pure test-time computation on a superhuman poker value net; End-to-end reinforcement learning; Heuristics; Develop a new diffusion-based decision-time planning; Bayesian modeling of beliefs; Extreme performance engineering. We know for a fact one can get superhuman without requiring end-to-end deep RL (this also means no GPUs are required to be strong). Should be done in teams. LLMs welcome." — [L00 slide 32](https://www.mit.edu/~6.7980/slides/L00_course_intro.pdf)
- The syllabus says the project should "Explore how it uses observations, reasons about uncertainty, and chooses strategic actions," and that grading is "robust": "depth of your understanding, the quality and substance of your work, and how clearly you explain your results." — [index](https://www.mit.edu/~6.7980/index.html)

### Inferences
- "Superhuman without end-to-end deep RL" most plausibly refers to Obscuro (Zhang & Sandholm, covered in prior notes). Brian Hu Zhang is course staff.
- Because the bot is paused during the opponent's turn, every planning idea must fit in roughly 2 s of increment plus a share of the 180 s bank, on 2 cores. That rules out Ataraxos-scale DTP (1,000 × 40-ply rollouts on an H100) and favors methods that use few evaluations more carefully (double oracle, importance sampling, regularized updates).
- The 15 s untimed init can be used to load larger nets or precompute tables, but nothing persists between games, so there is no cross-game learning about opponents. That lines up with the user's preference against opponent-specific prediction.
- The "diffusion-based decision-time planning" and "poker value net" suggestions read as the staff's hints. A generative belief model (we already have a learned belief over boards) used for DTP is squarely what they asked for.

### Gaps
- The submission or leaderboard deadline date is not stated in the guide text I extracted ("Matches run until the competition deadline").
- Final-presentation requirements specific to FoW (length, what to report) were not found in the posted materials.

---

## Q3. For each course topic: the most direct FoW application, and the main obstacle

### Takeaway
The most actionable topics, given our architecture and its three weaknesses (hidden-attack blunders, noisy decisions from ~8 worlds, material lost to the fog):
1. **L09 update-equivalent DTP / MMD**: replace argmax over a mean with one regularized policy step from a blueprint prior. Targets noise.
2. **L16 / L03 double oracle over (moves × worlds)**: search the full 100k-world set for the world that refutes each candidate, while running Stockfish on only a handful. Targets hidden attacks.
3. **L06 importance-weighted world sampling**: evaluate dangerous worlds first without biasing the expectation. Targets hidden attacks and noise.
4. **L15 multicalibration of the belief model**: calibrate P(enemy piece attacks square s) on subgroups that matter. Targets material loss.
5. **S5 trembling-hand refinement**: exploit opponent errors generically rather than with an opponent model.
6. **L08 CFR+ on a small root subgame**: the course-native route to KLUSS-lite, which overlaps the prior notes.

Full deep RL (PSRO, NFSP, Deep CFR, PPO self-play) is the course's headline scaling method, but it is blocked by compute and the time left.

### Cited Findings and per-topic mapping
(Each entry: what the course teaches → most direct FoW use → main obstacle. Source citations are for the course content; the FoW mapping itself is inference and is repeated in the Inferences list below.)

**T1. Normal-form games, Nash, minimax and LP (L01–L03, S1, S2)**
- Course: in two-player zero-sum games the Nash set is convex and computable in polynomial time by LP, and the minimax theorem holds. — [L03](https://www.mit.edu/~6.7980/slides/L03_nash_properties.pdf), [S2](https://www.mit.edu/~6.7980/eah.html)
- FoW use: at each move, build a small matrix with rows = top-k candidate moves and columns = scenarios (sampled worlds, or worlds × opponent replies). Solve a constrained maximin by LP: a few dozen variables, microseconds in C++. The output is a mixed move, which also randomizes our play (L00's "price secrets").
- Obstacle: pure maximin over worlds is paranoid, because nature, not an adversary, picks the world. The prior PIMC notes already discuss maximin vs mean aggregation. The course-native fix is to let the adversary pick only within a constrained set (see T9).

**T2. Correlated and coarse correlated equilibria, Φ-regret (L03, L04, S3)**
- Course: no-external-regret dynamics converge to CCE; Φ-regret and swap regret give CE. — [L04](https://www.mit.edu/~6.7980/slides/L04_learning_in_games.html), [S3](https://www.mit.edu/~6.7980/phi_regret.html)
- FoW use: mostly conceptual. FoW is two-player zero-sum, and the course states that in zero-sum games the average strategies of no-regret learners approach Nash, so CE and CCE add little beyond Nash here. The useful part is the Φ-regret ↔ calibration link in T12.
- Obstacle: little practical gain in a two-player zero-sum game.

**T3. Regret minimizers: RM, RM+, MWU, FTRL/OMD, optimism (L05, S4)**
- Course: regret matching needs no step size ("Poker breakthroughs used variants of this"); MWU has logarithmic dependence on the number of actions; optimism damps cycling in zero-sum self-play. — [L05](https://www.mit.edu/~6.7980/slides/L05_learning_in_games.html)
- FoW use: the inner solver for any per-move game (T1, T7, T9). RM+ is the default because it needs no tuning. If the scenario matrix is fixed, use LP; use RM+/OMWU when the matrix is built lazily (double oracle) or when a fixed number of iterations is wanted (an anytime solver under the clock).
- Obstacle: none at this scale. The open question is what game to solve, not the solver.

**T4. Bandit feedback and importance sampling (L06)**
- Course: the importance-weighted estimator w/y(a) is unbiased for any full-support proposal; Exp3 = MWU applied to it. — [L06](https://www.mit.edu/~6.7980/slides/L06_bandit.pdf)
- FoW use: (a) **world sampling with a danger-weighted proposal**. Draw worlds from q(w) ∝ p(w)·(1 + c·danger(w)), where danger is a cheap C++ check such as "a hidden enemy piece attacks one of our pieces or a square we are moving to". Evaluate them with Stockfish, then reweight values by p(w)/q(w). This gives an unbiased expected value while spending the ~8 evaluations on the worlds that refute moves; prior strategy #1 ("dangerous ones first") lacked the unbiasedness correction. (b) Treat each (move, world) Stockfish call as a bandit pull with successive-halving over candidates, spending more pulls on close moves.
- Obstacle: weights blow up when q ≪ p. The course's shifted estimator is one remedy, and self-normalized weights are another (that one is my inference, not taught in L06). Danger scoring must be cheap enough to run on thousands of worlds.

**T5. Extensive-form modeling, perfect recall, Kuhn, sequence form (L07)**
- Course: in perfect-recall games, behavioral strategies (a distribution at each infoset) are as expressive as mixed strategies (Kuhn). "Think about what the opponents don't know about you." — [L07](https://www.mit.edu/~6.7980/slides/L07_efgs.pdf), [notes](https://www.mit.edu/~6.7980/efg_intro.html)
- FoW use: the formal frame for the presentation. Our infoset is our observation history, approximated by the tracker's world set. The opponent's infoset after our move is a computable function of the true board and our move (his pieces plus the squares his pieces see). That lets us measure **what the opponent knows about us**, e.g. whether our queen is visible to him, and score information leakage per move.
- Obstacle: the tree is astronomically large, so these ideas only work for depth-limited subgames.

**T6. CFR and CFR+ (L08)**
- Course: local regret minimizers per decision point, counterfactual utilities in one bottom-up pass, CFR+ (RM+, alternation, linear averaging), warm-starting. — [L08](https://www.mit.edu/~6.7980/slides/L08_efgs_learning.pdf)
- FoW use: a **1-ply root subgame**. Chance draws a world from the belief; we pick a move, with one infoset across all worlds; the opponent observes his post-move view (his infoset, from T5) and replies; leaves are Stockfish or static values. Run CFR+ for a few hundred iterations. Because the opponent's infoset merges worlds that differ only in our pieces hidden from him, he cannot target pieces he cannot see. That removes the "paranoid opponent sees everything" bias. Warm-start from the previous ply's regrets.
- Obstacle: this is essentially KLUSS-lite / one-sided GT-CFR, already analyzed in the prior notes (game_theoretic_search.md Q4; report strategy #6). Leaf evaluations are |moves| × |replies| × |worlds| Stockfish calls, too many at 2 s per move unless leaves use a static exchange evaluator or a learned value net.

**T7. Sequential irrationality and trembling-hand refinements (S5)**
- Course: Nash strategies are "completely indifferent" in parts of the tree reached only through opponent mistakes. Trembling-hand perturbations make strategies sequentially rational and pick up value from errors. The note says Nash is the safe default in poker "as professional players are very quick at exploiting suboptimal strategies, making opponent modeling risky." — [S5](https://www.mit.edu/~6.7980/perfection.html)
- FoW use: in any per-move game (T1, T6, T9), model the opponent as ε-trembling: with probability ε he plays a uniform or weak-prior reply rather than the best one. Among moves of near-equal worst-case value, this prefers the one that gains most when the opponent errs. It extracts value from weaker arena bots **without predicting any specific opponent**, which fits the user's constraint. The same applies to our own side: a small floor on move probabilities keeps the policy defined off-path.
- Obstacle: choosing ε. A conservative fixed value (e.g. 0.05–0.1) keeps exploitability low by construction (that is my inference).

**T8. Markov (stochastic) games (S6)**
- Course: Shapley's model, stationary Markov equilibria, contraction and value iteration. — [S6](https://www.mit.edu/~6.7980/stochastic_games.html)
- FoW use: weak. FoW is partially observable, so S6's fully observed state does not apply. At most it justifies training a value function over belief features (e.g. expected material, king-exposure statistics) as an approximate Markov state.
- Obstacle: partial observability is the whole difficulty in FoW.

**T9. Large games: kernelized MWU, double oracle, PSRO (L09, L16)**
- Course: the double oracle repeatedly solves a restricted game and adds best responses; L16 grows finite subgames (A_t, B_t) of an infinite zero-sum game to reach an ε-equilibrium. PSRO is the deep-RL version. Kernelized MWU handles exponentially many 0/1 strategies. — [L16](https://www.mit.edu/~6.7980/slides/L16_large_games.pdf), [L09](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html); slow-convergence caveat: "Zhang & Sandholm (2024), double oracle" — [L09](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html)
- FoW use A, a **per-move world-move double oracle**. Restricted game: our moves A_t × worlds B_t. Solve it (LP or RM+), then call two oracles. The world oracle scans **all ~100k tracker worlds** with a cheap C++ tactical check (does a hidden piece capture something or the king after this mixed move?) and adds the worst world for the current mix. The move oracle adds the best move against the current world mix. Stop when the gap is below ε or time runs out. Stockfish is called only on the handful of worlds added. This attacks "walks into hidden attacks" and "rests on ~8 worlds" directly. To avoid full paranoia, restrict the world adversary to reweight belief only within a cap q(w) ≤ p(w)/τ (a CVaR-style polytope, still an LP). That cap is my own addition, not course material.
- FoW use B, an **offline PSRO meta-game over bot variants**. Build a population (e.g. risk-aversion λ, security-penalty on/off, sample count), play local self-play round-robins, solve the meta-game by LP (L03), and ship the Nash mixture, randomizing the variant per game. This needs no opponent modeling.
- Obstacle A: the world oracle needs a fast, sound tactical screen; false negatives miss refutations. Obstacle B: each local game takes about 6 minutes of 180+2 play, so a 6-variant round-robin with about 40 games per pair is roughly 600 games, feasible only with many parallel cores and possibly at shorter time controls.

**T10. Multiagent deep RL: NFSP, Deep CFR, PPO/MMD self-play, VRPO, EMA (L09)**
- Course: policy-gradient self-play with heavier entropy (0.05–0.2), MMD regularization toward a magnet policy, VRPO, and parameter EMA. Theory: regularized PG converges in last iterate in 2p0s EFGs (Kalogiannis & Farina). — [L09](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html)
- FoW use: train a policy/value net by self-play (the neural starter provides ONNX plumbing), then use it as a blueprint prior and leaf evaluator for T11.
- Obstacle: compute and calendar. DeepNash took 1,024 TPU nodes for 2–3 months; Ataraxos took 16 H100s for a week. Today is Dec 7, with presentations on Dec 8 and 10. An end-to-end RL policy is not realistic now. A small supervised value net trained on existing game logs is the feasible substitute.

**T11. Decision-time planning via update equivalence / MMD search (L09; Sokota et al. ICLR'24; Ataraxos)**
- Course: rather than subgame solving with gadgets, "estimate higher quality Q-values (starting from the posterior distribution of the state), and then do one last policy gradient step." Ataraxos samples plausible hidden boards from a belief net and averages rollout values per candidate move. — [L09](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html). The paper's motivation is that PBS-based search fails "in settings with large amounts of non-public information." — [arXiv 2304.13138](https://arxiv.org/abs/2304.13138v3)
- FoW use, a **regularized root policy**: π_new(a) ∝ exp( [log π_blueprint(a) + η·Q̂(a) + αη·log ρ(a)] / (1+αη) ). Here Q̂(a) is the belief-weighted Stockfish value over sampled worlds, π_blueprint is a softmax over multi-PV scores or a learned prior, and ρ is uniform or a "safe-move" magnet. Then sample from π_new or take its mode. When Q̂ estimates differ by less than their noise, the KL anchor keeps the choice near the prior instead of chasing noise. That targets the "~8 noisy worlds" weakness. Ataraxos shows that pairing a belief net with sampled-board DTP is state-of-the-art in a game with a large amount of hidden information. The form of the update is my reconstruction of MMD's closed form; check it against Sokota et al. 2023 before using it.
- Obstacle: we have no trained blueprint policy, and a Stockfish multi-PV softmax as a blueprint is a heuristic. Ataraxos's 1,000 × 40-ply rollouts are about 3 orders of magnitude beyond our budget.

**T12. Calibration, multicalibration, forecasts → decisions (L15; conversation calibration in L13)**
- Course: ECE, multicalibration with context-dependent tests, Foster–Vohra calibration on any sequence, and the Gordon–Greenwald–Marks route from calibrated forecasts to Φ-regret (best-responding to calibrated forecasts). L13 covers "conversation calibration" for reaching fast agreement between two predictors without a common prior. — [L15](https://www.mit.edu/~6.7980/slides/L15_calibration_gordon.html), [L13](https://www.mit.edu/~6.7980/slides/L13_alignment_I.pdf)
- FoW use: (a) **multicalibrate the belief model** on test groups that matter for blunders: "squares attacked by a hidden enemy piece adjacent to our moved piece," "squares on our king's lines," "middlegame plies 20–60," "piece type = queen/rook/bishop." On logged games with true boards, measure ECE per group, then fit per-group temperature or isotonic corrections. If the model under-predicts hidden attackers near our pieces, that is a measurable cause of "opponent wins material from the fog." (b) **Agreement between two forecasters**: the tracker's empirical frequencies over its world set vs the belief net. Combine them by a calibrated blend rather than trusting either alone.
- Obstacle: needs a labeled dataset of (observation history, true board) from arena replays. The downloadable replay includes the full board (starter guide). Group definitions must be chosen before looking at the results, to avoid overfitting.

**T13. Information and mechanism design, Stackelberg, persuasion (L11)**
- Course: in Stackelberg, persuasion, optimal CE and communication equilibria, a committed "mediator" strategy is solved subject to obedience constraints. — [L11](https://www.mit.edu/~6.7980/slides/L11_mechanism_design.pdf)
- FoW use: an information-design lens on **what our moves reveal**. Our move fixes which of our pieces become visible to the opponent (T5), which is a kind of signal. One could penalize moves that make the opponent's posterior over our king or queen sharper. The prior notes already cover information denial (opponent_modeling_information.md §3).
- Obstacle: persuasion assumes a Bayesian receiver that updates on our committed signaling scheme, and arena bots do not do that. Using it well requires opponent modeling, which the user ruled out.

**T14. Team and hidden-role games, TB-DAG, imperfect recall (L12)**
- Course: TB-DAG builds a decision problem from common knowledge, with size governed by information asymmetry k. Team games are equivalent to imperfect-recall 2p0s games, where Kuhn fails. — [L12](https://www.mit.edu/~6.7980/slides/L12_team_games.pdf)
- FoW use: (a) framing. FoW has almost no common knowledge between the players (no shared public state), so PBS/TB-DAG-style "public state" decompositions blow up; this is the course's own reason to prefer T11-style DTP. (b) Imperfect-recall view: when our tracker caps at 100k worlds and drops some, or when the belief net summarizes history, our bot becomes an imperfect-recall player. L12 shows that behavioral and mixed strategies then differ, which argues for keeping tracker resets and truncation consistent.
- Obstacle: no direct algorithmic payoff for a two-player game.

**T15. Alignment (L13–L14), nonconvex games (L17), PPAD (L18–L19)**
- Course: agreement protocols, emergent alignment from competition, local equilibria, and PPAD-hardness of Nash. — [L13](https://www.mit.edu/~6.7980/slides/L13_alignment_I.pdf), [L14](https://www.mit.edu/~6.7980/slides/L14_alignment_II.pdf), [L18](https://www.mit.edu/~6.7980/tfnp.html), [L19](https://www.mit.edu/~6.7980/ppad_completeness.html)
- FoW use: (a) L14's "safe delegated authorization", where a risky action is approved only if several diversely misaligned checkers agree, has the structure of a **veto ensemble**: play a move only if the Stockfish-mean, the worst-of-k-worlds, and the material-loss screens all fail to object strongly. That is my analogy, not a claim the lecture makes about games. (b) PPAD and the 2p0s polynomial-time contrast motivate why we solve tiny per-move zero-sum games rather than the whole game.
- Obstacle: these are analogies, not algorithms.

### Inferences
- Several mappings apply standard course tools to a new object rather than reusing published FoW methods. T4 (importance-sampled danger worlds), T9-A (world-move double oracle over the full tracker set), T11 (regularized root update), T12 (multicalibrated belief) and T7 (trembling opponent) are all compatible with the existing C++ tracker, belief net and Stockfish, and none needs opponent-specific prediction.
- T9-A and T4 make complementary use of the 100k tracker worlds. Today they are summarized by about 8 samples; T9-A screens every world cheaply and keeps Stockfish for the refuting few, and T4 keeps the expectation unbiased when danger-biased sampling is used.
- T11 is the cheapest change: a few lines replacing argmax, with one hyperparameter pair (η, α). It also lets us randomize, which the course frames as pricing secrets. The risk is a weaker move when the blueprint is poor.

### Gaps
- No course material gives FoW-specific numbers (for example how large a subgame is tractable in 2 s). Feasibility estimates here are inferences from the stated limits.
- The exact MMD closed-form update and its recommended hyperparameters need checking against Sokota et al. 2023; I did not fetch that paper.
- Whether arena opponents err in ways ε-trembling captures (T7) is untested.

---

## Q4. Which course topics are most distinctive for a strongly course-linked bot and presentation?

### Takeaway
The most course-specific story is **"Ataraxos-style decision-time planning on CPU"**: our belief model plus tracker as the posterior, update-equivalent search / MMD as the move rule (L09), and a world-move double oracle (L16/L03) with importance-weighted danger sampling (L06) to fix hidden attacks. Two strong side pieces are **belief multicalibration** (L15) and a **trembling-hand opponent** (S5). Avoid presenting Obscuro/KLUSS-style CFR (L08) as the main novelty, since course staff (B. H. Zhang) authored that line of work and it is covered in the prior notes.

### Cited Findings
- L09 is Farina's lecture and ends with: "DTP plays well with policy gradient… perform one additional tabular update on the policy using high-quality Q values ('Update-equivalent search' used by Ataraxos)." — [L09](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html). Farina co-authored the update-equivalence paper (ICLR'24). — [Farina's page](https://www.mit.edu/~gfarina/2024/dtp_iclr24)
- The staff explicitly listed "Bayesian modeling of beliefs," "diffusion-based decision-time planning," and "Extreme performance engineering" as approaches they want to see, and "price secrets (eg bluffing) and information gathering" as the key challenge. — [L00](https://www.mit.edu/~6.7980/slides/L00_course_intro.pdf)
- Grading emphasizes "depth of your understanding… and how clearly you explain your results." — [index](https://www.mit.edu/~6.7980/index.html)
- The double oracle and growing-subgame equilibrium appear in both L09 (PSRO/DO) and L16 (infinite games). LP solution of zero-sum games is L03. — [L09](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html), [L16](https://www.mit.edu/~6.7980/slides/L16_large_games.pdf), [L03](https://www.mit.edu/~6.7980/slides/L03_nash_properties.pdf)
- Calibration (L15) and sequential irrationality (S5) are distinctive to this course's notes. — [L15](https://www.mit.edu/~6.7980/slides/L15_calibration_gordon.html), [S5](https://www.mit.edu/~6.7980/perfection.html)

### Inferences
- **Most distinctive, ranked by course linkage × fit to our weaknesses × cost:**
  1. *Update-equivalent root policy (T11)*: directly from L09 and Ataraxos, cheap, targets noise.
  2. *World-move double oracle with a capped adversary (T9-A + T1 + T3)*: combines three lectures, targets hidden attacks, and makes use of the 100k tracker set.
  3. *Importance-weighted danger sampling (T4)*: an L06 bandit estimator applied to world selection; pairs with #2.
  4. *Multicalibrated belief (T12)*: an L15 test-and-fix loop with a clean Foster–Vohra / Gordon et al. justification ("best-respond to calibrated forecasts"), and measurable offline.
  5. *Trembling-hand opponent (S5 / T7)*: a principled, opponent-agnostic way to profit from weak bots.
  6. *PSRO meta-Nash over parameterized variants (T9-B)*: course-linked and opponent-agnostic, but expensive in self-play games.
- A presentation frame that follows the course arc: "FoW has almost no public state (L12/TB-DAG intuition), so subgame solving over PBS is the wrong tool (Sokota et al. ICLR'24). We follow the L09 recipe (posterior sampling → Q estimates → one regularized update) and spend our scarce compute adversarially: double oracle (L16), importance sampling (L06), calibrated beliefs (L15)."
- Topics with little to offer the bot (L01–L02 existence proofs, L11 auctions, L13–L14 alignment, L17, L18–L19 complexity) are best used for one-line framing only.

### Gaps
- I found no statement from staff on which FoW approaches they consider novel or which they have already seen from other teams, and the L10 project-ideas slides are unposted.
- Leaderboard standings, and which approaches top teams use, were not examined: the leaderboard needs the live arena API.
