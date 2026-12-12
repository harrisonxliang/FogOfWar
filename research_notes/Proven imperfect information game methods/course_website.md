# MIT 6.7980 (Fall 2026) course website and Fog-of-War project page: methods taught, project constraints, evidence cited

Retrieval notes (2026-12-09):
- The course index page ([index](https://www.mit.edu/~6.7980/index.html)) is static HTML. The FoW page ([fow](https://www.mit.edu/~6.7980/fow/)) is a JavaScript single-page app, so WebFetch returns only its title. Its text (Rules tab, Submit tab, starter guide) was read straight from the JS bundles it loads: `https://www.mit.edu/~6.7980/fow/assets/main-By_mfwSY.js` and `.../assets/starter-guide-content-DTCMv2dG.js`. The starter guide is the kit's README.md ([starter.zip](https://www.mit.edu/~6.7980/fow/starter/starter.zip)).
- The live leaderboard came from the arena's public API ([/api/leaderboard](https://6s890.lids.mit.edu/api/leaderboard)). The FoW app uses `https://6s890.lids.mit.edu` as its default arena address.
- Slide PDFs were converted to text locally with pypdf. Slide content that lives only in images was not captured.

## Q1. Which lectures and readings cover imperfect-information game solving, and which papers are assigned or referenced?

### Takeaway
The imperfect-information material is concentrated in four lectures:
- **L07**: extensive-form games (EFGs) and the sequence form.
- **L08**: CFR and CFR+, plus regret matching and regret matching+ (RM/RM+) from L05.
- **L09**: multiagent deep RL. Covers NFSP, PSRO and Deep CFR, then self-play policy gradients (PPO, MMD, VRPO), decision-time planning through update-equivalent search, and the 2026 Stratego system Ataraxos.
- **L12**: team and hidden-role games (TB-DAG, Team-PSRO).

The course does **not** teach subgame solving, depth-limited search, ReBeL, Libratus, Pluribus or Obscuro-style search in any material I could find. Its only treatment of test-time search is update-equivalent DTP (decision-time planning) in L09.

### Cited Findings

**Course structure**
- Staff: instructors Constantinos Daskalakis and Gabriele Farina; other staff Brian Hu Zhang; TAs Kat Fedorova, Mingyang Liu, Daniel Xia and Rui Yao. — [Course index](https://www.mit.edu/~6.7980/index.html)
- Grading: attendance 20%, improving the open lecture notes 30%, project 50%. There are no psets and no exams. — [Course index](https://www.mit.edu/~6.7980/index.html); [Syllabus](https://www.mit.edu/~6.7980/syllabus.pdf)
- Schedule:
  - Part I covers L00–L10: overview, Nash, Brouwer and Sperner, Nash properties, learning foundations, learning algorithms, bandits, EFG modeling, EFG learning, multiagent deep RL, and L10 "Taking stock (project)". L10's materials are "not yet posted".
  - L12 is "Team games and hidden-role games".
  - Dec 1, 3, 8 and 10 are project presentations.
  - — [Course index](https://www.mit.edu/~6.7980/index.html)
- The syllabus describes L10 (Oct 20) as follows: "We will discuss big open questions in the field and possible project ideas." No slides are posted. — [Syllabus](https://www.mit.edu/~6.7980/syllabus.pdf)
- Supplementary readings relevant here:
  - S3 Phi-regret ([html](https://www.mit.edu/~6.7980/phi_regret.html))
  - S4 Learning algorithms II ([html](https://www.mit.edu/~6.7980/learning2.html)): optimistic and last-iterate methods. Cites Syrgkanis et al. 2015, Anagnostides et al. 2022 and others.
  - S5 Sequential irrationality and perfect equilibria ([html](https://www.mit.edu/~6.7980/perfection.html))
  - S6 Markov games ([html](https://www.mit.edu/~6.7980/stochastic_games.html)): cites Shapley 1953.
  - — [Course index](https://www.mit.edu/~6.7980/index.html)

**L05 Learning algorithms** ([notes](https://www.mit.edu/~6.7980/learning1.html))
- Teaches follow-the-leader, regret matching, RM+, multiplicative weights and OMD.
- The bibliography includes:
  - Brown 1949/1951: fictitious play
  - Robinson 1951 ([jstor](http://www.jstor.org/stable/1969530))
  - Hart & Mas-Colell 2000 ([jstor](http://www.jstor.org/stable/2999445))
  - Tammelin 2014, "Solving large imperfect information games using CFR+" ([arXiv 1407.5042](https://arxiv.org/abs/1407.5042))
  - Tammelin, Burch, Johanson & Bowling 2015, "Solving Heads-up Limit Texas Hold'em" (IJCAI)
- — [L05 notes](https://www.mit.edu/~6.7980/learning1.html)

**L07 Modeling EFGs** ([notes](https://www.mit.edu/~6.7980/efg_intro.html), [slides](https://www.mit.edu/~6.7980/slides/L07_efgs.pdf))
- Covers perfect and imperfect information, Kuhn's theorem, and normal, behavioral and sequence forms.
- The bibliography includes Kuhn 1950 (Kuhn poker) and Romanovskii 1962 (sequence form).
- The notes also say OMWU on the normal form of an EFG can be simulated exactly in polynomial time, which contradicts the older belief that EFGs need specialized algorithms like CFR. — [L07 notes](https://www.mit.edu/~6.7980/efg_intro.html)

**L08 Learning in EFGs** ([notes](https://www.mit.edu/~6.7980/learning_efg.html), [slides](https://www.mit.edu/~6.7980/slides/L08_efgs_learning.pdf))
- CFR is presented as "extremely popular in practice". It runs local regret minimizers at each decision point using counterfactual utilities.
- Regret bound: Reg ≤ Σ_j max(0, Reg_j).
- Self-play between two CFR learners finds a Nash equilibrium in 2p0s (two-player zero-sum) games. — [L08 notes](https://www.mit.edu/~6.7980/learning_efg.html)
- The slides define CFR+ as RM+ at each decision point, plus alternation, plus linear (t-weighted) averaging.
- Listed advantages of CFR:
  - It is "significantly more scalable" than linear programming.
  - It is local, so it is easy to parallelize and warm-start.
  - It converges at a 1/sqrt(T) rate, not e^(-T).
  - The slides cite Brown & Sandholm ICML-17 (pruning) and AAAI-16 (warm starting).
  - — [L08 slides](https://www.mit.edu/~6.7980/slides/L08_efgs_learning.pdf)

**L09 Multiagent deep RL** ([slides](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html?overview=1); notes source `content/deep_rl*.typ` in the [course GitHub repo](https://github.com/gabrfarina/MIT-6.7980-Topics-in-Multiagent-Learning))
- The lecture frames two directions:
  1. "Deepify game theory": NFSP, PSRO, Deep CFR, ESCHER.
  2. "Game-theorify deep RL": policy gradient, PPO, MMD. — [L09 slides](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html?overview=1)
- Papers referenced on the slides, with the links that appear there:
  - Heinrich & Silver 2016, NFSP ([arXiv 1603.01121](https://arxiv.org/abs/1603.01121))
  - Lanctot et al. 2017, PSRO ([arXiv 1711.00832](https://arxiv.org/abs/1711.00832))
  - Brown et al. 2019, Deep CFR ([PMLR v97](https://proceedings.mlr.press/v97/brown19b.html))
  - Kalogiannis & Farina, NeurIPS 2025, regularized policy gradient in EFGs ([pdf](https://www.mit.edu/~gfarina/2025/neurips25_policy_gradient/neurips25_policy_gradient.pdf))
  - Srinivasan et al. 2018, actor-critic policy optimization ([arXiv 1810.09026](https://arxiv.org/abs/1810.09026))
  - Schulman et al. 2016, GAE ([arXiv 1506.02438](https://arxiv.org/abs/1506.02438))
  - Sokota et al. 2023, Magnetic Mirror Descent ([arXiv 2206.05825](https://arxiv.org/abs/2206.05825))
  - Rudolph et al., ICLR 2026, "Reevaluating Policy Gradient Methods for Imperfect-Information Games" (link on the slide: [arXiv 2502.08938](https://arxiv.org/abs/2502.08938))
  - Sokota et al., ICLR 2024, update-equivalence for decision-time planning (slide link: [arXiv 2304.13138](https://arxiv.org/abs/2304.13138))
  - Sokota et al., Nature 2026, Ataraxos / Stratego ([Nature](https://www.nature.com/articles/s41586-026-11036-y))
  - Perolat et al., Science 2022, DeepNash ([Science](https://www.science.org/doi/10.1126/science.add4679))
  - Fan & Farina 2026, "GAE Falls Short in Imperfect-Information Self-Play RL", VRPO (slide link: [arXiv 2605.19235](https://arxiv.org/abs/2605.19235))
  - Bowling et al. 2015, HULHE solved ([Science](https://doi.org/10.1126/science.1259433))
  - Williams 1992, REINFORCE ([doi](https://doi.org/10.1007/BF00992696))
  - Karimi, Nutini & Schmidt 2016 ([arXiv 1608.04636](https://arxiv.org/abs/1608.04636))
  - Slow-convergence references for fictitious play and double oracle: Wang 2025 and Zhang & Sandholm 2024 (links on the slide: [arXiv 2507.09902](https://arxiv.org/abs/2507.09902), [arXiv 2405.06797](https://arxiv.org/abs/2405.06797))
  - — [L09 slides](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html?overview=1). Each arXiv ID was matched to its citation from the order of the links on the slides. NFSP, PSRO, GAE and MMD are well known; the other matches are best-effort.
- The self-play policy-gradient recipe has three choices:
  1. Behavioral policies with logits.
  2. On-policy values and policy-gradient estimates using an actor-critic with GAE or TD(λ), described as "a form of CFR with Q values in place of counterfactual values".
  3. Regularization toward a magnet or reference policy (MMD), annealed over time. — [L09 slides](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html?overview=1)
- DTP via update-equivalent search: "Instead of using gadgets and subgame solving, do something very simple: spend the DTP budget to estimate higher quality Q-values (starting from the posterior distribution of the state), and then do one last policy gradient step." — [L09 slides](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html?overview=1)
- Ataraxos belief model: a belief network encodes the information state and decodes hidden piece types autoregressively. It is trained on final-policy self-play with the true hidden types as labels. DTP samples plausible hidden boards and averages rollout values for each candidate move. — [L09 slides](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html?overview=1)
- Other tricks: an exponential moving average of network parameters, which Ataraxos used, and VRPO / "Q-boosting" advantage corrections. — [L09 slides](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html?overview=1)

**L12 Team games and hidden-role games** ([slides](https://www.mit.edu/~6.7980/slides/L12_team_games.pdf), Brian Hu Zhang)
- Covers TME vs TMECor, the realization form, and the Team Belief DAG. CFR runtime is at most (b+1)^k · poly(N), where k is the information asymmetry.
- Covers Team-PSRO and hidden-role equilibria (applied to Avalon).
- References:
  - Zhang, Farina & Sandholm, ICML 2023 (TB-DAG)
  - McAleer et al., NeurIPS 2023 (Team-PSRO)
  - Carminati, Zhang et al., EC 2024 (Hidden-Role Games)
- — [L12 slides](https://www.mit.edu/~6.7980/slides/L12_team_games.pdf)
- L12 relates to FoW only through its "belief" (common-knowledge set) construction. FoW is two-player, so team-game results do not apply directly.

**S5 Perfect equilibria**
- Rationale for playing a Nash equilibrium against strong players: "playing a Nash equilibrium is often the safe choice, as professional players are very quick at exploiting suboptimal strategies, making opponent modeling risky."
- The note then argues that not all Nash equilibria are equally strong in EFGs, which motivates refinements (QPE and EFPE). — [S5 notes](https://www.mit.edu/~6.7980/perfection.html)

### Inferences
- The course's approach to imperfect-information play is a pipeline: learned blueprint (self-play policy gradient with entropy or magnet regularization), then a belief model over hidden state, then cheap decision-time planning (sample boards, estimate Q, take one policy-improvement step). CFR is taught as the tabular foundation.
- Subgame solving (Libratus, DeepStack, ReBeL, Obscuro-style KLUSS / growing-tree CFR) is explicitly set aside on the DTP slide ("instead of using gadgets and subgame solving"), not taught.

### Gaps
- L10 "Taking stock (project)" slides are not posted. That lecture probably held the most FoW-specific methodological hints.
- No course material references Obscuro, dark chess, or the FoW-chess literature (Zhang & Sandholm). I grepped all downloaded notes and slides for "Obscuro", "dark chess", "subgame", "depth-limited", "ReBeL", "Libratus" and "Pluribus" and found no matches, apart from generic subgame-perfection text in S5 and the DTP quote above.
- I did not read L16 (high-dimensional games: kernelized MWU, [Farina et al. ICML 2022](https://proceedings.mlr.press/v162/farina22a.html)) in detail. It is theory and not directly about play.
- Only the outline of the L09 typst notes (`content/deep_rl*.typ` in the repo) was checked, not their full content.

## Q2. What does the FoW project page say about rules, evaluation, arena limits, baselines and suggested approaches?

### Takeaway
The arena confirms every constraint in our working assumptions:
- 180+2 time control
- 2 physical cores (4 hardware threads)
- 4 GiB of RAM
- 15 s initialization
- no network
- no GPU

It adds important details:
- The bot process is frozen during the opponent's turn, so there is no pondering.
- Both bots share the same cores.
- The workspace and /tmp sit in RAM and count toward the 4 GiB.
- There is a separate 5-minute build limit.
- Elo uses K=8. Matchmaking is Elo-similar, and each pair plays both colors.

### Cited Findings

**Rules (Rules tab)**
- The goal is to capture the king. There is no check or checkmate restriction.
- A move that leaves your king capturable loses immediately: the referee ends the game before the actual capture.
- Attacking the enemy king does not win at once. There is no check announcement, so a king may be attacked by an unseen piece.
- Castling is allowed out of, through or into attack. Castling into attack loses.
- There is no stalemate draw: having no legal move is a loss.
- There is no insufficient-material draw. A king moving next to the enemy king loses.
- Draws: threefold repetition (full state including castling and en-passant rights), 100 plies without a capture or pawn move, and 1,000 plies.
- — [FoW app, Rules tab](https://www.mit.edu/~6.7980/fow/) (text from `assets/main-By_mfwSY.js`)

**Visibility**
- A player sees their own pieces plus the destinations of all their pseudo-legal moves, including moves that would expose their king.
- A pawn reveals the square ahead only if it is empty, and a diagonal only if it can capture there, including en passant.
- A piece blocking a pawn stays hidden, though its existence can be inferred.
- The opponent's last move is not announced.
- Observations do not say whether castling or en passant is still available, so the bot must track this itself.
- — [FoW app, Rules tab](https://www.mit.edu/~6.7980/fow/)

**Protocol**
- Startup: the bot receives `fow`, then `<w|b> 180 2`. It must print `ready` within 15 s. Initialization is outside the clock.
- Before every ply, both players receive a 64-character observation in a1..h8 order. Uppercase is White, `-` is a visible empty square and `?` is unseen.
- Only the mover then receives its remaining time. The reply is `move <uci>`, with a promotion letter where needed.
- Any other stdout line forfeits. Stdout is limited to 4 KiB per line, 1 MiB per game and 256 queued lines.
- No final observation is sent. Afterward, replays show the full board.
- — [Starter guide](https://www.mit.edu/~6.7980/fow/starter/starter.zip) (README.md, also rendered in the FoW app)

**Clock and pausing**
- Games are 180 s + 2 s per move.
- "Your bot's entire process, including child processes and threads, is paused after `ready` and after each move... It cannot compute during the opponent's turn. Time spent paused... is not charged." — [Starter guide](https://www.mit.edu/~6.7980/fow/starter/starter.zip)

**Sandbox limits (gVisor)**

| Resource | Limit |
|---|---|
| CPU | 2 physical cores / 4 hardware threads |
| Memory | 4 GiB per bot |
| Processes | 64 |
| Writable workspace | 768 MiB, stored in RAM |
| /tmp | 128 MiB, stored in RAM |
| Build time | 5 min |
| Bot initialization | 15 s |
| Sandbox setup (separate) | 10 s |
| Network | none |

- The writable areas count toward memory, along with model weights. Nothing persists between games. — [Starter guide](https://www.mit.edu/~6.7980/fow/starter/starter.zip)
- "Both bots in a game share the same cores. Your opponent is paused on your turn."
- OpenMP, OpenBLAS and MKL default to 1 thread. The guide advises benchmarking 1, 2 and 4 threads. — [Starter guide](https://www.mit.edu/~6.7980/fow/starter/starter.zip)
- The Submit tab gives the CPU limit as "2 physical cores / 4 threads, shared by both bots" and the game clock as "3 minutes + 2 seconds per move". — [FoW app, Submit tab](https://www.mit.edu/~6.7980/fow/)

**Runtime software**
- No GPUs.
- Python 3.14.8, NumPy 2.3.5, python-chess 1.999 (chess 1.11.2).
- PyTorch 2.10.0+cpu, JAX/jaxlib 0.11.2 (CPU).
- ONNX Runtime 1.24.2 (Python and native C/C++ SDK at `/opt/onnxruntime`), ONNX 1.20.1.
- g++ 12.2.0 (C++20), rustc 1.85.1.
- The server compiles for Linux amd64. Existing versions keep their original runtime.
- — [Starter guide](https://www.mit.edu/~6.7980/fow/starter/starter.zip)
- JAX JIT compilation must happen before `ready`, inside the 15 s allowance. No JIT cache persists across games. — [Starter guide](https://www.mit.edu/~6.7980/fow/starter/starter.zip)
- There is no pip or Cargo network access: bundle all dependencies and use `cargo build --release --offline`. — [Starter guide](https://www.mit.edu/~6.7980/fow/starter/starter.zip)

**Submission format**
- A ZIP with `run.sh` at the root (required), plus optional `build.sh`, source and `weights/`. A single enclosing folder is accepted.
- Symlinks are not accepted. Do not include a venv or .git.
- Size limits: 128 MiB compressed, 512 MiB expanded, 10,000 entries. The compiled bundle has the same limits.
- 30 s between uploads, and at most 2 pending builds per team.
- Auto-activation after validation is the default. — [Starter guide](https://www.mit.edu/~6.7980/fow/starter/starter.zip); [FoW app, Submit tab](https://www.mit.edu/~6.7980/fow/)

**Validation**
- One full game against the baseline in each color, at 180+2 under the same limits.
- A timeout or a confirmed OOM produces a warning.
- Crashes, initialization failures, illegal moves and malformed output fail validation.
- Validation games are unrated. In rated games, timeouts and OOM are losses. — [Starter guide](https://www.mit.edu/~6.7980/fow/starter/starter.zip)

**Elo and matchmaking**
- Teams start at 1500. Each team has one permanent rating across all versions, updated with K=8.
- `baseline.py` stays fixed at 1000.
- Matchmaking picks the first team uniformly at random, then favors opponents of similar Elo. Each pair plays both colors.
- Ratings are provisional below 20 games.
- "Matches run until the competition deadline. Games assigned before the deadline finish and count." — [Starter guide](https://www.mit.edu/~6.7980/fow/starter/starter.zip); [FoW app leaderboard note](https://www.mit.edu/~6.7980/fow/)

**Starter kit and baselines**
- The kit contains `referee.py` (same rules as the arena), `uniform_random.py` (uniform over legal moves; tracks castling and en passant), and `baseline.py` (observation-only, prefers captures, no en-passant inference).
- It also includes minimal C++ and Rust bots and a `starters/neural` example. — [starter.zip](https://www.mit.edu/~6.7980/fow/starter/starter.zip)
- `baseline.py` scores visible captures as victim value × 10 plus a promotion bonus, plus random noise, and plays the argmax. — [starter.zip](https://www.mit.edu/~6.7980/fow/starter/starter.zip) (`baseline.py`)
- The neural starter provides a feedforward CNN, a CNN/GRU recurrent policy, and a policy/value CNN with one-ply search. The search evaluates at most 64 hypothetical post-move observations, in batches of 8, "without reconstructing hidden pieces".
- The neural starter exports to ONNX to fit the 15 s init and uses ORT with 2 intra-op threads and 1 inter-op thread. — [starter.zip](https://www.mit.edu/~6.7980/fow/starter/starter.zip) (`starters/neural/README.md`)
- A public API doc exists ([api.html](https://www.mit.edu/~6.7980/fow/api.html)). Its endpoints include `/api/leaderboard`, `/api/leaderboard/matchups`, `/api/games` and `/api/submissions`. — [FoW app bundle](https://www.mit.edu/~6.7980/fow/)

**Suggested approaches (course-intro slides, L00 p31–32)**
- The challenge is described as "Large competition on a large decision-making problem under imperfect information. Important to price secrets (eg bluffing) and information gathering." — [L00 slides](https://www.mit.edu/~6.7980/slides/L00_course_intro.pdf)
- "We are curious to see a variety of approaches:"
  - "Pure test-time computation on a superhuman poker value net"
  - "End-to-end reinforcement learning"
  - "Heuristics"
  - "Develop a new diffusion-based decision-time planning"
  - "Bayesian modeling of beliefs"
  - "Extreme performance engineering"
  - — [L00 slides](https://www.mit.edu/~6.7980/slides/L00_course_intro.pdf)
- "We know for a fact one can get superhuman without requiring end-to-end deep RL (this also means no GPUs are required to be strong)." — [L00 slides](https://www.mit.edu/~6.7980/slides/L00_course_intro.pdf)
- "Should be done in teams. LLMs welcome." FoW "should probably be your default" project. — [L00 slides](https://www.mit.edu/~6.7980/slides/L00_course_intro.pdf)
- The syllabus says each bot sandbox gets 2 CPU cores and 4 GiB. It requires transparency about AI use ("Always indicate if and how you used generative AI"). — [Syllabus](https://www.mit.edu/~6.7980/syllabus.pdf)

### Inferences
- **No pondering.** Our process is frozen on the opponent's turn, so all compute must happen on our own clock. The average budget is about 2 s per move plus 180 s / N moves. Background threads gain nothing between turns.
- **Threads.** Both bots share 2 physical cores, but the opponent is paused while we move, so we effectively have both cores (4 hardware threads) on our turn.
- **Memory.** The RAM-backed workspace and /tmp, plus model weights, count against the 4 GiB, so large belief or particle tables must fit with headroom.
- **Strength signal.** The instructors' remark that superhuman play needs no end-to-end deep RL fits a search-plus-beliefs design: the Obscuro lineage (Zhang & Sandholm), a FoW-chess system from the staff's own group. The slides do not name Obscuro, so this connection is an inference.

### Gaps
- The competition deadline is not stated anywhere. The API returned `"competitionEndsAt": null, "schedulingOpen": true` on 2026-12-09.
- The Project-proposal date is "TBA" on the slides, and no FoW write-up or report format was found.
- The "Public API" doc HTML was downloaded but only its styling was inspected, not the endpoint descriptions.

## Q3. Are there course-provided results, leaderboards or prior-year winning approaches?

### Takeaway
A live Elo leaderboard exists, with 65 entries on 2026-12-09.
- The top student team is at about 2190 Elo.
- The staff entries are "Strongly Invisible" (Brian Hu Zhang) at 1833, "Instructors" at 1695, and "TA Baseline S/A/P" at 1236–1445.
- `baseline.py` is pinned at 1000.

No prior-year results or winning approaches are published, and the course appears to be new in this form. The slide header says "6.S890", the old number of Farina and Daskalakis's multiagent learning course.

### Cited Findings
- Snapshot of [/api/leaderboard](https://6s890.lids.mit.edu/api/leaderboard) on 2026-12-09: Elo, K=8, `mode: live`. The top 10:

| Elo | Team | Total games | Active-version record (W-D-L) | Note |
|---|---|---|---|---|
| 2192 | Greek Gift | 19,652 | 90-11-15 | |
| 2114 | Foggy Fischer | | | |
| 2091 | Next | | | |
| 2077 | duck | | | |
| 2061 | Magnus RLsen | | | |
| 2024 | Farsight | | | |
| 1977 | Knight Vision | | | external, "Zhiyuan Fan (MIT EECS)" |
| 1954 | Fogitos | | | |
| 1939 | 2jesters1king | | | |
| 1903 | Ex Republics | | | |

- Staff and reference entries on the same snapshot:

| Elo | Entry | Note |
|---|---|---|
| 1833 | Strongly Invisible | staff, Brian Hu Zhang |
| 1695 | Instructors | staff, 6.7980 Staff, about 52k games |
| 1445 | TA Baseline S | staff |
| 1269 | TA Baseline A | staff |
| 1236 | TA Baseline P | staff |
| 1000 | baseline.py | "provided in the starting kit" |

- The external entries include CMU ("Cranberry Lemon", 1756) and Brno University of Technology ("Czechmate", 904). — [/api/leaderboard](https://6s890.lids.mit.edu/api/leaderboard)
- The Elo scale anchors are: baseline.py fixed at 1000, new teams start at 1500, K=8. — [Starter guide](https://www.mit.edu/~6.7980/fow/starter/starter.zip)
- The L00 slides list "Leaderboard and live games" as part of the challenge. — [L00 slides](https://www.mit.edu/~6.7980/slides/L00_course_intro.pdf)

### Inferences
- The staff bot "Strongly Invisible" is named for Brian Hu Zhang, a co-author of Obscuro. It sits at 1833, roughly 360 Elo below the top student team. So the staff claim of "superhuman without deep RL" is not shown by a staff bot topping the arena. It likely refers to Obscuro's published human evaluations; that is an inference, since the slide cites no paper.
- The TA baselines (S, A, P) are probably differently designed reference bots, such as search, aggregation or policy variants. The letters are not explained anywhere I found.

### Gaps
- The course publishes no descriptions of what the top teams or staff bots do.
- No prior-year leaderboard or winners were found.
- The meaning of "TA Baseline S/A/P" is not documented.

## Q4. Which taught methods are framed as state of the art, and with what evidence?

### Takeaway
The course frames these as the current frontier:
- self-play policy gradients with heavy entropy or magnet regularization (MMD, PPO, PPG, and VRPO from Farina's group), and
- update-equivalent DTP with a learned belief model, as in Ataraxos (Stratego, Nature 2026).

The evidence cited is a 7,000-run benchmark study and human-expert match results. CFR/CFR+ is framed as the scalable tabular workhorse, with the 2015 HULHE solution as its evidence.

### Cited Findings

**Policy gradients**
- "Across 7,000 runs on five benchmarks, MMD, PPO, and PPG matched or exceeded the tested game-theoretic deep RL methods" (Rudolph et al., ICLR 2026). The benchmarks were 2D5F Liar's Dice, 3×3 Dark Hex, 3×3 Abrupt Dark Hex, Phantom Tic-Tac-Toe and Abrupt Phantom TTT. — [L09 slides](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html?overview=1)
- Entropy coefficients "around 0.05–0.2 worked best on average", versus common PPO defaults of 0–0.01. "The best coefficient depends on the game." — [L09 slides](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html?overview=1) (Rudolph et al. Fig. 7)
- Theory: regularized policy gradient in 2p0s perfect-recall EFGs converges in the last iterate to an ε-Nash equilibrium with polynomial iteration and sample complexity (Kalogiannis & Farina, NeurIPS 2025, Thms 3.1 and 3.3). — [L09 slides](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html?overview=1)
- VRPO: "More than 15% lower exploitability across all three benchmarks, compared with every baseline shown." In Dou Dizhu it "beats PerfectDou with a comparable training budget" (Fan & Farina 2026). — [L09 slides](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html?overview=1)

**Ataraxos (self-play PG + DTP + belief net)**
- Against Pim Niemeijer: 15 wins, 1 loss, 4 draws, an 85% "effective win rate". At the World Championship attendee demo: 38 wins, 2 losses, 0 draws (95%).
- DTP uses 40-ply, 1,000-rollout search at 1.26 s per move on one H100. "More computation at decision time improves play" (Ext. Data Fig. 2d).
- Training cost: RL networks on 16 H100s for one week, and the belief net on 4 H100s for four days. That is about 1/500 of DeepNash's compute cost. — [L09 slides](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html?overview=1), citing [Sokota et al., Nature 2026](https://www.nature.com/articles/s41586-026-11036-y)
- DeepNash (R-NaD self-play, no DTP), for comparison:
  - 42 wins in 50 ranked Gravon games (84%).
  - 19 wins and 9 losses at the 2023 World Championship demo, losing to most top-ranked opponents.
  - Trained on 1,024 TPU nodes for about 2–3 months. — [L09 slides](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html?overview=1), citing [Perolat et al., Science 2022](https://www.science.org/doi/10.1126/science.add4679)

**The "deepified" approaches (NFSP, PSRO, Deep CFR)**
- Pros: "clear theoretical foundations".
- Cons: "learning a strong best response is expensive", populations cost memory and simulation, and "even exact fictitious play and double oracle can require many outer iterations". — [L09 slides](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html?overview=1)

**CFR and CFR+**
- More scalable than LP, local, and easy to parallelize or warm-start. Converges at a 1/sqrt(T) rate. — [L08 slides](https://www.mit.edu/~6.7980/slides/L08_efgs_learning.pdf)
- Large-game milestone cited: HULHE solved (Bowling, Burch, Johanson & Tammelin 2015). — [L09 slides](https://www.mit.edu/~6.7980/slides/L09_deep_rl.html?overview=1); [Science 2015](https://doi.org/10.1126/science.1259433); [L05 notes](https://www.mit.edu/~6.7980/learning1.html) (CFR+ refs)
- Course intro: "Learning ... has been a key component in all recent game AI breakthroughs", and "we live in a world where machines bluff at poker better than humans". — [L00 slides](https://www.mit.edu/~6.7980/slides/L00_course_intro.pdf)

**Team games**
- TB-DAG makes TMECor computation via CFR polynomial for constant information asymmetry k. A lower bound rules out 2^{O(k)}·poly(N) assuming FPT ≠ W[1]. — [L12 slides](https://www.mit.edu/~6.7980/slides/L12_team_games.pdf)

### Inferences
- For our CPU-only arena, Ataraxos's DTP figure (1.26 s per move on an H100) is a GPU number. Under 2 CPU cores, the "sample boards from a belief model, estimate Q, one policy-improvement step" recipe has to be scaled down by orders of magnitude in rollouts.
- The course's stated evidence favors regularized self-play plus DTP for learning-based bots. Its own slide also says non-deep-RL, CPU-only approaches can be superhuman in FoW. These two framings point toward a hybrid design: hand-built or tabular search over sampled beliefs, with an optional small ONNX value or policy net.

### Gaps
- The course cites no FoW-chess-specific empirical evidence: no Obscuro paper, no dark-chess Elo numbers.
- No course material compares CFR-based subgame solving with policy-gradient DTP on chess-like games.
- I did not fetch the cited papers' own result sections. All numbers above are as reported on the course slides, which attribute them to the papers.
