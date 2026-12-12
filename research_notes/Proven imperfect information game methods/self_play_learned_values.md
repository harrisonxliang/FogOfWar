# Self-play / learned methods for large imperfect-information games, and learned values as search leaves

Evidence-strength legend used below:
- **[STRONG]**: peer-reviewed or detailed preprint, large game, matches against top humans or many games against established bots.
- **[MEDIUM]**: preprint or competition report with reasonable sample sizes, but limited to bots, uncontrolled, or self-reported.
- **[WEAK]**: small-benchmark only (exploitability on games with roughly 10^6–10^7 infostates), abstract-level claims, or secondhand.

Scope split: "large game" means Stratego, FoW/dark chess, RBC, generals.io, poker, Scotland Yard, and so on. "Small benchmark" means 3x3 Dark Hex, Phantom TTT, Liar's Dice, Leduc.

---

## 1. DeepNash / R-NaD and the Stratego follow-up (Ataraxos): strength, cost, and test-time search

### Takeaway
DeepNash (R-NaD, model-free, **no search**) reached human-expert level in Stratego: 84% against Gravon humans, all-time top 3, and 97–100% against bots. It cost roughly $3–4.5M of TPU compute. The 2025 follow-up, Ataraxos (Sokota, Vinitsky, Hu, Kolter, Farina), was **vastly superhuman** for under $8k (16 H100 for 1 week, plus 4 H100 for 4 days for the belief net). It combines a self-play policy/value net, a learned belief net, and a light test-time search: belief sampling, policy rollouts, and one magnetic-mirror-descent (MMD) step. Its raw policy network alone already beat top humans in Barrage Stratego.

### Cited Findings
**DeepNash (R-NaD)** [STRONG for humans and bots]
- Described as "a game-theoretic, model-free deep reinforcement learning method, without search." It learns from scratch through self-play. Stratego's game tree is about 10^535 nodes. — [arXiv 2206.15378](https://arxiv.org/abs/2206.15378)
- Mechanism: R-NaD transforms each reward with a log-ratio between the current policy and a regularisation policy (η = 0.2). The dynamics (V-trace value estimation plus NeuRD policy updates) converge to a fixed point, and that fixed point becomes the next regularisation policy. Iterating converges toward an approximate Nash equilibrium "instead of cycling around it." — [DeepNash HTML](https://arxiv.org/html/2206.15378v1)
- Network: a U-Net-style "pyramid" residual torso producing a 10×10×256 embedding, with one value head and three policy heads (deployment, piece selection, displacement). The input is a 10×10×82 tensor that includes the **last 40 moves**, lakes, private/public piece-type information and the game phase. Batch is 768 trajectories, with at most 7.21M learner steps. — [DeepNash HTML](https://arxiv.org/html/2206.15378v1)
- Test time: no search. Fine-tuning thresholds and discretises action probabilities (ε = 0.03, 32 quanta), and post-processing filters low-probability actions and "obvious mistakes." — [DeepNash HTML](https://arxiv.org/html/2206.15378v1)
- Against humans: on Gravon in April 2022 it won 42 of 50 ranked games (84%). Its 2022 rating was 1799 (3rd) and its all-time rating 1778 (3rd). — [DeepNash HTML](https://arxiv.org/html/2206.15378v1). At the 2023 World Championship it went 19-9 against humans. — [Ataraxos, arXiv 2511.07312](https://arxiv.org/html/2511.07312)
- Against bots: Probe 100% (30 games), Master of the Flag 100% (30), Demon of Ignorance 97.1% (800), Asmodeus 99.7%, Celsius 98.2%, Celsius1.1 97.9%, PeternLewis 99.9%, Vixen 100% (800 each). — [DeepNash HTML](https://arxiv.org/html/2206.15378v1)
- Training cost, as estimated by the Ataraxos authors rather than DeepMind: 1,024 TPU nodes for about 2–3 months, roughly $3.0–4.5M. That covered about 5.5B games and 5–10T training examples. — [Ataraxos](https://arxiv.org/html/2511.07312)

**Ataraxos (2025 preprint; the paper was reportedly under review at Nature)** [STRONG for humans; the search-vs-no-search comparison is uncontrolled]
- Training: the RL run used 16 H100 for about 1 week and the belief net used 4 H100 for 4 days, under $8,000 in total, or about 1/500 of DeepNash's compute. It played about 163M games and 208B environment steps, with 8.56M move-network gradient steps. — [Ataraxos](https://arxiv.org/html/2511.07312)
- Networks for classic Stratego (all transformers):
  - Setup net: 4 layers, d = 512, 12.6M parameters.
  - **Move (policy/value) net: 8 layers, d = 384, 14.7M parameters.**
  - Belief net: 6 encoder + 4 decoder blocks, d = 512, 57.1M parameters, dropout 0.2.
  - The Barrage move net is 7 layers, d = 288, 6.1M parameters.
  - Source: [Ataraxos suppl.](https://arxiv.org/html/2511.07312)
- Observation encoding: a 10×10 board with channels for ownership, revealed types, threat/evasion and adjacency history, captured pieces, causes of death, protection moves, and each piece's one-hot starting square. It also includes the **last 32 moves** as source/destination planes and a draw-rule proximity channel. — [Ataraxos suppl.](https://arxiv.org/html/2511.07312)
- Belief net: conditioned on the acting player's information state. It is trained with teacher forcing on positions from the final self-play policy, maximising the log-likelihood of the opponent's true piece types, and uses dropout to generalise to human-play positions. — [Ataraxos](https://arxiv.org/html/2511.07312)
- Search:
  - Sample hidden states from the belief net, about 1,000/|A| samples per legal action.
  - For each candidate move, run depth-limited rollouts with the move net for both players.
  - Average the values, then apply **one tabular MMD update** with a reverse-KL term toward the policy-net prior.
  - Play-time cost: **40-ply search with 1,000 rollouts on one H100, about 1.26 s per move.** Setups come from the setup net with no search.
  - Removing the reverse-KL term "devastates performance," dropping Elo well below the raw move net.
  - Source: [Ataraxos](https://arxiv.org/html/2511.07312)
- Classic Stratego against humans:
  - Pim Niemeijer (4× world champion): 15W-1L-4D over 20 games (85%).
  - 2025 World Championship demo: 38-2-0 over 40 games.
  - Source: [Ataraxos](https://arxiv.org/html/2511.07312)
- Barrage Stratego against humans:
  - **Policy network only (no search):** beat #4 Hangg 29-17-4, #3 Crot 36-12-2 and #1 Niemeijer 26-21-3.
  - **With search:** beat Niemeijer 31-14-5 in a second series.
  - The authors note the search comparison is uncontrolled, because Pim had already learned about the shared setup policy.
  - Source: [Ataraxos](https://arxiv.org/html/2511.07312)
- Against bots: 97–99 wins per 100 games against each of 5 Stratego Evaluator bots. The authors call this a "sanity check." There was no head-to-head against DeepNash, because DeepNash's code no longer runs. — [Ataraxos](https://arxiv.org/html/2511.07312)
- The same recipe in other games:
  - Dou Dizhu: search vs. own policy +0.107 ± 0.012 role-averaged score.
  - Hanabi, 3 players: 24.612 with no search players vs. 24.863 with all 3 searching.
  - The authors say the single damped update "bounds how much search can improve the policy."
  - Source: [Ataraxos](https://arxiv.org/html/2511.07312)
- The design explicitly avoids public-belief-state transformations, whose cost grows with the amount of hidden information. — [Ataraxos](https://arxiv.org/html/2511.07312)
- Engineering: a custom CUDA simulator running about 10M board updates/s. Advantage filtering cut the time per iteration by about 2.5×. — [Ataraxos](https://arxiv.org/html/2511.07312)

### Inferences
- DeepNash shows that a well-trained self-play policy with no search can reach top-3 human level. Ataraxos shows that a much cheaper self-play run, given modern tricks (reverse-KL/MMD regularisation, clipping, advantage filtering), can produce a policy net that beats the world #1 in Barrage **without search**. The lesson for FoW chess is that the policy/value network does most of the work in these systems, and search is a refinement on top.
- **CPU feasibility (estimate, no source benchmarked CPU inference):**
  - A single forward pass of a 6–15M-parameter transformer over about 100 tokens is plausibly tens of milliseconds on 2 CPU cores, so raw-policy play fits easily in a 3–6 s budget.
  - Ataraxos' search does about 1,000 rollouts × 40 plies, roughly 40k sequential-batched forward passes in 1.26 s on an H100. That is not feasible on 2 CPU cores at that scale. A CPU version would need a much smaller net (for example under 1M parameters), far fewer rollouts (for example 50–200), and shorter horizons, or a value-head cutoff instead of long rollouts.
- Because the single MMD step regularised toward the prior worked, an existing search can likely be blended with a learned prior cheaply, without full equilibrium solving.

### Gaps
- Neither paper reports CPU inference latency or the DeepNash parameter count.
- Ataraxos gives no controlled Elo number for search vs. no search in classic Stratego.
- DeepNash's own compute figures (TPU count, duration) were not in the text retrieved. The $3–4.5M figure is the Ataraxos authors' estimate.

---

## 2. NFSP, PSRO, MMD, ESCHER / DREAM / Deep CFR: evidence in large games vs. small benchmarks

### Takeaway
At realistic scale, the best evidence favours **regularised policy-gradient self-play** (MMD/PPO-style, as R-NaD and Ataraxos use). A 2025 ICLR-2026 study of more than 7,000 runs found that generic PG methods (PPO, MMD, PPG) match or beat NFSP, PSRO, ESCHER and R-NaD on exploitability in Dark Hex and Phantom TTT. The large-game evidence for NFSP, PSRO and ESCHER is thin: NFSP in limit hold'em, P2SRO at 71% against weak Barrage bots, ESCHER at >90% against weak NFSP/DREAM agents in dark chess.

### Cited Findings
**Large-game evidence**
- **P2SRO (Pipeline PSRO, NeurIPS 2020)** [MEDIUM]: in Barrage Stratego it beat existing bots by 71% on average after 820k episodes (Asmodeus 81%, Celsius 70%, Vixen 69%, Celsius1.1 65%). It was not evaluated against humans. — [P2SRO](https://ar5iv.labs.arxiv.org/html/2006.08555)
  - Context: DeepNash scored 97–100% against the same family of bots in classic Stratego. — [DeepNash](https://arxiv.org/html/2206.15378v1)
- **AlphaZe\*\*** (PIMC-style AlphaZero, 2023) [MEDIUM]: beats four specialised Barrage Stratego baselines, losing only to P2SRO. — [Frontiers 2023](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10213697/)
- **NFSP** [WEAK at large scale]: in Limit Texas Hold'em it "approached the performance of state-of-the-art, superhuman algorithms" that rely on domain expertise. Only the abstract was retrieved, without numbers. — [arXiv 1603.01121](https://arxiv.org/abs/1603.01121)
- **ESCHER (ICLR 2023)** [WEAK–MEDIUM]: in dark chess it beats DREAM and NFSP head-to-head more than 90% of the time, and the gap grows with game size. It was not compared with search-based dark-chess agents or humans. — [ESCHER](https://www-mit-edu.ezproxyberklee.flo.org/~gfarina/2023/escher_iclr23/2206.04122.pdf) (proxy mirror of arXiv 2206.04122)
- **Student of Games** (GT-CFR plus a learned counterfactual value-and-policy net over **public belief states**) [STRONG but compute-heavy]:
  - Scotland Yard: 55% against PimBot at 10M simulations (2,000 matches).
  - HUNL poker: +7 ± 3 mbb/hand against Slumbot.
  - Chess: SoG at 60k simulations is +420 Elo vs. AlphaZero +592; going from 8k to 60k simulations is worth about 150 Elo.
  - Training used a TPU budget "similar" to AlphaZero's (3,500 actors).
  - Source: [SoG](https://ar5iv.labs.arxiv.org/html/2112.03178)
- **Generals.io** (2026, a fog-of-war real-time strategy game) [MEDIUM–STRONG]:
  - A transformer policy trained with **plain policy-gradient self-play** on win/loss reward, with no league, reward shaping or human data. An EMA of the parameters is deployed.
  - Training: 7 days on 4 GPUs.
  - Ranked #1 in all 10 weekly 1v1 ladder standings, and beat the two strongest humans 189–67 and 32–18.
  - No search is described in the abstract.
  - Source: [arXiv 2606.23348](https://arxiv.org/abs/2606.23348)

**Small-benchmark evidence**
- **MMD (ICLR 2023)** [WEAK]: competitive with CFR in tabular games. As deep RL it showed favourable exploitability in 3x3 (Abrupt) Dark Hex and Phantom TTT. — [arXiv 2206.05825](https://arxiv.org/abs/2206.05825)
- **"Reevaluating Policy Gradient Methods for Imperfect-Information Games" (Rudolph et al., ICLR 2026)** [MEDIUM for small games]:
  - Games: Liar's Dice, 3x3 Dark Hex, 3x3 Abrupt Dark Hex, Phantom TTT and Abrupt Phantom TTT, with 6–27M infostates and exact exploitability.
  - More than 7,000 runs and 345k CPU hours. Every algorithm used the same 3-layer, 512-unit MLP.
  - Generic PG (MMD, PPO, PPG) was roughly on par and best overall.
  - ESCHER was "uniformly noncompetitive." PSRO was largely noncompetitive. NFSP and R-NaD sometimes approached PG but usually underperformed.
  - Source: [arXiv 2502.08938](https://arxiv.org/html/2502.08938v3)

### Inferences
- For a FoW-chess project, NFSP, PSRO and the Deep CFR family (ESCHER, DREAM) are poor first choices. Their best large-game wins are against weak baselines, and on controlled benchmarks they lose to simple regularised PPO/MMD.
- The successful large-game recipes (DeepNash, Ataraxos, generals.io) all use actor-critic or PG self-play with a KL/entropy regulariser and a recurrent or history-window observation.
- Public-belief-state methods (SoG, ReBeL-style) need values over full belief ranges. FoW chess has huge, non-public infostates; Obscuro and Ataraxos both deliberately avoid common-knowledge/PBS machinery. SoG-style learning is therefore probably out of reach on a workstation.

### Gaps
- No exact NFSP mbb/h numbers were retrieved.
- No PSRO or NFSP result against humans in a large board game was found.
- The P2SRO paper does not state its compute or architecture.

---

## 3. Phantom / dark games (Dark Hex, Phantom TTT/Go, Kriegspiel, Dark/FoW chess) and RBC: who won and by how much

### Takeaway
- **FoW (dark) chess:** the strongest result is **Obscuro** (Zhang & Sandholm, ICLR 2026). It is pure real-time imperfect-information search (KLUSS subgame solving, PCFR+, one-sided GT-CFR) with **Stockfish's evaluation at the leaves and no learned values**. It beat the #1 chess.com FoW player 16-4, scored 97-3 against 1450–2006-rated humans, and scored 85.1% against the prior AI.
- **RBC:** Stockfish-based expected-value bots (StrangeFish2) beat the learned-network bot (Penumbra/Châteaux) in the 2022 competition.
- **Dark Hex / Phantom Go:** results come mostly from small benchmarks or AlphaZero+PIMC variants.
- **Kriegspiel:** no modern learned-method results were found.

### Cited Findings
**Obscuro (FoW chess)** [STRONG]
- Leaf evaluation: Stockfish 14 evaluation at **depth 11, MultiPV**, clamped to [-1, 1]. No learned value function. The authors list "merging our techniques with deep reinforcement learning to learn the evaluation function" as future work. — [arXiv 2506.01242](https://arxiv.org/html/2506.01242v2)
- Search: PCFR+ with one-sided GT-CFR expansion and 2-KLUSS subgames. Each move samples at most a few hundred positions from an information set that is usually ≤10^6 positions. It runs 1 CFR thread and 2 expansion threads. — [Obscuro](https://arxiv.org/html/2506.01242v2)
- Hardware: human matches ran on a **6-core desktop i5 at 3+2**. Ablations ran with 10 cores at 5 s/move. — [Obscuro](https://arxiv.org/html/2506.01242v2)
- Results:
  - Against the prior AI (ZS21): 85.1% (+834 =33 −133).
  - Against humans rated 1450–2006: 97-3.
  - Against the #1 blitz player (2318): +16 −4, p = 0.0118.
  - Source: [Obscuro](https://arxiv.org/html/2506.01242v2)
- **Leaf-evaluation ablation** (the key number for this project):
  - Obscuro with a simple hand-crafted eval ("SE Obscuro") scored only 55.0% against ZS21, while full Obscuro scored 85.1% against ZS21.
  - In direct play, full Obscuro scored 81.9% against SE Obscuro over 1,000 games. This is the direction as extracted, and it is consistent with the ZS21 numbers.
  - Other ablations: purification off 70.2%, KLUSS off 58.0%, two-sided GT-CFR 53.3%.
  - Source: [Obscuro](https://arxiv.org/html/2506.01242v2)

**Reconnaissance Blind Chess** [MEDIUM]
- **Penumbra (DSMCP, NeurIPS 2021):** the clearest example of a **learned net over belief/observation features used as a leaf evaluator and prior** in a chess variant.
  - Network: ResNet with 10 blocks × 128 channels on 8×8, with 14 "headsets" (policy, value, SoonWin, SoonLose, PieceCount).
  - Input: a **synopsis** of 104 binary planes summarising a sample of ℓ = 128 possible boards.
  - Training: supervised on about 85.6k historical server games ("All" headset; 49.5k games from top players; 6.3k human games), 650k minibatches of 256 on 4× RTX 2080 Ti.
  - Use in search: the value head is the playout leaf evaluator and the policy head is the bandit prior. The policy heads also model the opponent inside a particle filter of 4,096 particles.
  - Speed: about 4,000 nodes/s (play hardware not stated).
  - Result: won the 2020 official RBC competition against 33 programs.
  - Elo (own eval): PenumbraMixture 1747 ± 11, a StrangeFish-like bot 1528, **network without search 1376**.
  - Source: [DSMCP](https://ar5iv.labs.arxiv.org/html/2110.01810)
- **NeurIPS 2022 RBC tournament** (18 bots, 9,180 games). Source for all points below: [Gardner et al. 2023, PMLR v220](https://proceedings.mlr.press/v220/gardner23a.html)
  - Bayes Elo standings:
    1. StrangeFish2: 1762
    2. Fianchetto: 1644
    3. Kevin: 1623
    4. Châteaux (Penumbra's successor): 1621
  - StrangeFish2 had a winning record against every bot and 68 more wins than the runner-up.
  - **StrangeFish2:** tracks all possible opponent positions and chooses senses and moves by maximising expected outcome with **Stockfish plus hand-tuned value heuristics**. It uses prioritised subsampling when time is short and no custom NN.
  - **Fianchetto:** built on StrangeFish, with **Lc0** used to model the opponent-board distribution.
  - **Kevin:** a ResNet+LSTM opponent model imitation-learned from StrangeFish2 logs, with Stockfish for evaluation.
  - **Châteaux:** the DSMCP network trained on about 600k online games.
  - Non-transitive cycles appeared (Fianchetto > Kevin > Châteaux > Fianchetto).

**Dark Hex / Phantom Go / Phantom TTT** [WEAK–MEDIUM]
- MAPLE (May 2026): aggregates policy and value evaluations from several sampled worlds inside one AlphaZero tree. It reports **+291 Elo in Phantom Go and +136 Elo in Dark Hex** over a PIMC-based AlphaZero baseline (abstract only). — [arXiv 2605.24139](https://arxiv.org/abs/2605.24139)
- AlphaZe\*\* (PIMC plus AlphaZero) reports learning results on Hex and DarkHex; no Dark Hex win rates were retrieved. — [Frontiers 2023](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10213697/)
- On 3x3 Dark Hex and Phantom TTT, PPO/MMD ≥ the other methods on exploitability. — [arXiv 2502.08938](https://arxiv.org/html/2502.08938v3)

**Kriegspiel** [WEAK, old]
- Ciancarini & Favini (IJCAI 2009): MCTS with little domain knowledge beat the strongest known minimax Kriegspiel player. — [IJCAI 2009](https://ijcai.org/proceedings/2009/86)
- No 2020s learned or self-play Kriegspiel results were found.

### Inferences
- In chess-like hidden-information games, **a strong perfect-information evaluator applied to sampled boards** (Stockfish in Obscuro, StrangeFish2, Kevin; Lc0 in Fianchetto) has so far beaten or matched **learned evaluators over belief features** (Penumbra/Châteaux). Penumbra is the only top learned-evaluator RBC bot, and it was trained on fewer than 100k–600k games.
- Obscuro's ablation shows that **leaf-eval quality is worth roughly 30 percentage points of score** against a fixed opponent (55% → 85%). The evaluator is therefore one of the highest-leverage components in an Obscuro-style FoW bot.
- Search matters a great deal on top of a learned net. In RBC the network alone sat about 370 Elo below the network plus search (1376 vs. 1747).

### Gaps
- No published FoW/dark-chess agent with a self-play-learned value function was found. Obscuro explicitly leaves this as future work.
- No Kriegspiel neural results were found.
- Dark Hex / Phantom Go competition reports with numbers were not found.
- Penumbra's play hardware and the CPU cost of its network are not reported.

---

## 4. Learned value nets / policies over observation histories or belief features as leaves or priors: sizes and inference costs

### Takeaway
There are documented examples of history- or belief-conditioned nets used inside search. The most relevant are:
- **Penumbra:** a 10×128 ResNet over belief-synopsis planes, used as leaf value and prior.
- **Ataraxos:** a 6–15M-parameter transformer move net with a last-32-moves history, plus a 57M belief net, used as rollout policy, value and prior, with one MMD step.
- **Student of Games:** a PBS-conditioned value net.
- **MAPLE:** multi-world AlphaZero evaluation.

Sizes range from roughly 1–15M parameters. None of these works reports CPU inference latency.

### Cited Findings
- Penumbra: a 10-block, 128-channel ResNet with an 8×8×104 synopsis input. It used inference batches of 256 and ran at about 4,000 nodes/s. — [DSMCP](https://ar5iv.labs.arxiv.org/html/2110.01810)
- Ataraxos: move net with 14.7M parameters (classic) or 6.1M (Barrage), and a 57M belief net. Its input history is the last 32 moves plus per-piece event channels. Search ran on an H100. — [Ataraxos](https://arxiv.org/html/2511.07312)
- DeepNash: U-Net ResNet, input including the last 40 moves, no search. — [DeepNash](https://arxiv.org/html/2206.15378v1)
- Rudolph et al. found a **3-layer, 512-unit MLP** sufficient for the deep-RL baselines on games with 6–27M infostates. — [arXiv 2502.08938](https://arxiv.org/html/2502.08938v3)
- Kevin (RBC): a ResNet+LSTM over OpenSpiel RBC observation tensors, used as an **opponent-action predictor** to weight possible histories, with Stockfish evaluating boards. It finished 3rd (1623 Elo). — [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a.html)
- Obscuro achieved superhuman FoW play with only a 6-core desktop CPU and Stockfish eval. — [Obscuro](https://arxiv.org/html/2506.01242v2)

### Inferences: what a CPU-feasible learned leaf evaluator for FoW chess could look like
These are design inferences drawn from the analogues above, not sourced facts.

- **Two candidate roles:**
  - **(a) Value over a sampled full board (perfect-information value).** This is the drop-in for Stockfish/handcrafted eval in an Obscuro/GT-CFR search, and it is the lowest-risk option.
  - **(b) Value over the observer's infostate features**: visible squares, last-seen enemy positions and their age, capture history, and belief marginals per square/piece type (for example from an existing belief net). This is Penumbra-like. It is useful for pruning or ranking root moves and as a prior, but RBC evidence suggests it alone does not beat sampled-board engine evaluation.
- **Size for 2 cores at 3–6 s per move:** a GT-CFR search that evaluates thousands to tens of thousands of leaves per move needs roughly **≤ 50–200 µs per leaf**. That points to either:
  - an NNUE-style net (sparse piece-square input, about 256-wide accumulator, incremental updates; CPU cost on the order of microseconds); or
  - a small CNN or MLP (for example 4–6 residual blocks × 32–64 channels, or a 2–3 layer MLP of 256–512 units; about 0.1–1M parameters) evaluated in batches through ONNX Runtime.

  A 10×128 Penumbra-size ResNet or a 15M-parameter transformer is probably only affordable as a root or prior evaluator, called on the order of 10–100 times per move.
- **Training data:**
  - Self-play games of the existing bot provide states, with labels from game outcomes. This is cheap, and generals.io and Ataraxos show that plain PG/value self-play works at the scale of 4–16 GPUs for one week.
  - Alternatively, **distil the current search's root values** (AlphaZero-style targets) or a deeper Stockfish eval on the sampled true board.
  - Penumbra's evidence is that about 50–600k games of supervised data are enough to train a competitive evaluator of this size.
- **Regulariser lesson:** if the network is also used as a policy prior, Ataraxos shows that keeping a reverse-KL anchor to the prior inside search is critical.
- **Expected payoff:** Obscuro's eval ablation (about 30 points of score) bounds how much a better evaluator can matter. A learned evaluator must beat the existing handcrafted or Stockfish-style eval *in the FoW context* (where king safety under uncertainty and exposure matter) to be worth its cost.

### Gaps
- No source reports CPU latency for any of these networks.
- No FoW-chess-specific learned evaluator has been published; this is untested territory.
- There is no direct comparison of "learned infostate value" against "Stockfish on sampled boards" inside the same imperfect-information search for chess variants. The RBC tournament comparison is confounded by differences between bots.

---

## 5. Summary table: method, compute, strength, and 2-core CPU feasibility

| Method | Training compute | Play-time compute | Best large-game strength | 2 CPU cores, 3–6 s/move? |
|---|---|---|---|---|
| DeepNash (R-NaD, no search) | about 1,024 TPU nodes × 2–3 months, est. $3–4.5M ([Ataraxos](https://arxiv.org/html/2511.07312)) | 1 forward pass | Gravon 84% (42/50), top 3; 97–100% vs. bots ([DeepNash](https://arxiv.org/html/2206.15378v1)) | Forward pass yes; training not reproducible on one workstation |
| Ataraxos (PG/MMD self-play + belief net + 1-step MMD search) | 16 H100 × 1 week + 4 H100 × 4 days, < $8k | 1,000 rollouts × 40 ply on an H100, 1.26 s | 15-1-4 vs. world champion; Barrage policy-only beat #1 26-21-3 | Policy-only yes; full search no (would need a far smaller net and budget) |
| Generals.io PG self-play | 4 GPUs × 7 days ([arXiv 2606.23348](https://arxiv.org/abs/2606.23348)) | policy forward | #1 ladder; 189–67 vs. top human | Likely, policy only (size not reported) |
| Student of Games (GT-CFR + PBS value net) | about AlphaZero-scale TPU | up to 10M simulations | 55% vs. PimBot; +7 mbb/h vs. Slumbot ([SoG](https://ar5iv.labs.arxiv.org/html/2112.03178)) | No |
| P2SRO | not reported | policy | 71% avg vs. Barrage bots ([P2SRO](https://ar5iv.labs.arxiv.org/html/2006.08555)) | Policy yes; weak evidence |
| NFSP | n/a | policy | "approached" SOTA in limit hold'em ([abstract](https://arxiv.org/abs/1603.01121)) | Yes, but weak |
| ESCHER / DREAM | n/a | policy | ESCHER >90% vs. DREAM/NFSP in dark chess ([ESCHER](https://www-mit-edu.ezproxyberklee.flo.org/~gfarina/2023/escher_iclr23/2206.04122.pdf)) | Yes, but agents are weak and uncompared to search bots |
| MMD / PPO | small runs (CPU) | policy | best exploitability on Dark Hex 3 / PTTT ([2502.08938](https://arxiv.org/html/2502.08938v3)) | Yes |
| Penumbra (supervised net + MCTS over synopses) | 4× 2080 Ti, 650k × 256 minibatches | about 4k nodes/s | won RBC 2020; 4th in 2022 (1621 vs. StrangeFish2 1762) | Plausible with a smaller net (inference) |
| Obscuro (no learning; Stockfish leaf) | none | 6-core desktop at 3+2 | 16-4 vs. #1 FoW human | Close: it used 6 cores, versus our 2 |

### Inferences
- The highest-evidence path that fits the arena constraints is to keep Obscuro-style real-time search and improve the leaf and prior. The candidates, in rising cost and risk:
  1. A stronger perfect-information eval on sampled boards.
  2. A small, distilled, NNUE- or MLP-sized learned eval trained on self-play outcomes or search values.
  3. A learned infostate policy prior with a reverse-KL anchor.
- Full DeepNash/Ataraxos-style RL is affordable on one GPU only at reduced scale, and no evidence covers FoW chess specifically.

### Gaps
- No public FoW-chess self-play RL result exists.
- Inference costs for all networks above are unreported on CPU, and must be measured locally before committing.
