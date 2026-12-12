# Learning-based approaches for a FoW chess bot: self-play, population training, and learned value/policy networks over information states

Scope note: this file does not repeat material already in `research_notes/Imperfect information game bot strategies/`. That folder covers DeepNash's game results and deployment heuristics, ReBeL/SoG mechanics and compute, Penumbra's belief, search and ablations, Obscuro/ZS21, and the Bertram 2024 board-weighting net. Those items appear here only in one line where the comparison needs them. New primary sources read for this file:
- Ataraxos (Sokota et al. 2025, superhuman Stratego for under $8k)
- "Reevaluating Policy Gradient Methods" (Rudolph et al., ICLR 2026)
- AlphaZe** (Blüml et al. 2023)
- P2SRO, XDO, NFSP
- AlphaStar blog
- Penumbra's network-training section
- PerfectDou, Suphx, Baisero & Amato (asymmetric critics), Boney et al. (oracle imitation)
- Our own CPU benchmark of `belief/B.onnx`

Flag legend used below: **[IMITATES]** = learns from other players' moves; **[OPP-MODEL]** = depends on a model of a specific opponent population; **[SELF-PLAY/EQ]** = learns only from its own games, aiming at an equilibrium; **[OUTCOME]** = trained on game results.

---

## Q1. Population and self-play methods (NFSP, PSRO, P2SRO, XDO, R-NaD, MMD, AlphaStar league): how they avoid cycling and exploitability, compute, and the smallest successful large-board-game instance

### Takeaway
The smallest-compute success in a large board game is now Ataraxos (Stratego, Nov 2025). It is not PSRO or a league. It is plain self-play policy-gradient learning with magnetic-mirror-descent-style regularization: a reverse-KL to a uniform "magnet" policy, annealed over training, with damped updates. It was trained on 16 H100s for 1 week plus 4 H100s for 4 days, for under $8,000. DeepNash used an estimated $3–4.5M for the same game. A 2025 benchmark with exact exploitability also found that tuned generic policy gradient (PPO, MMD, PPG) matched or beat NFSP, PSRO, ESCHER and R-NaD. Population methods (PSRO, P2SRO, XDO, leagues) avoid cycling by best-responding to a growing mixture of past policies. That costs one RL training run per population member, and their authors call them "very compute-intensive". For a single-GPU budget, regularized self-play (MMD/magnet-KL plus entropy) is the recipe the evidence supports.

### Cited Findings
**Ataraxos (Sokota, Vinitsky, Hu, Kolter, Farina, arXiv 2511.07312, Nov 2025): the smallest successful large-game instance** [SELF-PLAY/EQ, OUTCOME]
- Two coupled self-play processes, one learning setups and one learning moves. Data comes from sampling the policy networks with no search. Search-based self-play was tried, but "the slowdown on data generation... outweighed potential benefits." — [arXiv 2511.07312](https://arxiv.org/html/2511.07312v1)
- Anti-cycling and anti-collapse: the setup net gets a max-entropy term. The move net gets a reverse KL toward a "magnet" policy (pick a movable piece uniformly, then a legal move uniformly). Coefficients are annealed on separate power laws: too fast "collapsed the entropy of the model", too slow left play underdeveloped. Update size is bounded by reverse KL to the data-collection policy, PPO clipping at 0.2, gradient-norm clipping and an annealed Adam learning rate. The authors call the principle "dynamic damping": strong regularization and aggressive updates while the policy is weak, weak regularization and small updates once it is strong. They state that this avoids "cyclical, divergent, or chaotic dynamics" from imperfect information. — [arXiv 2511.07312](https://arxiv.org/html/2511.07312v1)
- Advantage targets: λ-returns with λ=0.5 for advantages and 0.8 for outcome probabilities. For moves, only samples with |advantage| at or above the 0.75 quantile (and ≥0.01) are trained on. This cut wall-clock per iteration about 2.5× and improved sample efficiency and asymptotic strength. — [arXiv 2511.07312](https://arxiv.org/html/2511.07312v1)
- Ablation: removing the reverse-KL-to-magnet term dropped Elo from 2095 (policy only) to 1733. — [arXiv 2511.07312, Table 17](https://arxiv.org/html/2511.07312v1)
- Compute: final run on 16 H100s for 1 week (setup and move nets), then the belief net on 4 H100s for 4 days. "Such a run costs less than $8,000 at current prices." The authors estimate DeepNash at "$3,000,000 to $4,500,000" (1,024 TPUv3 nodes for 2–3 months). A custom CUDA C++ simulator ran about 10M state updates/s on one H100 with the replay buffer on GPU. bfloat16 sped self-play about 3×. — [arXiv 2511.07312](https://arxiv.org/html/2511.07312v1)
- Results: 15W-1L-4D (85% effective) against Pim Niemeijer, the strongest Stratego player, over 20 paid games. 38W-2L (95%) at a public demo at the 2025 World Championship. — [arXiv 2511.07312](https://arxiv.org/html/2511.07312v1); [MIT News](https://news.mit.edu/2026/game-playing-ai-stratego-new-champ-0930)

**Reevaluating policy gradient for imperfect-information games (Rudolph et al., arXiv 2502.08938, ICLR 2026)**
- Exact exploitability on 3×3 Dark Hex, Abrupt Dark Hex, Phantom Tic-Tac-Toe, its abrupt variant, and Liar's Dice variants (6–27M infostates). Over 5,600 runs (7,000 total, "over 345,000 CPU hours"), each 10M steps on a 3-layer, 512-unit MLP. — [arXiv 2502.08938](https://arxiv.org/html/2502.08938v3)
- "NFSP, PSRO, ESCHER, and R-NaD fail to outperform the generic PG methods (MMD, PPO, PPG)." ESCHER was "uniformly noncompetitive". PSRO was "largely noncompetitive", with only sporadic success on DH3. NFSP and R-NaD sometimes matched PG but "typically underperformed". The PG methods used more entropy regularization than is usual in single-agent RL (following Sokota et al. 2023). — [arXiv 2502.08938](https://arxiv.org/html/2502.08938v3)
- Caveats: five small games, one variant per algorithm family, and a 10M-step budget. The authors do not claim the PG hypothesis is established. — [arXiv 2502.08938](https://arxiv.org/html/2502.08938v3)

**MMD (Sokota et al., arXiv 2206.05825, ICLR 2023)**
- Mirror descent with an added proximal "magnet" regularizer. It matches CFR in tabular settings and, as a deep self-play RL algorithm, reduces approximate exploitability in 3×3 Abrupt Dark Hex and Phantom Tic-Tac-Toe. It converges to a quantal-response (regularized) equilibrium, and annealing the regularization approaches Nash. — [arXiv 2206.05825](https://arxiv.org/abs/2206.05825)

**NFSP (Heinrich & Silver 2016)**
- Combines fictitious self-play with deep RL. In Leduc it "approached a Nash equilibrium, whereas common reinforcement learning methods diverged." In Limit Hold'em it "approached the performance of state-of-the-art, superhuman algorithms." — [arXiv 1603.01121](https://arxiv.org/abs/1603.01121)

**PSRO family**
- P2SRO (McAleer et al., NeurIPS 2020) parallelizes PSRO with "a hierarchical pipeline of reinforcement learning workers, each training against the policies generated by lower levels." It provably converges to an approximate Nash equilibrium, while DCH and Rectified PSRO "fail to converge even in small games." — [arXiv 2006.08555](https://arxiv.org/abs/2006.08555)
- P2SRO on Barrage Stratego, after 820,000 episodes: 71% average win rate vs existing bots (Asmodeus 81%, Celsius 70%, Vixen 69%, Celsius1.1 65%). The best-response oracle is discrete Soft Actor-Critic (RLlib). Barrage compute is not reported. The broader-impact section says the methods "are very compute-intensive when applied to large games." — [ar5iv 2006.08555](https://ar5iv.labs.arxiv.org/html/2006.08555)
- XDO (McAleer et al., NeurIPS 2021) mixes population strategies at every infostate rather than only at the root. It reaches approximate Nash in iterations linear in the number of infostates, where PSRO can need exponentially many. Tabular XDO on modified Leduc reached more than 11× lower exploitability than CFR and more than 82× lower than PSRO/XFP in the same time. Neural XDO beat PSRO on a large no-limit poker game. — [arXiv 2103.06426](https://arxiv.org/abs/2103.06426)
- In the 2025 exact-exploitability benchmark, PSRO was "largely noncompetitive" against tuned PG at a 10M-step budget (see above). — [arXiv 2502.08938](https://arxiv.org/html/2502.08938v3)

**AlphaStar league** [IMITATES, partly OPP-MODEL]
- Main agents try to beat everyone. Exploiter agents "focus on helping the main agent grow stronger by exposing its flaws." The league extends fictitious self-play (play against a mixture of all past strategies) to fight forgetting and rock-paper-scissors cycles. Imitation learning from human games gave the initial policy (better than 84% of players). Human opening statistics and distillation bias exploration toward human strategies. Final rank: above 99.8% of active Battle.net players. — [DeepMind blog](https://deepmind.google/discover/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/)

**R-NaD / DeepNash** (details in prior notes)
- Reward transform toward a regularization policy, dynamics run to a fixed point, the fixed point becomes the new regularizer. Ataraxos's magnet-KL is the single-loop, annealed version of the same idea. Cost estimate: $3–4.5M. — [arXiv 2511.07312](https://arxiv.org/html/2511.07312v1); [DeepNash arXiv 2206.15378](https://ar5iv.labs.arxiv.org/html/2206.15378)

### Inferences
- Two independent lines of evidence point the same way. The small-game exact-exploitability benchmark and the large-game Ataraxos result both say regularized single-population self-play (PPO/MMD plus entropy plus magnet KL) is the most compute-efficient way to approach an equilibrium. Population methods (PSRO/P2SRO/XDO/league) spend most of their compute on best-response training runs, which do not fit a single-GPU budget.
- The magnet-KL to a uniform-legal-move policy is especially natural for FoW chess. It keeps the policy mixed early, which matters in FoW, where deterministic openings get punished (Obscuro's Qa4/Nc3 example in prior notes). Annealing it is the knob that trades exploitability against strength. Removing it cost about 360 Elo in Ataraxos.
- None of these methods imitate other players. AlphaStar does (human imitation). P2SRO/XDO/NFSP/MMD/Ataraxos are pure self-play.
- Ataraxos's 10M state updates/s CUDA simulator was a key enabler. A python-chess FoW environment would be orders of magnitude slower. A self-play program for FoW chess needs a fast C++/vectorized simulator first. (This is inference: no FoW-specific simulator throughput was found.)

### Gaps
- No PSRO-family or league result on any chess variant was found.
- P2SRO Barrage compute and XDO's anytime curves were not reported in the pages read.
- Exact exploitability numbers per algorithm are only in Rudolph et al.'s figures, which were not extracted.
- AlphaStar's TPU counts and its league-vs-self-play ablations are in the Nature paper, which was paywalled.

---

## Q2. Learned agents for RBC, dark/FoW chess, Kriegspiel, Stratego, dark Hex, Phantom Go: architectures, training data, strength vs search bots, stated bottlenecks

### Takeaway
In the chess family, every learned agent that did well relied on search on top of the network. Every search-free learned agent was weak:
- Bertram 2022: supervised then PPO self-play, 1330 Elo, 27th on the RBC leaderboard.
- Penumbra without search: −370 Elo.

Penumbra's networks were trained purely by supervised imitation of arena games, including opponent-specific heads. No published deep-RL self-play agent exists for dark/FoW chess or Kriegspiel; Obscuro, the FoW state of the art, uses no learning. In Stratego, the gap closed only with massive compute (DeepNash) or very efficient self-play plus test-time search (Ataraxos). AlphaZero-style self-play with PIMC search (AlphaZe**) was competitive with specialist bots on 3 V100s, but lost over 80% to P2SRO.

### Cited Findings
**RBC**
- Bertram, Fürnkranz & Müller (IEEE CoG 2022): uses "only the observations". Supervised pretraining on public RBC game records [IMITATES], then PPO self-play. No search at play time. 1330 Elo, 27th on the leaderboard. Self-play "significantly improves" over supervised. — [arXiv 2208.02029](https://arxiv.org/abs/2208.02029)
- Penumbra/DSMCP network training [IMITATES, OPP-MODEL]:
  - Input: an 8×8×104 binary "synopsis" summarizing a subsample of ℓ=128 possible states. These are belief-summary features ("definitely/possibly" opponent piece locations, attackability, last capture) rather than a raw observation history.
  - Network: a 10-block, 128-wide ResNet with 14 headsets. Each headset has policy, value, SoonWin (win within 5 actions), SoonLose, and PieceCount heads.
  - Training: supervised on 85.6k RBC games (16.8M actions) plus 5k StockyInference games, on four RTX 2080 Ti GPUs. Vanilla SGD, batch 256, 650k minibatches, learning rate 5e-4. The Top headset reached 43.1% top-1 move accuracy, 73.4% top-5 and 82.4% winner accuracy. No engine or search values were used as targets.
  - Speed: about 4,000 nodes/s, with batched inference of 256.
  - Authors on bottlenecks: "How much is lost by collapsing infostates with synopses is unclear." A learned synopsis function might do better.
  
  — [Clark 2021, arXiv 2110.01810](https://ar5iv.labs.arxiv.org/html/2110.01810)
- Penumbra ablation (prior notes): network-only play 1376 vs 1747 Elo with search. — [Clark 2021](https://arxiv.org/abs/2110.01810)

**Dark/FoW chess and Kriegspiel**
- A search for deep-RL self-play agents for Kriegspiel or dark chess found none. The nearest are the RBC works above and a 2020 CTU bachelor's thesis that builds abstractions for Kriegspiel/dark chess, approximates Nash with modified CFR-D, and tests CNN value functions. — [Šesták 2020 thesis (CTU)](https://dspace.cvut.cz/bitstream/handle/10467/87779/F3-BP-2020-Sestak-Matej-evaluation_functions_for_imperfect_information_chess.pdf)

**Stratego**
- Ataraxos architecture [SELF-PLAY/EQ]:
  - Move net: encoder transformer, depth 8, width 384, 14.7M parameters. Its input is a 10×10 multi-channel information-state tensor: visible and hidden pieces, opponent-type probabilities, threats, evasions, captured pieces, causes of death, protection moves and starting positions, plus the last 32 moves. It outputs an outcome (W/D/L) distribution and move probabilities.
  - Setup net: a 12.6M-parameter autoregressive decoder.
  - Belief net: 57.1M parameters, trained by maximum likelihood of the opponent's hidden pieces on self-play trajectories, with dropout 0.2 "to generalize to out-of-distribution opponents such as humans".
  
  — [arXiv 2511.07312](https://arxiv.org/html/2511.07312v1)
- Ataraxos future work: for the belief model, "much stronger compute-normalized performance could be attained by interleaving spatial attention with either temporal attention or recurrent models". This did not carry over to RL because of runtime and memory costs. Search improvement is "ultimately bounded because it is mimicking a single update step", and they suggest knowledge-limited subgame solving (Obscuro's technique). — [arXiv 2511.07312, App. K](https://arxiv.org/html/2511.07312v1)
- AlphaZe** (Blüml, Czech, Kersting 2023) [SELF-PLAY/EQ]:
  - Training: AlphaZero-style self-play with no human training data (human setups used only as start positions). Loss: value MSE plus policy cross-entropy. Inputs are information-state planes: 30 for Stratego, including probability planes over opponent piece types, and 8 for DarkHex.
  - Test time: PIMC with per-world MCTS, averaging policies across samples ("PC-PIMC"). Barrage used 3 samples, and 3 beat 6 and 12; only 20 reversed the trend, which the authors attribute to strategy fusion.
  - Compute: 3 V100s. Barrage took about 16 days (40 epochs, more than 32M samples); DarkHex 11×11 took about 26 h.
  - Barrage results: average win rate 36% vs baselines at 800 nodes and 59.6% at 25k nodes (more than 70% excluding P2SRO). vs P2SRO: 4% (800 nodes) and 16% (25k nodes).
  - Stated limitations: strategy fusion, "strategy hopping" between moves from resampling, and no Nash convergence guarantee.
  
  — [Blüml et al., Frontiers in AI 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10213697/)
- P2SRO: 71% average vs Barrage bots (Q1). — [ar5iv 2006.08555](https://ar5iv.labs.arxiv.org/html/2006.08555)

**Dark Hex / Phantom TTT** (small 3×3 variants only, for exploitability research)
- MMD, PPO and others reach low exact exploitability with small MLPs (Q1). — [arXiv 2502.08938](https://arxiv.org/html/2502.08938v3); [arXiv 2206.05825](https://arxiv.org/abs/2206.05825)
- AlphaZe** on 11×11 DarkHex (above). — [Blüml et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10213697/)

### Inferences
- Ranking of evidence for "learned network adds strength in a chess-like hidden-information game":
  1. Network as policy prior or value inside a search (Penumbra +370 Elo over network-only; Ataraxos search +123 Elo over policy: 2218 vs 2095).
  2. Network alone: RBC 1330 Elo, mid-table.
- For our bot, a network should be a component inside the existing PIMC/alpha-beta pipeline (a leaf value, a move-ordering prior, or a risk head), not a replacement for it.
- Penumbra's good result came from imitation plus opponent identification, which the user excludes. Its "SoonLose" auxiliary head (predict losing within 5 actions) is outcome-based and needs no opponent imitation. It maps directly onto the FoW blunder problem (king-capture within 2–5 plies).
- AlphaZe** shows the cheap end of the curve: 3 V100s and about 2 weeks bought a self-play agent that beat specialist Stratego bots but lost badly to an equilibrium-style learner. For FoW chess, which has a stronger hand-built evaluator (Stockfish) than Stratego ever had, the bar for a learned agent to add value is higher.

### Gaps
- No Phantom Go learning paper was read. No paper reported a learned agent for full-size dark chess or Kriegspiel.
- Bertram 2022's network architecture and data size were not in the abstract, and the PDF was not readable here.

---

## Q3. Learned value functions over information states as leaf evaluators: how targets are produced, and gains over perfect-information evaluators

### Takeaway
Three target types appear in practice:
1. Game outcomes from self-play: Ataraxos, AlphaZe**, DeepNash.
2. Supervised game results from a corpus: Penumbra.
3. Privileged "oracle" information, used only in the critic or teacher during training: PerfectDou, Suphx, AlphaZe**'s TrueSight Learning.

A critic that sees the true state is known to be biased for a history-based policy (Baisero & Amato). Oracle-based training helped modestly in AlphaZe** (55–45) when restricted to early data generation. No source measured a learned information-state value against a Stockfish-on-sampled-boards evaluator in chess.

The key analytical point: regress an infostate-input net on Stockfish-of-true-board and it converges to E[V_perfect-info(s) | infostate]. That is exactly what PIMC averaging computes, so it inherits PIMC's "both sides will know" bias. Outcome targets avoid this.

### Cited Findings
- **Ataraxos** [OUTCOME]: the move net's value head predicts the outcome distribution with λ=0.8 returns. At test time it scores rollout endpoints: 1,000 rollouts × depth 40 from belief-sampled hidden configurations, values averaged per candidate move, then one tabular MMD update to pick the move. — [arXiv 2511.07312](https://arxiv.org/html/2511.07312v1)
- **AlphaZe** TrueSight Learning (TSL)**: uses the true world state only while generating training data, and only in early epochs. TSL+PC-PIMC beat plain PC-PIMC 55/100 in Barrage. In DarkHex, TSL trails early and leads after about 10 epochs, slightly stronger at convergence. — [Blüml et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10213697/)
- **PerfectDou** (NeurIPS 2022) [SELF-PLAY]: "perfect-training-imperfect-execution". The value net gets extra information (other players' cards) and the policy does not. Trained with PPO+GAE by self-play. Beats all existing DouDizhu AIs with far fewer samples than the prior state of the art. — [arXiv 2203.16406](https://arxiv.org/html/2203.16406v7)
- **Suphx** (Mahjong): "oracle guiding" is one of its techniques. It is rated above 99.99% of ranked Tenhou players. The abstract does not describe the mechanism. — [arXiv 2003.13590](https://arxiv.org/abs/2003.13590)
- **Baisero & Amato** ("Unbiased Asymmetric Reinforcement Learning under Partial Observability"): a common asymmetric actor-critic variant, a history-based policy with a state-based critic, has "fundamental issues which undermine the validity", introducing bias that limits "its ability to address partial observability". They propose an unbiased variant whose critic uses the history plus the state. — [arXiv 2105.11674](https://arxiv.org/abs/2105.11674)
- **Penumbra's value head**: supervised on game winners (82.4% winner accuracy). It was used inside playouts, but no isolated value-head ablation was reported. — [Clark 2021](https://ar5iv.labs.arxiv.org/html/2110.01810)
- **Obscuro** (prior notes): replacing Stockfish NNUE with a material plus visible-squares evaluator still beat ZS21 55%, but lost 18.1/81.9 to full Obscuro. In FoW chess, evaluator quality matters a lot, and Stockfish depth-1 is the evaluator that won. — [arXiv 2506.01242](https://arxiv.org/html/2506.01242)

### Inferences
- **Oracle targets reproduce PIMC.** Train an information-state value net with MSE on a Stockfish eval of the true board, over data drawn from real games. The minimizer is the posterior mean of the perfect-information value under the data's belief distribution. That is "average Stockfish over sampled worlds", done by a network. It is cheaper to evaluate but has the same over-optimism about information (strategy fusion, non-locality). It cannot learn that a position is bad *because* you don't know where the queen is.
- **Outcome targets** (self-play W/D/L, λ-returns) can learn information value, since the result reflects play under fog. They are noisier and need many more games. A practical hybrid used by Ataraxos-like systems: bootstrap from search values or λ-returns, not pure Monte Carlo outcomes.
- **Privileged information goes in the critic only.** Feed the true board to the critic during training (an asymmetric critic, ideally history plus state per Baisero & Amato). Never feed it to the deployed value or policy input. If the deployed value net is trained to regress the oracle value, see the first point.
- **Corpus outcome targets** (our arena games) are [OUTCOME] but implicitly [OPP-MODEL]: P(win | infostate) depends on how arena opponents play. This is milder than move imitation, but a value net trained only on the arena corpus will over-rate positions that exploit typical arena mistakes. Mixing in self-play games reduces this.
- **Our existing belief model** (trained on arena observation histories) is also implicitly [OPP-MODEL]: its posterior over boards reflects the arena population's move habits. Ataraxos trained its belief net on self-play and used dropout to generalize to humans. Retraining or fine-tuning ours on self-play games would make it opponent-agnostic in the same sense.

### Gaps
- No chess-family study compared a learned infostate value against Stockfish-over-sampled-boards at equal CPU.
- No quantitative oracle-guiding ablation numbers from Suphx or PerfectDou were extracted (abstract-level only).
- No source tested "SoonLose"-style auxiliary heads as a safety filter in isolation.

---

## Q4. Distilling search into a fast network (expert iteration / AlphaZero-style) in imperfect-information games: does it work, and what are the pitfalls?

### Takeaway
It works, with caveats. AlphaZe** (PIMC-MCTS targets, self-play) beat specialist Stratego bots, and SoG (sound GT-CFR targets, in prior notes) was strong but enormously expensive. The pitfalls are well documented:
- Distilling PIMC search distills strategy fusion. AlphaZe** found more samples could make play worse, plus strategy hopping.
- Distilling an oracle planner that sees the true board teaches actions the follower cannot justify from its own information.
- Search-generated self-play data is slow. Ataraxos abandoned it because the data slowdown outweighed the gains, and used search only at test time.

### Cited Findings
- **AlphaZe**: policy targets come from PC-PIMC search (MCTS per sampled world, policies averaged). 800 nodes per turn during training, 3 samples in Barrage and 12 in DarkHex. Strategy fusion: "a combined policy must work across all sampled worlds, which may be impossible", and more samples did not monotonically help. Strategy hopping: resampling between moves makes it "occasionally" unreliable. No convergence proof. — [Blüml et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10213697/)
- **Ataraxos**: "the slowdown on data generation [from search-based self-play] outweighed potential benefits". Test-time search is "mimicking a single update step" of the training algorithm (update-equivalence search), so training and test-time improvement share one objective. — [arXiv 2511.07312](https://arxiv.org/html/2511.07312v1)
- **Boney et al. 2020** ("imitating an oracle planner"): a planner with full state access plans and a follower imitates it from a few hundred battles (Clash Royale, Pommerman). The abstract does not discuss leakage pitfalls. — [arXiv 2012.12186](https://arxiv.org/abs/2012.12186)
- **SoG** (prior notes): "sound self-play" re-solves consistently with earlier searches during data generation. Determinization methods "are not guaranteed to converge to an optimal strategy." — [arXiv 2112.03178](https://arxiv.org/html/2112.03178v2)
- **Penumbra**: removing search cost about 370 Elo, so the network alone captured little of the search's strength. — [Clark 2021](https://arxiv.org/abs/2110.01810)

### Inferences
- **Leakage pitfall:**
  - Supervising a policy on "the move Stockfish picks on the true board" teaches clairvoyant moves, such as capturing a piece you can't see, or not defending against a threat that happens to be absent.
  - The net learns an average of these over its information state. That is the PIMC/strategy-fusion move, not a robust one.
  - Safe distillation targets are the move the *imperfect-information search* chose from the bot's own infostate. Our current PIMC search qualifies (it inherits PIMC biases but not true-board leakage), or the post-MMD-update policy, as in Ataraxos.
- **Distilling our own search is self-imitation, not imitation of others.** It satisfies the user's constraint. Distilling the top arena players' moves would not.
- **Cheapest win:** distill our current PIMC+Stockfish search into a small policy and value net, used as a move-ordering prior and a cheap value for more sampled boards. Then iterate expert-iteration-style, with self-play games from the bot itself as data. The bot's own search provides the improvement operator. The risk is reinforcing the search's existing biases, so outcome-trained value heads should be part of the loop.

### Gaps
- No imperfect-information expert-iteration study quantified the information-leak cost of true-board targets versus infostate-search targets.
- No chess-family expert-iteration result was found.

---

## Q5. Practical: CPU inference cost of small networks (ONNX/int8) on 2 cores, vs Stockfish-per-world evaluation

### Takeaway
Our own belief model is a small transformer over 64 squares, 3.3 MB fp32 / 0.95 MB int8. In an arena-like 2-CPU container under ONNX Runtime 1.24.4, it runs about 790 64-token sequence forwards/s int8 and about 520/s fp32 at batch 64 (1 denoising step). int8 gave about 1.5× here. Microsoft reports up to 6× on VNNI CPUs, and gains can vanish without dot-product instructions. Network policies are cheap when used once per move (Ataraxos policy-only play: 0.004 s/move on an H100), but rollout-based test-time search at Ataraxos scale (1,000 × 40 plies) would be about 2 orders of magnitude over our budget on CPU. Learned components must be small (a few hundred thousand to a few million parameters, conv or MLP over 8×8 planes), batched, and called hundreds to low thousands of times per move, not tens of thousands.

### Cited Findings
- **Local measurement** (`belief/results/bench_*_cpus2.md`, 200 calls per cell, cgroup CPUs 2, ORT 1.24.4, Python 3.14). Batch = total sequences; J=8 per view. p50/p99 for one `sample()` call:
  - int8, batch 64, T=1: 81/130 ms. batch 128, T=1: 166/209 ms. batch 64, T=4: 301/372 ms.
  - fp32, batch 64, T=1: 124/155 ms. batch 128, T=1: 252/322 ms. batch 64, T=4: 472/569 ms.
  - Init (session load plus warm-up): 0.52 s int8, 0.21 s fp32. Peak RSS 331 MB int8, 182 MB fp32.
  
  Model files: `belief/B.onnx` 3,294,755 bytes, `belief/B_int8.onnx` 946,063 bytes. — local files `/home/mrpotato/classes/6.7980/FogOfWar/belief/results/bench_int8_py3.14.10_ort1.24.4_cpus2.md`, `.../bench_fp32_py3.14.10_ort1.24.4_cpus2.md`
- **Arena runtime**: ONNX Runtime 1.24.2 (Python and native C/C++ SDK at `/opt/onnxruntime`), PyTorch 2.10 CPU, JAX CPU. "No GPUs are available." 2 physical cores / 4 hardware threads, 4 GiB memory. JIT and initialization must fit in the 15 s allowance. — local `/home/mrpotato/classes/6.7980/FogOfWar/README.md`
- **ONNX Runtime int8 speedups**:
  - Microsoft: "up to 6x" over ORT FP32 for three Hugging Face transformers on a VNNI machine, smaller on AVX2, with about 4× smaller models. — [Microsoft Open Source blog](https://opensource.microsoft.com/blog/?p=91533)
  - A cross-platform study found the int8 speedup depends on dot-product instructions (1.83× on Cortex-A76) and can be a slowdown without them. — [arXiv 2609.16085](https://arxiv.org/pdf/2609.16085)
- **Ataraxos timings**: policy sampling about 0.004 s/move. Search (1,000 rollouts × depth 40) about 1.26 s/move, both on one H100. — [arXiv 2511.07312, Table 17](https://arxiv.org/html/2511.07312v1)
- **Penumbra**: about 4,000 nodes/s with batch-256 inference on RTX 2080 Ti hardware. — [Clark 2021](https://ar5iv.labs.arxiv.org/html/2110.01810)
- **Obscuro**: Stockfish depth-1 MultiPV evaluations at leaves, about 1.07M nodes per search on a 6-core i5 at 3+2. The prior notes do not give a per-eval cost. — [arXiv 2506.01242](https://arxiv.org/html/2506.01242)

### Inferences
- **Budget arithmetic** (inference, assumes about 2–4 s/move of think time under 180+2 with typical game lengths):
  - A belief-sized transformer: roughly 1.5–3k forwards per move int8.
  - A smaller CNN/MLP value net over 8×8 planes (about 100k–500k params) should be several times cheaper per forward. That is an extrapolation, not measured; benchmark it with `belief/bench.py`'s harness.
  - Stockfish's static (NNUE) eval and shallow searches run in a native engine at far higher rates per core. A learned net will not replace Stockfish as the per-world tactical evaluator on throughput. Its value is in what Stockfish cannot give:
    - information-state value (fog risk, king exposure under uncertainty)
    - a move prior to prune candidates before per-world Stockfish calls
    - an outcome-calibrated blend weight
- **Batch heavily.** Latency per call is roughly linear in batch beyond about 16, with fixed overhead about 10–25 ms. A few large batched calls per move beat many small ones.
- **Prefer the native C++ ORT SDK** (or C++ inference embedded in `bot/cpp_search`) for in-search calls, so Python overhead does not dominate.
- **int8 gave only about 1.5× locally.** That suggests the arena host may lack VNNI or the model is overhead-bound. Measure on arena-like hardware before counting on int8 gains.

### Gaps
- No primary source for Stockfish nodes/s per core or NNUE eval cost was read this session, so the per-world comparison is qualitative.
- The arena CPU model (AVX2 vs AVX-512/VNNI) is unknown.
- No measurement exists for a small CNN value net in our container.

---

## Q6. Assessment: what could be trained offline on one RTX 4070 and run within 180 s + 2 s, 2 CPU cores, 15 s init, zip submission, no network

### Takeaway
Feasible, ranked by expected value per effort:
1. An outcome-trained information-state value/risk head (W/D/L plus "lose within k plies"), trained on self-play games from our own bot plus the arena corpus, used inside the existing search as a blend term or safety filter.
2. Distillation of our own PIMC search into a small policy prior for candidate pruning (self-imitation, not imitation of others).
3. Fine-tuning the belief model on self-play to reduce opponent dependence.
4. A small-scale Ataraxos recipe (PPO/MMD self-play with a uniform-legal-move magnet KL, annealed), but only after building a fast C++ FoW simulator.

Item 4 is a multi-week project on one GPU. The only comparable success used about 3,000 H100-hours, so expect a weaker policy that would serve as a prior or value net inside search, not a standalone player. PSRO/league methods are out of scope on this budget.

### Cited Findings
- Smallest successful large-game self-play run: about 3,000 H100-hours, under $8k, with a 10M-states/s GPU simulator. — [arXiv 2511.07312](https://arxiv.org/html/2511.07312v1)
- AlphaZero-style self-play with PIMC on 3 V100s for about 16 days beat specialist Stratego bots but not P2SRO. DarkHex 11×11 took about 26 h. — [Blüml et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10213697/)
- Generic PG with entropy regularization matched or beat NFSP, PSRO, ESCHER and R-NaD at 10M steps with small MLPs. — [arXiv 2502.08938](https://arxiv.org/html/2502.08938v3)
- Removing the magnet-KL regularizer cost about 360 Elo in Ataraxos. — [arXiv 2511.07312](https://arxiv.org/html/2511.07312v1)
- Search-free learned agents in RBC: about 1330–1376 Elo, far below search bots. — [arXiv 2208.02029](https://arxiv.org/abs/2208.02029); [Clark 2021](https://arxiv.org/abs/2110.01810)
- Arena: CPU-only, ORT/PyTorch/JAX available, 15 s init, 4 GiB. Our belief model loads in 0.2–0.5 s. — local `/home/mrpotato/classes/6.7980/FogOfWar/README.md`, `belief/results/`

### Inferences
- **Compute scaling (rough, no source for 4070 vs H100 throughput):** one consumer GPU for 2–3 weeks is on the order of 1–2% of Ataraxos's H100-hours in raw throughput. Expect a much smaller network and fewer games. That rules out matching Ataraxos-level policy quality. It does not rule out a useful value/risk head, which needs far fewer samples than a full policy.
- **Data generation is the bottleneck, not the GPU.** Self-play games from our current bot run at arena speed on CPU, so with 16 local cores only thousands of games per day are realistic. That is enough for a value/risk head with targets bootstrapped by search values, but not for policy-gradient RL from scratch. RL from scratch needs a cheap policy-only self-play loop: network sampling, no Stockfish, a C++ simulator.
- **Opponent-agnostic recipe consistent with the user's preferences:**
  - (a) Generate games by self-play of the current bot, plus self-play of the learned policy once it exists.
  - (b) Targets: game outcome (λ-return over the bot's own search values) for value, and P(king captured / lose ≥ X material within k plies) for risk. Use the true board only in an asymmetric critic or for labelling these *future events*, never as input.
  - (c) Inputs: the observation history features the belief model already uses, plus belief summaries (a Penumbra-style synopsis: definitely/possibly-occupied planes and attack maps from sampled boards).
  - (d) Deploy as a leaf/blend term and a pre-filter in the existing PIMC.
  
  None of this imitates other players. Outcome labels from the arena corpus add a mild implicit opponent model, so weight self-play data more heavily.
- **Things to avoid:**
  - Regressing a deployed infostate net on Stockfish-of-true-board as the "learned value". It just re-learns PIMC.
  - Supervising a policy on true-board-best moves (leakage).
  - Population methods (PSRO/P2SRO/XDO/league), which multiply compute by population size.
  - Using a raw equilibrium policy without purification or thresholding (see the DeepNash/Obscuro notes in the prior folder).
- **Runtime fit:**
  - Ship the ONNX models in the zip, load in under 1 s, and warm up within the 15 s init.
  - Keep in-search calls batched (64–256) and capped at about 1–3k forwards per move, depending on model size.
  - Use int8 only if measured faster on arena hardware.

### Gaps
- No published FoW-chess self-play training run exists to calibrate how many games a useful value head needs.
- RTX 4070 training throughput vs H100 was not sourced.
- No measured game-length distribution for our arena was checked to pin the per-move time budget. This could be computed from the local corpus in `data/`.
