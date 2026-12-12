# Seeing Through the Fog Is Not Enough: What We Learned Building a Fog-of-War Chess Bot

**Team "baby there's no plane":** Harrison Liang, David Coll, Christine Onianwa
6.7980 Fall 2026, final project report (draft v1)

---

## Abstract

We built a Fog-of-War (FoW) chess bot with three stages:
- an exact tracker of every board consistent with what we have seen;
- a masked-diffusion model that weights those boards by how likely they are;
- a planner that samples boards, searches each one and averages the results (Perfect Information Monte Carlo, PIMC).

The first two stages worked:
- The tracker never excluded the true board once a sound fallback was added (0 failures in 1.19M decisions).
- The belief model reached 0.28 bits per hidden square on teams it had never seen, against 0.85 for a frequency baseline.

The bot itself plateaued. After the first two days, none of our 15 later arena versions measurably improved our score, and we finished at Elo 1574 (43rd of 59 student teams; snapshot Dec 11, refresh after the deadline). This report explains why. On 1,074 real positions, giving our planner the true board cut its blunder rate from 10.7% to 3.9%. Making sure the true board was among the candidate boards, or giving it extra weight, did not help at all. In a pre-registered follow-up, replacing our value wrapper with plain Stockfish averaged over the same boards helped only slightly (8.9%), and not at all in positions still in play. Yet the same plain average with 25% weight on the true board fell to 4.1%. Our planner's choice layer was discarding information that a plain average would have used. We spent most of our effort patching individual mistakes with penalty terms. These failed for a measurable reason: the search's misjudgement (~800 cp) was an order of magnitude larger than any penalty (50-100 cp). They were also accepted or rejected on self-play matches too small to tell them apart: 3 of 35 were significant. A rebuilt bot based on worst-case risk and equilibrium search (GT-CFR, after Obscuro) beat all our earlier versions in local games. That suggests the decision rule, not the information, was the bottleneck.

## 1. Team and contributions

- **Christine Onianwa: board enumeration and tracking.** The exact set of boards consistent with our observations (Python, then C++), and the later high-capacity enumeration (300k cap, path weights, 2x faster updates).
- **Harrison Liang: belief modelling.** The masked-diffusion belief model: data pipeline from 30k arena replays, training, capture-mark features, tracker-constraint inputs, ONNX/int8 deployment and evaluation. Also the likelihood-ordered tracker cap, the mistake diagnostics comparing us with top teams, and the rebuilt bot with GT-CFR (Section 5.6).
- **David Coll: solving and decision-making.** The PIMC planner and its C++ search kernel, the Stockfish evaluator, the risk terms, belief temperature and world selection, every arena release from v2 to v18, and most self-play A/B tests.

We first submitted on Dec 1. Most of the work happened between Nov 25 and Dec 10, and the arena reflects that: 19 versions in 11 days.

## 2. The problem and how the course framed it

FoW chess is chess in which each player sees only the squares their own pieces can move to. A game is won by capturing the king, since there is no check rule. The arena plays 180 s + 2 s per move, so a bot has roughly 1-5 s per decision.

**Game-theoretic view (L07).** FoW is a two-player zero-sum extensive-form game with imperfect information and perfect recall. Our *information set* at a decision is the set of boards consistent with every observation so far. A good policy must be good *across* that set, and it must account for what the opponent does not know about us (the L07 principle that one should "think about what the opponents don't know about you").

**Two families of methods.** The course taught regret minimisation in extensive-form games: CFR and CFR+ (L08), and deep or decision-time variants (L09, ReBeL, Student of Games, Obscuro). These compute strategies that are good in expectation against a best-responding opponent. The cheaper and older approach is PIMC: sample boards from the information set, solve each sampled board as if it were perfect-information chess, and average the move values. PIMC is known to fail in two ways:
- *strategy fusion*: it assumes it could play a different move on each board, though it cannot tell the boards apart;
- *non-locality*: it ignores what the opponent knows.

It has nevertheless done well in some imperfect-information games. We started with PIMC because it lets a strong chess engine do the heavy lifting, and moved to equilibrium search late (Section 5.6).

**Calibration (L15)** turned out to matter in a specific way (Section 5.2): the belief setting that gave the best-calibrated probabilities was not the one that gave the best decisions.

## 3. How we evaluated, and how much to trust each method

We used four kinds of evidence, which differ greatly in reliability.

1. **Arena games** (1,496 games over 19 versions): real opponents, but each version faced a different and strengthening field.
2. **Local self-play A/B matches** between two versions of our bot, usually 12-24 games at 60+1 or 180+2. These drove almost every ship/reject decision from v10 to v18.
3. **Position benchmarks.** Fixed sets of real arena positions (667 from v14, 1,074 from v11, 1,008 from the top 8 teams). Each move is graded by Stockfish 19 on the *true* board (150k nodes; a move that lets the king be captured counts as lost). Our main metric is the **blunder rate**, the share of moves whose regret against the judge's best move is at least 300 cp (about a minor piece). Comparisons are paired by position, with bootstrap 95% CIs.
4. **Corpus analysis** of 31k public arena replays, comparing ourselves with other teams *against opponents of matched strength* (1400-1750 Elo). This matters because top teams' recorded games are mostly against ~2100-rated opponents.

**What we learned about our own evaluation.** We re-checked the A/B matches we had logged:
- Of 35 matches, **3 were significant at p < 0.05** (two-sided binomial test on decisive games). About 1.75 would be expected by chance even if no change did anything.
- Self-play matches also did not predict the arena. The build that passed its A/Bs as "v13" went 8-20 in the arena.
- Position replays with wall-clock budgets were noisy too: re-running the same bot on the same 667 positions with the same seeds changed 41% of its moves.
- Selecting positions *because* the bot erred there inflates any re-test. In one check, 70% of "fixed" mistakes would also have flipped under a fresh run of the unchanged bot.

For these reasons, the verdicts below rest on position benchmarks and corpus analyses wherever possible. Small A/B results are reported as "no detectable difference" unless significant.

## 4. Pipeline overview

Each move passes through the same stages:
1. **Tracker**: the exact set S of consistent boards.
2. **Belief**: a weight per board.
3. **Sampling**: which boards the planner looks at.
4. **Evaluator and search**: the value of each move on each board.
5. **Choice**: combining values across boards, including risk terms.
6. **Time**: the budget for the move.

*[Figure 1: pipeline diagram with the strategy family of Section 5 marked at each stage.]*

## 5. What we tried, why, and whether it helped

### 5.1 Tracking the information set (Christine)

**What.** Starting from the initial position, the tracker expands every board by every opponent move consistent with the next observation and discards boards that contradict it. To bound memory and time, the set was capped at 100k boards. Above the cap, a uniform random subset was kept.

**What we learned.** The cap was a silent, serious bug.
- Black carries one extra unknown opponent move, so its opening sets are ~10x larger.
- A uniform cut kept the true board with probability 1536/|S| at the planner's scoring cap. The *tracker's* cap compounds this: once the true board is dropped it never returns.
- Measured on our own games, the true board was missing in 13-16% of decisions (20-30% in moves 11-40).

**Fixes, all better:**
- **Belief-guided selection** (keep the most likely boards rather than a random subset): retention of the true board rose from 66/26/11% to 96/91/77% at |S| = 1.5-4k / 4-10k / 10-20k. It also explained black's 36% vs white's 70% local score.
- **A likelihood-ordered tracker cap**: truth loss fell from 10.4% to 0.8% (white).
- **A relaxed per-piece tracker** that over-approximates the set and therefore never loses the truth: 0 failures on all 13,751 downloaded arena games, both sides (1.19M decisions), and only modestly looser (~30 vs ~24 possible squares per hidden piece in the middlegame).

**Did retaining the truth improve play?** Not measurably by itself. On 1,074 positions, guaranteeing the true board was among the planner's candidates changed v11's blunder rate by -0.2 pts [-1.8, +1.4] (Section 6). Accurate tracking was necessary, but the planner could not exploit it.

### 5.2 Belief: a masked-diffusion model (Harrison)

**What.**
- A 0.81M-parameter transformer trained as a masked discrete diffusion model (MDLM) on 19,263 arena games from 50 teams.
- It predicts the contents of every unseen square from our observation history. *Capture marks* record where we lost a piece.
- At play time it scores boards in the tracker's set. Deployed as int8 ONNX: under 1 MB, ~0.2 s per batch on 2 CPUs.

**Result as a model: much better than the baselines.** On 4,938 test games from five teams never seen in training:

| Model | Bits per hidden square (ELBO) | True-board log-lik. (bits/sq) | Accuracy |
|---|---|---|---|
| Diffusion + capture marks | **0.271** [0.269, 0.274] | **0.281** | 0.889 |
| Diffusion, no capture marks | 0.288 | 0.296 | 0.885 |
| Frequency prior (ply x square) | 0.848 (one-step) | – | – |
| Last-seen | 1.630 (one-step) | – | – |

Calibration error was at most 0.005 for every class (*Figure 2*). Capture marks and more data (17k → 30k games) each helped.

**Result in the bot: better predictions did not lead to better decisions.**
- *Temperature (L15).* Flattening the belief (T = 3) maximised the true board's log-likelihood, but the planner then sampled implausible boards. The sharper T = 1 was preferred in play (15-8-1 over 24 games; directionally consistent, not significant).
- *Decision sensitivity.* The model ranks the real board highly, yet replacing it with alternative weightings, or fixing its calibration, changed decisions by at most 0.6 pts. On the v11 benchmark, moving 25% of the weight onto the true board did not reduce v11's blunders (+1.3 pts [-0.6, +3.2]). Under a plain weighted average, the same change cut blunders by more than half (Section 6). So the belief was not the bottleneck *for our planner*, because the planner barely used the weights.

The belief was not the bottleneck.

### 5.3 Search and evaluation inside PIMC (David)

**What.**
- A C++ alpha-beta + quiescence kernel (4.3M nodes/s; move ordering saved 27% of nodes and delta pruning 37%).
- Later, Stockfish 19 per board, plus hand-written "fog terms" such as king exposure to unseen squares.
- The planner sampled ~16 boards per round, evaluated a shortlist of moves on each and chose by a mix of mean and worst case.

**Verdicts.**
- The early fixes were the one clearly significant arena improvement: 0.18 [0.13, 0.24] → 0.50 [0.36, 0.64]. Arena v1 → v4 wired in the belief weighting (it had never been connected), the kernel and a risk penalty, so the three cannot be separated.
- Stockfish per board did not clearly beat the kernel: plain Stockfish lost 7-9 to it, and the hybrid tied 8-7-1.
- Most fog terms showed no detectable difference. King exposure was kept on corpus evidence (the probability of losing the king within 6 plies rose from 1.6% to 30% with exposure).

### 5.4 Patching mistakes one at a time (David, Harrison)

From Dec 2 to Dec 8 we followed a loop: find the losses → diagnose a mistake type → add a term that penalises it → A/B → ship or reject. Each step was reasonable. The loop as a whole did not move our arena score.

| Mistake observed | Patch | Verdict |
|---|---|---|
| Captures recaptured by hidden pieces ("poisoned captures") | Capture-risk penalty fitted on 33k corpus captures | Kept: 7-3-2 and 8-4 locally (not significant). Poisoned-capture losses roughly halved in self-play |
| Pieces sniped by unseen attackers | Piece exposure, invisible-attack terms | No detectable difference (6-9, 5-7); our own sniping halved |
| Hanging pieces in general | Security penalty on destination squares | No detectable difference over 133 games (0.485) |
| Blunders the search "saw" too late | v15 risk pass, v16 safety filter, v17 finalist verification | No replay gain on 667 positions (two runs each) |
| Values dominated by boards where one side can force a king capture | Win-probability aggregation; capped king values | Win probability rejected (3-13, significant). Capping: no detectable difference |

**Why the patches could not work.** We instrumented the 30 confirmed mistakes. The planner rated the losing move about **800 cp better** than the safe one, consistently across its sampled boards (std ~90 cp). Every penalty we tried was worth 50-100 cp.

The decomposition was telling:
- On the *true* board, the bot's own short searches saw the losing move ~4 pawns worse.
- On the *belief* boards, plain Stockfish still rated it 144 cp worse.
- Only the bot's full value wrapper rated it about equal (-20 cp).
- On 27% of these mistakes, a sampled board where we could force a king capture (≥ 50,000 cp) dominated the average.

The mistake was being created inside the aggregation, upstream of any penalty. Section 6 (claim 4) tests this at scale. Swapping the wrapper for plain Stockfish helps a little, and how the boards are weighted and combined matters much more.

### 5.5 Opponent modelling and learned values (Harrison, David)

- **Diffusion opponent model** (predicting the opponent's move with the belief model): 8-8, no detectable difference.
- **Opponent fingerprinting** from the opening: identification of the opponent was only 11-25% top-1, and the resulting prior was worse than the population prior. This was despite an oracle showing per-opponent priors *would* help (+0.46 nats).
- **Stockfish "what can the opponent see" model**: 1-11, worse.
- **A learned information-set value network** (outcome-trained on arena data): predicted game outcomes well but picked moves badly, with 28-37% blunders vs 9.1% for v14 on the same benchmark **[check metric definition in value/rank_eval.py]**. A value function that is accurate on average is not good enough for argmax decisions.

### 5.6 Starting over: a risk-aware bot and equilibrium search (Harrison)

By Dec 8 the evidence pointed at the decision rule, so we stopped patching and built a "lean" bot from scratch around one explicit attitude to risk:
- It draws 512 boards, half from the belief and half uniformly from the whole set (guarding against the model's blind spots), with the relaxed tracker as a sound fallback.
- It scores every legal move on every board by the exact capture outcome, converted to win probability.
- It ranks moves by **CVaR** (the mean of their worst 20% of outcomes) instead of the mean.

On top of it we added **GT-CFR** (growing-tree counterfactual regret minimisation), adapted from Obscuro:
- CFR runs over a tree of our and the opponent's information sets while the tree is grown toward promising lines.
- Leaves are scored by Stockfish.
- We also added a union shortlist (half by value, half by capture safety) and a whole-move time budget from the clock.

**What we learned on the way:**
- **A first equilibrium solver failed its pre-stated kill criterion.** Its avoidable-loss rate was 5.7% vs 6.8% for v14 on replay (-1.1 pts [-3.0, +0.8]; target ≤ 4%). It was no better than a 2-ply rule.
- **The lean bot's remaining losses were king captures, which uncovered a modelling error.** Our boards implicitly treated the opponent's unseen move as uniformly random among legal moves. Across the arena corpus, players play an available hidden check 16% of the time vs 5% under uniform (40% right after their own check). Our bot therefore under-rated hidden checks about 2x, and 4-9x where it predicted 3-30%. Weighting boards after a check fixed part of this.
- **Strategy fusion did not explain the king losses** (the fused vs information-set value gap was small: mean 0.03 win probability).

**Result.** In local games against a fixed pool of our earlier bots (v8, v11, v14 and a v14 variant), the final configuration scored **20.5/26 at the arena time control (0.79, 95% CI ≈ [0.60, 0.90])**. The first lean configurations, before GT-CFR, scored 0.52-0.62 in 26- to 52-game sets. With GT-CFR, sets at a longer time control (600+5) scored 0.82-0.83. Against v14 alone it scored 10/16 across the last three sets, which is suggestive but not conclusive. These are local games against our own bots, and this bot was never submitted to the arena.

*[Table 2: lean/GT-CFR game sets: configuration, time control, score vs pool ± SE.]*

## 6. Why the bot failed

Here is the chain of evidence, one claim at a time.

**(1) Not compute.** A top-10 team ("Knight Vision", rated ~2018 on Dec 7) used about 0.3 s per move. More time for our planner helped only before move 20: 3x time cut blunders by 2.6 pts [0.2, 4.9] in the opening and had no effect after ply 40.

**(2) Not missing information in the usual sense.**
- Our chosen moves were exactly as exposed to possible hidden attackers as top teams' moves against matched opponents (0.254 vs 0.254 of possible boards).
- Exposure barely predicted later losses (AUC 0.55-0.58).

**(3) We made more avoidable material-losing moves.**
- Against matched opponents, v14 made a move that loses ≥ 2 pawns to the best capture sequence on the true board, when a non-losing move existed, **6.0 times per 100 moves**. Every comparison group made 1.8-3.0, including lower-rated teams.
- Priced by a logistic model of game score on material, these mistakes cost ~0.26 points per game, about the whole gap between our score (0.62) and top teams' (0.89) against such opponents.
- On the broader Stockfish-regret metric the gap is smaller: v11 10.0% [8.3, 11.9] vs top-8 teams 8.5% [6.9, 10.2].
- Roughly a third of the excess is appetite for risk: we chose moves that lose on ≥ 10% of possible boards 1.5x as often. Two-thirds is selection: our risky moves came true 49% of the time vs 21% for top teams at similar exposure.

**(4) The information was available; the decision rule did not use it.** On the 1,074-position v11 benchmark:

| Variant (same positions, paired) | Blunder rate | vs v11 planner |
|---|---|---|
| v11 planner under fog | 10.7% | – |
| …same, another seed | 9.8% | -0.9 [-2.2, +0.4] |
| …true board guaranteed among candidates | 10.6% | -0.1 [-1.7, +1.5] |
| …true board given ≥ 25% weight | 12.0% | +1.3 [-0.6, +3.2] |
| …given only the true board (perfect information) | 3.9% | -6.8 [-8.7, -4.9] |
| R2: plain-Stockfish weighted mean over the same 48 boards | 8.9% | -1.8 [-3.5, -0.1] |
| R1: R2 with king-capture values uncapped (±100,000) | 8.8% | -1.9 [-3.5, -0.2] |
| R3: R2 with 25% weight on the true board | **4.1%** | **-6.6 [-8.3, -4.9]** |
| R4: plain Stockfish on the true board only | 2.5% | -8.2 [-10.1, -6.3] |

*Rows R1-R4 come from an experiment whose four predictions we wrote down and committed before running it (`reports/EXPERIMENT_PLAN.md`). Every legal move was scored on each of the same 48 belief-weighted boards that v11 saw, and on the true board, by Stockfish 19 at 16k nodes. The decision rules were then applied offline.*

Perfect information cuts the blunder rate by almost two-thirds (10.7% → 3.9%), so the planner can play once it knows the board. Yet making the truth *present* or *likelier* removes none of them. The aggregation experiment shows why:

- **A stronger evaluator helps only a little.** Averaging plain Stockfish instead of our wrapper (R2) saves 1.8 points. In positions still in play (the judge's best move within ±5 pawns, n = 402; we added this check after seeing the data), R2 and v11 are identical: 8.5% vs 8.7%. The evaluator swap only fixes moves in already-decided positions.
- **King-capture values were not the problem.** Capping them (R2) or not (R1) chooses the same move in 96% of positions (difference -0.1 [-0.9, +0.7]). That contradicts our pre-registered prediction and the earlier 30-mistake diagnosis (Section 5.4).
- **Weighting is the lever, but our planner ignored it.** Putting 25% weight on the true board cuts a plain average's blunders by 4.8 points [-6.2, -3.5], to within about 2 points of perfect information. The same intervention inside the v11 planner changed nothing (+1.3). The v11 choice layer (shortlisting, a mean/worst-case mix and risk penalties over ~16 boards per round) did not respond to board weights, so it could not turn a better belief into better moves. We did not isolate which of those parts was responsible.
- **Plain Stockfish on the true board (R4) is essentially perfect.** All of its 2.5% "blunders" occur in decided positions: 0 of 402 positions still in play. That 2.5% is the floor of the metric, not real mistakes.

Three of the four pre-registered predictions held: R2 at 7-9% and better than v11; R3 at least 2 points better than R2; R4 at 2-4%. The fourth, that uncapped king values would hurt, did not.

**Robustness.**
- *The tracker can collapse onto one wrong board.* In 54 positions (5%), the v11 tracker reported exactly one consistent board, and it was wrong. Some of these boards had impossible material, such as a third knight with all eight pawns, apparently with unseen squares filled from the starting position. Replaying these positions one at a time on an idle machine, 21 collapse the same way (9 games), so this is a real v11 tracker failure. The other 33 were caused by load: each tracker update has a 1.5-second wall-clock budget, so under heavy load its output changes. Dropping these positions leaves every conclusion unchanged (R2 -2.5 [-4.2, -0.9]; R3 -7.0 [-8.6, -5.4]).
- *Missing cells:* 0.6% of move-board cells could not be scored (invalid boards); each was replaced by that move's mean over the other boards.

**(5) The opponent model was wrong in a way that mattered:** uniform opponent moves under-weight hidden checks 2-9x (Section 5.6).

**(6) Engineering and evaluation errors hid all of this.**
- The tracker silently dropped the true board in 13-16% of decisions (Section 5.1).
- Arena versions v15-v17 shipped an older belief model through a packaging bug. The tracker prior and belief-guided selection were therefore off in exactly the versions meant to test them, and the bot's fail-open design hid it except in private logs.
- Ship decisions rested on underpowered A/Bs (Section 3).

## 7. Lessons

1. **Measure the mechanism before building a fix.** Instrument real decisions, compare the fix's magnitude with the error it must overturn (50 cp vs 800 cp), and state in advance which metric should move.
2. **Use paired position benchmarks with a strong judge instead of small matches.** 1,000 paired positions resolve 2-pt differences; 16 games cannot resolve 25-pt ones.
3. **A better belief is worth little unless the decision rule uses it.** Our belief model was the strongest component and the least decisive one.
4. **Model a competent opponent, not a uniform one.** In FoW the opponent's hidden move is chosen, not random.
5. **Start with the principled method.** The equilibrium-search bot we built in the last three days beat everything we had tuned for two weeks.

## 8. Statement on AI use

*[DRAFT: each member must edit their own part.]*

**Code.** Almost all code in our repository was written with an AI coding assistant (Claude Code, using Claude models). 146 of Harrison's 147 commits, 120 of David's 126 and 1 of Christine's 4 carry an AI co-author line. In practice:
- We specified what to build and why: the components, the experiments, and the decision of what counts as success.
- The assistant wrote the implementation, tests and analysis scripts.
- We reviewed its output against independent checks: differential tests of the C++ kernel against the Python reference, tracker soundness on all 1.19M arena decisions, ONNX parity tests, and replay of real arena positions.

*[Each member: name the design decisions that were yours.]* For example:
- Harrison: the diffusion formulation; judging bots by games against varied opponents; stopping PIMC tuning for a new method; no king-specific rules.
- David: …
- Christine: …

**Analysis.**
- The assistant proposed many diagnostic analyses and ran them; we chose which to pursue.
- Several early conclusions drawn with its help were later found wrong, and we report the corrected versions. Examples: a kernel-based judge that was biased toward our own planner; a "70% of mistakes fixed" result that was regression to the mean.

**Literature.** The surveys in `research_notes/` (course-topic mapping, PIMC fixes, Obscuro, ReBeL and related) were AI-assisted research summaries. We checked the papers we cite against the originals.

**Writing.** *[This report was drafted with AI assistance from our notes and results, then revised by us; we have checked every claim against the repository. Edit to reflect what actually happened.]*

---

### Figures and tables to produce
- **Fig. 1:** pipeline diagram.
- **Fig. 2:** belief calibration plus the input ladder (exists: `belief/results/calibration.png`, presentation charts).
- **Fig. 3:** arena score by version with Wilson CIs, showing the plateau after Dec 2 (data: `reports/arena/our_games_2026-12-12.json`).
- **Fig. 4:** done: `reports/figures/fig4_rq3.png` (forest plot of the Section 6 table).
- **Table 2:** lean/GT-CFR game sets.
