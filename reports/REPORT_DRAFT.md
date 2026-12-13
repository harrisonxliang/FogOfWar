# Diffusion Beliefs for Fog-of-War Chess

**Team "baby there's no plane":** Harrison Liang, David Coll, Christine Onianwa

## 1. Introduction

In Fog-of-War chess each player sees only its own pieces and the squares they can move to. There is no check, and capturing the king wins. The course arena plays each game at 3 minutes plus 2 seconds per move, on two CPU cores, against every other team's bot.

The hard part is how much is hidden: a single unseen opponent move can multiply the number of consistent boards many times over. A bot has to track which boards are possible, judge which are likely, and pick a move that is good across them, in a few seconds.

We built a bot from three parts: an exact tracker of every consistent board, a diffusion model that weights those boards, and a planner that evaluates moves with Stockfish on a sample of them. The first two parts worked. The tracker could be made almost lossless, and the belief model was accurate and honest about its uncertainty. Turning that into good moves was where we fell short. Against similar opponents our bot made moves that lose two or more pawns two to three times as often as other teams did. In the version that played most of our games, the planner blundered just as often when we gave the true board a quarter of the weight as when we did not. The final version did use the belief, but the belief rarely put much weight on the true board, so it blundered almost as often. We finished at Elo 1577, 46th of 65 teams. This report describes the bot, what we tried, why it did not do better, and the equilibrium-search bot we were building when the competition ended.

## 2. Background

In the terms of the course, Fog-of-War chess is a two-player zero-sum game with imperfect information. Our information set at each move is the set of boards consistent with everything we have seen. The principled approach is to compute an approximate equilibrium with regret minimisation: counterfactual regret minimisation (CFR) [1] and search-based methods built on it, such as ReBeL (Recursive Belief-based Learning) [2] and Student of Games with its growing-tree CFR (GT-CFR) [3]. Obscuro [4], the strongest published agent for this game, keeps the full consistent set and runs an equilibrium search without common knowledge [5] over a random sample of a few hundred boards.

Perfect Information Monte Carlo (PIMC) is the simpler alternative: sample boards from the information set, solve each one as ordinary chess, and average the move values [6, 7]. Its known weaknesses are strategy fusion (acting as if it could play a different move on each board) and ignoring what the opponent knows. Bots for Reconnaissance Blind Chess, a related game, also track board sets and aggregate over them [8]. We chose PIMC because it let us use Stockfish directly, and moved to an equilibrium method only at the end (Section 7).

## 3. The bot

Every move, the final version of the bot runs five steps. The v11 planner studied in Section 5 differed in keeping a random subset at both caps and in not capping king-capture values.

1. **Track.** Update the set of boards consistent with every observation so far. Above a cap of 100,000 boards, keep the most likely ones (Section 3.1).
2. **Weigh.** One pass of the belief model gives, for each hidden square, a probability for each piece type. A board's weight is the product of these over its hidden squares (Section 3.2).
3. **Filter risk.** For each move, compute the share of weight on boards where it leaves our king capturable, using weights mixed 50/50 with uniform so a wrong belief cannot hide a killing board. Moves above 25% are excluded; the rest pay 20,000 centipawns (cp) per unit of that share. Captures also pay for the chance of a hidden recapture, fitted on 33,000 arena captures.
4. **Search.** Mix the weights 70/30 with uniform, so no consistent board is ever ruled out, and draw 16 boards. Score a shortlist of moves on each board with Stockfish 19 [10], assuming the opponent then replies with its best move on that board. Repeat with more boards while time remains, up to 7.5 s per move.
5. **Choose.** A move's value is 0.8 times its weighted mean over the boards plus 0.2 times its worst board, minus penalties.

Before step 4, the planner scores every board in the set and keeps the most likely 1,536 (later 4,096) to sample from. Values of boards where we capture the king were capped, after we found that one such board could dominate a move's average.

### 3.1 Tracking: keeping the true board

Exact tracking turned out to be feasible. The hard part was deciding which boards to throw away. After every observation, the tracker expands each board by every opponent move consistent with it and discards boards that contradict what we saw. Our first version, in Python, was exact on every game we tested, but its slowest 1% of updates took 3.3 s, so the set had to be capped at 5,000 boards. Rewriting the core in C++, with identical output, made it 43 times faster and let us raise the cap to 100,000.

Even 100,000 is not enough, since the set can briefly reach about a million candidates in one turn. Our first cut was random, and black, which has one more unseen move to account for, suffered most. In an autopsy of our lost arena games, 39% of the pieces we lost to unseen attackers were lost on moves where the true board had already been cut. We fixed this in steps:

- **Ordering the tracker's cut by the belief model** reduced how often the true board was lost from 10.4% to 0.8% of moves for white, and from 14.9% to 6.5% for black.
- **Keeping the most likely boards at the planner's scoring cap** instead of a random subset raised the chance of keeping the true board from 66/26/11% to 96/91/77% for sets of 1.5-4k, 4-10k and 10-20k boards (Figure 1). Black's score had been 36% against white's 70%, because black's opening sets are about ten times larger.
- **A looser tracker** that tracks pieces separately and over-approximates the set never lost the true board on 13,751 arena games (1.19M decisions), so it became a sound fallback.
- **The remaining losses** came from the cut, not from generation: the true board was always generated, but ranked about 30% of the way down a list of hundreds of thousands. Ranking boards by how likely the opponent's moves were to produce them, a 2x faster tracker and a 300,000 cap halved the rate of losing the true board on our hardest games (5.0% to 2.5% of decisions), at 76 ms more per move. That version was built and tested but never uploaded.

![Figure 1](figures/fig1_tracking.png)
*Figure 1. How often the true board survived the planner's 1,536-board scoring cap, on 437 logged positions: a random subset versus the boards the belief model rated most likely.*

### 3.2 Belief model: accurate and honest, but not decisive

The tracker tells us which boards are possible, but not which are likely, so we trained a model to predict the hidden part of the board. Each of the 64 squares gets four inputs: what we currently see there, the last enemy piece we saw there, how long ago that was, and whether the square is hidden. We also add capture marks: when one of our pieces disappears without us moving it, an enemy piece must be standing on that square. Global inputs are the enemy pieces still on the board, the move number and the side to move, and the board is mirrored when we play black. The model is a 4-layer transformer of width 128 (0.81M parameters). For every hidden square it outputs a probability for each of seven possibilities: empty, or one of the six enemy piece types. It was trained on 19,263 public arena replays from 50 teams, which include both players' views and the true board, and tested on 4,938 games from five other teams the model never saw.

We trained it as a masked discrete diffusion model [9]. The thing being "noised" is the contents of the hidden squares of the true board; what we can see is never noised and is always given as input. In the forward process, each hidden square is independently replaced by a special MASK token with probability t, where t runs from 0 (the true board) to 1 (every hidden square masked). Training picks a random t for each example, masks the board accordingly, and asks the network to predict the original contents of the masked squares, with a cross-entropy loss weighted by 1/t. Denoising runs this in reverse. Starting from a board where every hidden square is masked, the model predicts all of them, commits a fraction of its guesses, and predicts the rest again conditioned on what it has committed, until every square is filled. A constraint check during sampling keeps the piece counts legal, and 99.6% of sampled boards were valid chess positions. The point of diffusion, rather than a plain classifier for each square, is that the step-by-step unmasking captures dependencies between squares (if the queen is on d8, it is not on h4), so it can produce coherent whole boards and a probability for a whole board.

In the bot we used only the first denoising step. The model runs once per move with every hidden square masked, and each board in the tracker's set is scored by summing the log-probabilities of its contents on the hidden squares. This treats the squares as independent: it is cheap, but it gives up exactly the dependencies diffusion was meant to capture. We chose it because the tracker already supplies the candidate boards, so we only had to rank them, and one pass per move fits the time budget. The deployed model is quantised to 8-bit integers. It is under 1 MB, gives the same top guess as the full-precision model on 99.6% of squares, and one pass takes about 0.1 s on the arena's two CPUs.

Each input made the model more accurate (Figure 2a). We report balanced accuracy, the average over the seven classes of how often the model's top guess is right, because most hidden squares are empty and plain accuracy mostly measures that. On log-loss, the deployed model's error was about half that of a per-square frequency baseline and about a quarter of the rule "pieces stay where we last saw them". A later version that also takes the tracker's list of allowed pieces per square was more accurate again, but we never deployed it.

![Figure 2](figures/fig2_belief.png)
*Figure 2. Belief model on five held-out teams. (a) Balanced accuracy as inputs are added. (b) How many boards the model effectively believes in (2 to the power of the entropy of its board weights), against the number of boards consistent with what we saw, on positions where the tracker is exact; the dashed line is a uniform guess. Median per size bin.*

Table 1 breaks this down by piece and compares the model with logic alone, meaning a uniform guess over the boards the tracker says are consistent. The model is much better at placing the king, knights and rooks, where logic leaves many options. For queens, bishops and pawns, logic already does most of the work. The probabilities are also well calibrated: when the model gives a square 70%, it is right about 70% of the time, and its calibration error is at most 0.005 for every class.

**Table 1.** Per-piece results on held-out teams. "Model" is the deployed model; "model + tracker input" is the version that also sees the tracker's allowed pieces per square (not deployed). Square accuracy: of the hidden squares that actually hold this piece, the share where the model's top guess is this piece. Top n+2: how often a piece's true square is among the n+2 most likely squares for its type, where n is the number of hidden pieces of that type (so top 3 for a king or queen); "logic only" is a uniform guess over the boards the tracker says are consistent. Top n+2 is measured on positions where the tracker can list every consistent board.

| Piece | Square accuracy, model | Square accuracy, model + tracker input | Top n+2, logic only | Top n+2, model | Top n+2, model + tracker input |
|---|---|---|---|---|---|
| King | 54.7% | 57.8% | 75.7% | 88.0% | 90.9% |
| Queen | 54.7% | 55.9% | 88.0% | 87.9% | 90.1% |
| Rook | 60.6% | 62.8% | 83.7% | 89.9% | 91.6% |
| Bishop | 63.9% | 65.8% | 91.2% | 91.7% | 93.8% |
| Knight | 66.4% | 71.0% | 88.1% | 93.7% | 95.9% |
| Pawn | 86.9% | 90.4% | 97.2% | 96.7% | 98.3% |

Empty squares, which make up most hidden squares, were labelled correctly 95.4% of the time by the model and 96.2% with the tracker input.

At the level of whole boards, the model narrows things down but cannot pin the board. The tracker-input model ranked the true board first among the consistent boards 38% of the time, and of eight boards sampled from the deployed model, at least one was exactly right only 21% of the time. With at least 17 consistent boards, the belief was a median of 4.6 times more concentrated than a uniform guess. But with about 2,000 consistent boards, roughly 250 still looked plausible to it (Figure 2b). It is honest about this: the true board fell inside the smallest set of boards holding 90% of its belief 90.0% of the time. So the planner always faces a genuinely spread-out belief (Section 5).

Better calibration did not mean better moves. Flattening the distribution (temperature 3) gave the true board the highest likelihood, but the planner then sampled implausible boards too often, and the sharper temperature 1 won more self-play games (15-8-1, not significant).

## 4. Development and arena results

Table 2 summarises our arena versions. The only clear improvement came early: v1, whose belief model was not yet connected, scored 18%, and v4 scored 50%. That step connected the belief weighting, a new C++ search kernel (4.3M nodes/s) and the king-loss penalty at once, so we cannot say which change mattered. After that the score stayed between about 40% and 50% (apart from v12) while the field got stronger.

**Table 2.** Arena versions and final records (wins-losses-draws). v13 and v16 were experimental builds outside the main line (16 and 124 games) and are omitted.

| Versions | Main change | W-L-D | Score |
|---|---|---|---|
| v1 | Tracker and planner; belief model not yet connected | 30-143-3 | 18% |
| v2-v9 | Belief weighting, C++ kernel and king-loss penalty (v4); capture marks (v8) | 61-93-0 | 40% |
| v10-v11 | Stockfish on each board; 7.5 s move cap | 217-308-7 | 41% |
| v12 | Sharper belief weights; capture-risk penalty | 8-20-0 | 29% |
| v14 | Most likely boards kept at the scoring cap | 70-72-4 | 49% |
| v15, v17 | Belief-ordered tracker cut; king-capture values capped; older belief model shipped by mistake | 14-20-2 | 42% |
| v18-v19 | Capture-mark model restored; scoring cap 4,096 | 129-151-4 | 46% |

From v4 onward we worked in a loop: look at losses, name a type of mistake, add a penalty for it, run a short self-play test, and ship or reject. Table 3 lists what we tried. None of it moved the arena score.

**Table 3.** Mistakes we tried to patch.

| Mistake | Patch | Result |
|---|---|---|
| Captures recaptured by hidden pieces | Capture-risk penalty fitted on 33k arena captures | Kept; 7-3-2 and 8-4 locally (not significant) |
| Pieces taken by unseen attackers | Exposure and invisible-attack terms | No detectable difference (6-9, 5-7) |
| Hanging pieces in general | Penalty on unsafe destination squares | No detectable difference over 133 games |
| Blunders the search noticed too late | Extra safety and verification passes | No improvement on 667 replayed positions |
| Averages dominated by boards with a forced king capture | Win-probability scoring; capped king values | Win probability worse (3-13, significant); capping 22-13 (not significant), no change on replay |

To understand why, we looked closely at 30 confirmed mistakes. The planner rated the losing move about 800 cp better than the safe one, consistently across boards, so no 50-100 cp penalty could flip it. On the true board even plain Stockfish rated the losing move worse; the two moves only looked equal after our value wrapper and averaging. The error was created when values were combined across boards.

Opponent modelling did not help either. Predicting the opponent's move with a diffusion model of its view went 8-8 and 5-7 in self-play, and a Stockfish model of what the opponent can see went 1-11. A value network trained on arena outcomes predicted results well but blundered on 28-37% of positions when it picked moves itself.

## 5. Why the bot did not do better

More thinking time was not the answer: one top-10 team used about 0.3 s per move, and tripling our planner's time only helped before move 20. Seeing too little was not the answer either. Against opponents of similar strength, our moves were exactly as exposed to possible hidden attackers as top teams' moves (25.4% of possible boards for both).

The difference was in which moves we chose. Against opponents rated 1400-1750, v14 made a move that loses at least two pawns on the true board, when a safe move existed, 6.0 times per 100 moves. Every group of teams we compared against, including lower-rated ones, did this 1.8-3.0 times per 100. Using a simple model of score against material, those extra losses cost about 0.26 points per game, roughly the whole gap between our score against these opponents (0.62) and top teams' score (0.89).

To find where these moves came from, we used 1,074 real positions from v11's arena games. Each move is graded by Stockfish on the true board, and a move counts as a blunder if it is at least 300 cp (about a minor piece) worse than the best move. The blue rows of Figure 3 re-run v11's planner with different information. The orange rows score every move on the same 48 boards with plain Stockfish and then apply a simple rule. We wrote down predictions for the orange rows before running them, and three of the four held.

![Figure 3](figures/fig4_blunders.png)
*Figure 3. Blunder rate on 1,074 positions from v11's games (right) and each variant's difference from v11's planner, with 95% bootstrap intervals. Blue: v11's planner. Orange: plain Stockfish on the same boards, with the decision rule applied afterwards.*

Given only the true board, v11's planner blundered 3.9% of the time instead of 10.7%, so it played well once it knew the position. But guaranteeing that the true board was among its candidates, or giving it a quarter of the weight, did nothing. Plain Stockfish averaged over the same boards was only slightly better than v11 (8.9%; -1.8 points, 95% CI [-3.5, -0.1]), and no better in positions that were still undecided (8.5% against 8.7%). So a stronger evaluator was not the fix. In a plain average, giving the true board 25% weight cut blunders to 4.1% (-4.8 points, [-6.2, -3.5]), close to perfect information; inside v11's planner the same change did nothing (+1.3 points). The one prediction that failed was that letting king-capture values dominate a plain average causes blunders: capping them made no difference.

We repeated the replay with the final planner (v18-v19), which uses the same constants for the worst-board term, the uniform mixes and the king-loss penalty. Unlike v11's, it does use the belief: giving the true board 25% weight cut its blunders from 9.9% to 5.7% (-4.2 points, [-5.6, -2.8]). Switching off the worst-board term, the uniform mixes or the king-loss penalty, or all three, then changed the rate by less than a point, with every interval spanning zero. So those hedges were not what blocked v11. The likeliest cause is the value of boards where we capture the king. In v11 such a board entered the average at +100,000 cp, so one of 16 sampled boards added about 6,000 cp to a move, more than a 25% weight on the true board could outvote; the final planner counts it as 2,500 cp. We have not isolated this, and in a plain average under fog capping these values made no difference.

With the planner fixed, the limit is the belief. Under fog the final planner was barely better than v11 (9.9% against 10.7%), because the belief rarely puts much weight on the true board: a median of 0.8% across positions, or 1.3% when the true board is among the scored boards. Blunders fall from 13.3% in the quarter of positions where that weight is lowest to 3.6% in the quarter where it is highest.

Plain Stockfish on the true board still scores 2.5% "blunders", all in positions that were already lost, so that is the floor of the metric. Leaving out the 5% of positions where v11's tracker had collapsed to a wrong board changes no conclusion.

Individual losses show the same problems. In one arena game the bot played a bishop into a known queen because on one sampled board, carrying 7% of the weight, the enemy king stood on the target square; that board's king capture made the move's average +8,367 cp, and capping king-capture values turned it into -171. Of the pieces v14 lost to unseen attackers in lost games, 39% were lost when the true board was missing from the set, 18% when the belief put under 2% on the attacker, and 18% when the planner saw the risk and accepted it.

Our testing process hid much of this. Of the 35 self-play A/B tests (matches between two versions of our bot) we logged, 3 were significant at p < 0.05, close to the 1.75 expected by chance; a 12-game match has a standard error of about 14 points. The build behind arena v12 passed its tests and went 8-20. Finally, v15 and v17 shipped an older belief model because of a packaging bug, and because the bot was designed to keep playing when a component failed, this only showed up in our private logs.

## 6. Technical lessons

**We tested the combination rule too late.** v11's way of combining boards ignored the belief, while most of our effort went into the steps before it (tracking and belief) and into penalties after it, which could never outweigh an error created by the aggregation itself. A direct test like the one in Section 5 should have come first. Once the rule used the belief, the limit became how sharp the belief is under fog.

**Boards versus depth.** We ran a full engine search on 16-48 boards. A stronger evaluator bought only 1.8 points of blunder rate, while the true board was among the 48 sampled boards only 46% of the time. The bot in Section 7 instead scores 512 boards with a cheap, exact capture check, and beat our earlier bots before any equilibrium search was added.

**A uniform opponent model underrates danger.** The board weights treated the opponent's unseen move as random. Real players give a hidden check when one is available 16% of the time, against 5% for random moves, so we underrated the boards where our king was in danger by 2-9x.

**Wall-clock budgets made results irreproducible.** The tracker's 1.5 s time limit made its output depend on machine load, and in 5% of benchmark positions it collapsed to a single wrong board. The same bot on the same positions changed 41% of its moves between runs, so A/B tests and replays could not separate small changes. Budgets counted in boards or search nodes would have made both repeatable.

**Failing open hides bugs.** Keeping the bot playing when a component failed kept it in games, but hid both an unconnected belief model in v1 and the wrong belief model in v15 and v17. Startup checks that refuse to play without each component would have caught both.

## 7. Future work: an equilibrium-search bot

When the evidence pointed at how v11's planner combined boards, we stopped patching and started a replacement planner. It was still in progress when the competition ended. It draws 512 boards, half from the belief and half uniformly from the tracker's set, so that boards the model underrates still get considered. It scores every move on every board and ranks moves by their conditional value at risk (CVaR), the average over their worst 20% of boards, rather than by the overall average. On top of this we added GT-CFR, which runs regret minimisation over a small game tree that includes the opponent's replies, with our own fast search kernel evaluating the leaves.

In local games against our own earlier bots it looked promising (Table 4), but we do not know whether it would have worked in the arena. Most of its development ran at a longer clock, 10 minutes plus 5 seconds per move, where the best builds scored 0.78-0.83. At the arena clock (3+2), the same build fell to 0.44 over 8 games. Once we added the clock-based time budget it scored 20.5/26 (0.79) at 3+2 and never lost on time, but it was tight: its lowest clock in a game was a median of 60 s, and one game got down to 5.5 s. All of these were local games against our own bots. The next steps were to make its search faster, so it has a safe margin at 3+2, and then to test it under arena conditions. Two patterns held even at these small sample sizes: GT-CFR beat ranking moves by CVaR alone, and copying more of Obscuro's machinery made the bot worse at our compute budget.

**Table 4.** Local game sets against our earlier bots (v8, v11, v14, and v14 with a naive opponent model), selected sets in the order we ran them. Score ± 1 standard error, number of games in parentheses.

| Configuration | Clock | Score |
|---|---|---|
| Lean bot: CVaR over 512 boards (3 sets pooled) | 3+2 | 0.57 ± 0.05 (104) |
| + GT-CFR with our search kernel at the leaves | 10+5 | 0.78 ± 0.09 (23) |
| More of Obscuro's design: Stockfish leaves, more tree boards, its subgame method (4 variants) | 10+5 | 0.52 ± 0.06 (62) |
| Fewer tree boards; candidates by value and capture safety | 10+5 | 0.83 ± 0.07 (26) |
| Same, arena clock | 3+2 | 0.44 ± 0.18 (8) |
| + time budget from the clock (final) | 3+2 | **0.79 ± 0.08** (26) |

Strategy fusion, the textbook weakness of PIMC, was not what caused the new bot's losses: it cost about 0.03 win probability on average. Most of those losses were king captures, which is how we found the opponent-model flaw in Section 6.

## 8. AI use statement

*[Each member should edit their own part.]*

Almost all of the code in our repository was written with Claude Code, Anthropic's coding assistant. We decided what to build and how to judge it: the components, the experiments, and what counted as success. The assistant wrote the implementation, tests and analysis scripts. We checked its work with independent tests: comparing the C++ search against the Python version, confirming the tracker never lost the true board on 1.19M arena decisions, parity tests for the exported belief model, and replays of real arena positions.

The assistant also proposed and ran many of the diagnostic analyses, and we chose which ones to follow up. Some early conclusions reached with its help turned out to be wrong, and this report gives the corrected versions. For example, an early grading method based on our own search kernel was biased toward our planner, and a result that "70% of mistakes were fixed" was mostly noise. The literature summaries in our research notes were written with AI help, and we checked the papers we cite against the originals. This report was drafted with AI from our notes and results and then revised by us.

*[Each member: list the design decisions that were yours. Harrison: the diffusion formulation, judging bots by games against varied opponents, stopping PIMC tuning in favour of a new method, no king-specific rules. David: … Christine: …]*

## 9. Contributions

Christine built the board tracker: the exact Python version, its correctness tests against the referee, the C++ rewrite that made it 43 times faster, the analysis showing that the true board was lost at the cut rather than never generated, and the path-weighted, 300,000-board version. Harrison built the belief model end to end (data pipeline, inputs and capture marks, training, evaluation, export and quantisation), the belief-ordered tracker cut, the tracker-input model, the comparisons with top teams, the v11 replay experiment in Section 5, and the equilibrium-search bot in Section 7. David built the PIMC planner: the C++ search kernel, the Stockfish evaluator and fog terms, the decision rule and its risk penalties, belief-guided selection at the scoring cap, the king-capture value cap, the self-play A/B harness and replay debugger, and the final-planner replay; he also packaged and shipped arena versions v2 to v18.

## References

1. M. Zinkevich, M. Johanson, M. Bowling, C. Piccione. Regret minimization in games with incomplete information. NeurIPS, 2007.
2. N. Brown, A. Bakhtin, A. Lerer, Q. Gong. Combining deep reinforcement learning and search for imperfect-information games. NeurIPS, 2020.
3. M. Schmid et al. Student of Games: A unified learning algorithm for both perfect and imperfect information games. Science Advances 9(46), 2023.
4. B. H. Zhang, T. Sandholm. General search techniques without common knowledge for imperfect-information games, and application to superhuman Fog of War chess. arXiv:2506.01242, 2025.
5. B. H. Zhang, T. Sandholm. Subgame solving without common knowledge. NeurIPS, 2021.
6. J. R. Long, N. R. Sturtevant, M. Buro, T. Furtak. Understanding the success of perfect information Monte Carlo sampling in game tree search. AAAI, 2010.
7. P. I. Cowling, E. J. Powley, D. Whitehouse. Information set Monte Carlo tree search. IEEE Transactions on Computational Intelligence and AI in Games 4(2), 2012.
8. G. Perrotta et al. The second NeurIPS tournament of Reconnaissance Blind Chess. PMLR 176, 2022.
9. S. S. Sahoo et al. Simple and effective masked diffusion language models. NeurIPS, 2024.
10. The Stockfish developers. Stockfish 19. https://stockfishchess.org.
