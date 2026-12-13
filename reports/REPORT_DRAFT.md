# Diffusion Beliefs for Fog-of-War Chess

**Team "baby there's no plane":** Harrison Liang, David Coll, Christine Onianwa

## 1. Overview

We built a Fog-of-War chess bot from three pieces. An exact tracker kept every board consistent with what we had seen. A diffusion model estimated how likely each of those boards was. A planner sampled boards, evaluated moves on each with Stockfish, and combined the results, an approach known as Perfect Information Monte Carlo (PIMC).

The main lesson is that the first two pieces worked and the third threw their work away. The tracker could be made almost lossless, and the belief model was accurate and honest about its uncertainty. Yet on 1,074 real positions, our planner blundered just as often when the true board was guaranteed to be among its candidates, or given a quarter of the weight, as when it was not. The same 25% weight cut the blunder rate of a plain weighted average by more than half. Our planner's way of combining boards mostly ignored the belief, and the penalties we kept adding to fix its mistakes were an order of magnitude too small. We finished at Elo 1577, 46th of 65 teams. We end with an equilibrium-search bot that was still in progress: it beat our earlier versions in local games, but we never tested it under arena conditions.

## 2. The game and our approach

In Fog-of-War chess each player sees only the squares their own pieces can reach. There is no check, and capturing the king wins. The arena gives each player 3 minutes plus 2 seconds per move, on two CPU cores.

In the terms of the course, this is a two-player zero-sum game with imperfect information. Our information set at each move is the set of boards consistent with everything we have seen. Regret-minimisation methods compute strategies that hold up against a strong opponent; they include counterfactual regret minimisation (CFR), its variant CFR+, and search-based versions such as ReBeL (Recursive Belief-based Learning), Student of Games and Obscuro. PIMC is the simpler alternative: sample boards from the information set, solve each one as ordinary chess, and average the move values. It is known to suffer from strategy fusion (acting as if it could play a different move on each board) and to ignore what the opponent knows. We chose PIMC because it let us use Stockfish directly, and moved to an equilibrium method only at the end.

Our planner, from v11 onward, worked as follows. The belief model gives every board in the tracker's set a weight. These weights are mixed 70/30 with a uniform distribution, so that no consistent board is ever ruled out, and 16 boards are drawn from the mixture. A move that lets our king be captured on more than 25% of boards (weighted, using a 50/50 mix with uniform) is excluded. Every other move pays 20,000 centipawns (cp) per unit of that share. A shortlist of moves is then scored by Stockfish on each sampled board. A move's value is 0.8 times its weighted mean over the boards plus 0.2 times its worst board, minus penalties. Rounds repeat with more boards until the move's time budget runs out. Section 4 returns to this rule, because it turned out to be the main problem.

## 3. What we tried

### 3.1 Tracking: keeping the true board

Exact tracking turned out to be feasible. The hard part was deciding which boards to throw away. After every observation, the tracker expands each board by every opponent move consistent with it and discards boards that contradict it. Our first version, in Python, was exact on every game we tested, but its slowest 1% of updates took 3.3 s, so the set had to be capped at 5,000 boards. Rewriting the core in C++, with identical output, made it 43 times faster (slowest 1% of updates: 0.5 s) and let us raise the cap to 100,000.

Even 100,000 is not enough. The set can briefly reach about a million candidates in one turn, so some boards must be cut, and our original cut was random. Black, which has one more unseen move to account for, suffers most. In our own games the true board was missing in 13-16% of decisions. In an autopsy of our lost arena games, 39% of the pieces we lost to unseen attackers were lost on moves where the true board had already been cut.

We fixed this in steps. Keeping the boards the belief model rated most likely, instead of a random subset, raised the chance of keeping the true board from 66/26/11% to 96/91/77% for sets of 1.5-4k, 4-10k and 10-20k boards (Figure 1). A looser per-piece tracker that over-approximates the set never lost the true board on 13,751 arena games (1.19M decisions), so it became a sound fallback. Instrumenting the losses that remained showed that the true board was always generated, but was then cut because it ranked about 30% of the way down a list of hundreds of thousands. So we ranked boards by how likely the opponent's moves were to produce them (a path weight), sped the tracker up 2x and raised the cap to 300,000. Together these halved the rate of losing the true board on our hardest games (5.0% to 2.5% of decisions; 37 to 20 games with any loss), at a cost of 76 ms more per move. That version was built and tested but never uploaded.

![Figure 1](figures/fig1_tracking.png)
*Figure 1. How often the true board survived when the tracker's set was cut down to 1,536 boards, on 437 logged positions, keeping a random subset versus the boards the belief model rated most likely.*

Keeping the true board did not by itself improve play. On the benchmark in Section 4, guaranteeing that the true board was among the planner's candidates changed its blunder rate by only -0.2 points.

### 3.2 Belief model: accurate and honest, but not decisive

The tracker tells us which boards are possible, but not which are likely, so we trained a model to predict the hidden part of the board. Each of the 64 squares gets four inputs: what we currently see there, the last enemy piece we saw there, how long ago that was, and whether the square is hidden. We also add capture marks: when one of our pieces disappears without us moving it, an enemy piece must be standing on that square. Global inputs are the enemy pieces still on the board, the move number and the side to move, and the board is mirrored when we play black. The model is a 4-layer transformer of width 128 (0.81M parameters). For every hidden square it outputs a probability for each of seven possibilities: empty, or one of the six enemy piece types. The training data were 19,263 arena games from 50 teams, and we tested on 4,938 games from five other teams the model never saw.

We trained it as a masked discrete diffusion model. The thing being "noised" is the contents of the hidden squares of the true board; what we can see is never noised and is always given as input. In the forward process, each hidden square is independently replaced by a special MASK token with probability t, where t runs from 0 (the true board) to 1 (every hidden square masked). Training picks a random t for each example, masks the board accordingly, and asks the network to predict the original contents of the masked squares, with a cross-entropy loss weighted by 1/t. Denoising runs this in reverse. Starting from a board where every hidden square is masked, the model predicts all of them, commits a fraction of its guesses, and predicts the rest again conditioned on what it has committed, until every square is filled. A constraint check during sampling keeps the piece counts legal, and 99.6% of sampled boards were valid chess positions. The point of diffusion, rather than a plain classifier for each square, is that the step-by-step unmasking captures dependencies between squares (if the queen is on d8, it is not on h4), so it can produce coherent whole boards and a probability for a whole board.

In the bot we used only the first denoising step. The model runs once per move with every hidden square masked, and each board in the tracker's set is scored by summing the log-probabilities of its contents on the hidden squares. This treats the squares as independent: it is cheap, but it gives up exactly the dependencies diffusion was meant to capture. We chose it because the tracker already supplies the candidate boards, so we only had to rank them, and one pass per move fits the time budget. The deployed model is quantised to 8-bit integers. It is under 1 MB, gives the same top guess as the full-precision model on 99.6% of squares, and one pass takes about 0.1 s on the arena's two CPUs.

Each input made the model more accurate (Figure 2a). We report balanced accuracy, the average over the seven classes of how often the model's top guess is right, because most hidden squares are empty and plain accuracy mostly measures that. On log-loss, the deployed model's error was about half that of a per-square frequency baseline and about a quarter of the rule "pieces stay where we last saw them". A later version that also takes the tracker's list of allowed pieces per square was more accurate again. Training with that list as an input also worked better than applying it afterwards as a filter (6% lower log-loss), but we never deployed that version.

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

At the level of whole boards, the model narrows things down but cannot pin the board. Among the boards the tracker says are consistent, the tracker-input model ranked the true board first 38% of the time and in its top 8 67% of the time. With eight sampled boards, at least one was exactly right 21% of the time for the deployed model and 31% for the tracker-input model, and a typical tracker-input sample had two or three pieces misplaced. On positions with at least 17 consistent boards, the tracker-input model's belief was a median of 4.6 times more concentrated than a uniform guess. But with about 2,000 consistent boards, roughly 250 still looked plausible to it (Figure 2b). It is honest about this: the true board fell inside the smallest set of boards holding 90% of its belief 90.0% of the time. So the planner always faces a genuinely spread-out belief, which makes the way it combines boards decisive.

Inside the bot, better predictions did not lead to better moves. Flattening the distribution (temperature 3) gave the true board the highest likelihood, which is the best-calibrated setting. But the planner then sampled implausible boards too often, and the sharper temperature 1 won more games (15-8-1, not significant). Other weightings and calibration fixes changed the planner's decisions by at most 0.6 points. Even putting 25% of the weight directly on the true board did not reduce the v11 planner's blunders. Section 4 shows that this was a property of the planner rather than of the belief.

### 3.3 Planner and patches

To evaluate moves on each board, the planner first used our own C++ alpha-beta search (4.3M nodes/s) and later Stockfish 19. It also used hand-written "fog terms", such as how exposed our king was to squares we could not see.

The only clear improvement in the arena came early (Figure 3). Going from v1 to v4 raised our score from 0.18 to 0.50. However, that step connected the belief weighting (which had never actually been wired in), the new search kernel and a risk penalty all at once, so we cannot say which change mattered. In local games, Stockfish on each board was not clearly better than our kernel, and most fog terms made no detectable difference.

![Figure 3](figures/fig3_arena.png)
*Figure 3. Arena score per version, with 95% Wilson intervals (filled: at least 100 games). Scores are not adjusted for opponent strength, and the field got stronger over time.*

After that, we worked in a loop: look at losses, name a type of mistake, add a penalty for it, run a short self-play test, and ship or reject. Table 2 lists what we tried. None of it moved the arena score.

**Table 2.** Mistakes we tried to patch.

| Mistake | Patch | Result |
|---|---|---|
| Captures recaptured by hidden pieces | Capture-risk penalty fitted on 33k arena captures | Kept; 7-3-2 and 8-4 locally (not significant) |
| Pieces taken by unseen attackers | Exposure and invisible-attack terms | No detectable difference (6-9, 5-7) |
| Hanging pieces in general | Penalty on unsafe destination squares | No detectable difference over 133 games |
| Blunders the search noticed too late | Extra safety and verification passes (v15-v17) | No improvement on 667 replayed positions |
| Averages dominated by boards with a forced king capture | Win-probability scoring; capped king values | Win probability worse (3-13, significant); capping made no difference |

To understand why, we looked closely at 30 confirmed mistakes. The planner rated the losing move about 800 centipawns (cp) better than the safe one, and it did so consistently across boards. Every penalty we added was worth 50-100 cp, so none of them could flip the decision. The source of the 800 cp was surprising. On the true board, the bot's own search saw the losing move as about four pawns worse. Plain Stockfish on the sampled boards still rated it 144 cp worse. Only after our value wrapper and averaging did the two moves look about equal. The error was being created when values were combined across boards, before any penalty applied. Section 4 tests this on a larger scale.

### 3.4 Opponent modelling

None of our opponent-modelling attempts helped. Predicting the opponent's move with the diffusion model went 8-8 in self-play. Recognising the opponent from its opening worked only 11-25% of the time, which was not enough for a per-opponent prior to beat the general one. A model of what the opponent can see went 1-11. We also trained a value network on arena outcomes. It predicted game results well, but when it picked moves directly it blundered on 28-37% of moves, against 9.1% for v14 on the same positions.

## 4. Why the bot did not do better

More thinking time was not the answer. One top-10 team used about 0.3 s per move, and tripling our planner's time only helped before move 20 (blunders fell 2.6 points in the opening). Seeing too little was not the answer either. Against opponents of similar strength, our moves were exactly as exposed to possible hidden attackers as top teams' moves (25.4% of possible boards for both).

The difference was in which moves we chose. Against opponents rated 1400-1750, v14 made a move that loses at least two pawns on the true board, when a safe move existed, 6.0 times per 100 moves. Every group of teams we compared against, including lower-rated ones, did this 1.8-3.0 times per 100. Using a simple model of score against material, those extra losses cost about 0.26 points per game. That is roughly the whole gap between our score against these opponents (0.62) and top teams' score (0.89).

To find where these moves came from, we used a benchmark of 1,074 real positions from v11's arena games. Each move is graded by Stockfish on the true board, and a move counts as a blunder if it is at least 300 cp (about a minor piece) worse than the best move. Figure 4 shows the results. The blue rows re-run v11's planner with different information. The orange rows score every move on the same 48 boards with plain Stockfish and then apply a simple rule. We wrote down predictions for the orange rows before running them, and three of the four held.

![Figure 4](figures/fig4_blunders.png)
*Figure 4. Blunder rate on 1,074 positions from v11's games (right) and each variant's difference from v11's planner, with 95% bootstrap intervals. Blue: v11's planner. Orange: plain Stockfish on the same boards, with the decision rule applied afterwards.*

Given only the true board, v11's planner blundered 3.9% of the time instead of 10.7%, so it played well once it knew the position. But guaranteeing that the true board was among its candidates, or giving it a quarter of the weight, did nothing. Plain Stockfish averaged over the same boards was only slightly better than v11 (8.9%; -1.8 points, 95% CI [-3.5, -0.1]). In positions that were still undecided (best move within ±5 pawns), it was no better at all (8.5% against 8.7%). A stronger evaluator was therefore not the fix. The weighting was. Giving the true board 25% weight in a plain average cut blunders to 4.1% (-4.8 points relative to the plain average, [-6.2, -3.5]), close to perfect information. The same change inside v11's planner did nothing (+1.3 points). Three parts of v11's rule (Section 2) do not depend on the weights at all: the worst-board term, which is a fifth of every move's value; the 30% uniform mix used to draw boards; and the 50/50 uniform mix in the king-loss filter. A better belief therefore had little way to change v11's decisions. We did not test which of these parts mattered most. The one prediction that failed was that letting king-capture values dominate the average causes blunders: capping them made no difference, and the two rules picked the same move 96% of the time.

We ran two checks on these numbers. Plain Stockfish on the true board still shows 2.5% "blunders", but all of them are in positions that were already decided, where the 300 cp rule separates losing from losing badly. That 2.5% is the floor of the metric. Also, in 54 positions (5%) the v11 tracker had collapsed to a single wrong board, sometimes with impossible material such as a third knight with all eight pawns still on the board. Twenty-one of these happen even on an idle machine, so this was a real tracker failure; the rest were caused by the tracker's time limit under heavy load. Leaving these positions out does not change any conclusion.

Our testing process also hid all of this. Of the 35 self-play A/B tests (matches between two versions of our bot) we logged, 3 were significant at p < 0.05, close to the 1.75 expected by chance. The build that passed its tests as "v13" went 8-20 in the arena. Re-testing the positions where the bot had erred made fixes look better than they were: 70% of "fixed" mistakes also changed when the unchanged bot was simply run again. Finally, arena versions v15-v17 shipped an older belief model because of a packaging bug. That turned off the features those versions were meant to test, and because the bot was designed to keep playing when a component failed, the problem only showed up in our private logs.

## 5. What we got wrong technically

The biggest mistake was making the combination rule robust in a way that ignored the belief. The worst-board term and the two uniform mixes were there to protect us when the belief was wrong, but together they left the weights with little influence on the decision (Section 4). A risk measure computed over the belief's own distribution, such as the CVaR ranking we used later, keeps some protection without throwing the belief away.

We also split the time budget badly between the number of boards and the search depth on each one. The planner ran a full engine search on a small number of boards. But a stronger evaluator bought only 1.8 points of blunder rate, and nothing in positions that were still undecided, while the true board was among the 48 sampled boards only 46% of the time. The bot we started at the end went the other way: it scored 512 boards with a cheap, exact capture outcome, and it scored above 0.5 against our earlier PIMC versions before we added any equilibrium search (Section 6).

Our opponent model was wrong in a way that mattered. The board weights treated the opponent's unseen move as uniformly random among legal moves. Real players give a hidden check when one is available 16% of the time, compared with 5% under that model. As a result we underrated exactly the boards where our king was in danger, by 2-9x, and these showed up as king captures in the new bot's losses (Section 6).

The patches attacked symptoms downstream of the error. They were additive penalties of 50-100 cp applied after aggregation, against an error of about 800 cp that the aggregation itself created. No penalty of that size could flip those decisions. The fix had to change how values were combined.

The tracker traded correctness for bounded memory and time. The 100,000-board cap with random truncation lost the true board in 13-16% of decisions. The 1.5 s wall-clock limit per update made its output depend on machine load, and in 5% of benchmark positions it collapsed to a single wrong board. Truncating by likelihood and keeping the over-approximate tracker as a sound fallback fixed the first problem. The second needed a budget counted in boards or nodes rather than seconds.

Wall-clock budgets in the search caused the same kind of problem for evaluation. The same bot on the same positions changed 41% of its moves between runs, so our A/B tests and replays could not separate small changes, and fixed node budgets would have made replays repeatable. Similarly, the bot was designed to keep playing if a component failed to load. That kept it in games, but it also hid the packaging bug that silently removed the belief model's features in v15-v17.

The bot described in Section 6 changes most of these choices at once. It scores many boards cheaply, ranks moves with a risk measure computed over the belief, and with GT-CFR reasons about the opponent's replies.

## 6. Future work: an equilibrium-search bot

When the evidence pointed at the decision rule, we stopped patching and started a replacement planner. It was still in progress when the competition ended. It draws 512 boards, half from the belief and half uniformly from the tracker's set, so that boards the model underrates still get considered. It scores every move on every board and ranks moves by their conditional value at risk (CVaR), the average over their worst 20% of boards, rather than by the overall average. On top of this we added GT-CFR, which runs regret minimisation over a small game tree that includes the opponent's replies, with our own fast search kernel evaluating the leaves. Two further changes mattered: a candidate list chosen half by value and half by capture safety, and a time budget based on the clock.

In local games against our own earlier bots it looked promising (Table 3), but we do not know whether it would have worked in the arena. Most of its development ran at a longer clock, 10 minutes plus 5 seconds per move, where the best builds scored 0.78-0.83. At the arena clock (3+2), the same build fell to 0.44 over 8 games. Once we added the clock-based time budget it scored 20.5/26 (0.79) at 3+2 and never lost on time, but it was tight: its lowest clock in a game was a median of 60 s, and one game got down to 5.5 s. All of these were local games against our own bots, not in the arena's environment or against other teams. The next steps were to make its search faster, so it has a safe margin at 3+2, and then to test it under arena conditions. Two patterns held even at these small sample sizes: GT-CFR beat ranking moves by CVaR alone, and copying more of Obscuro's machinery made the bot worse at our compute budget.

**Table 3.** Local game sets against our earlier bots (v8, v11, v14, and v14 with a naive opponent model), in the order we ran them. Score ± 1 standard error, number of games in parentheses. Each row adds to the one above unless it says otherwise.

| Configuration | Clock | Score |
|---|---|---|
| Lean bot: CVaR over 512 boards (3 sets pooled) | 3+2 | 0.57 ± 0.05 (104) |
| Same, longer clock | 10+5 | 0.58-0.62 (26 each) |
| + GT-CFR with our search kernel at the leaves | 10+5 | 0.78 ± 0.09 (23) |
| + belief-guided tracker cap, more varied tree boards | 10+5 | 0.69 ± 0.09 (26) |
| + more of Obscuro's design: Stockfish leaves, more boards in the tree, its schedule and subgame method (4 variants) | 10+5 | 0.52 ± 0.06 (62) |
| Instead: fewer tree boards, chosen by move value | 10+5 | 0.64 ± 0.11 (18) |
| + candidate list by value and capture safety | 10+5 | 0.83 ± 0.07 (26) |
| Same, arena clock | 3+2 | 0.44 ± 0.18 (8) |
| + time budget from the clock (final) | 3+2 | **0.79 ± 0.08** (26) |

Building it also produced three findings that apply to our main bot. An earlier equilibrium solver missed the goal we set for it in advance (at most 4% avoidable losses on replay; it reached 5.7%, against 6.8% for v14), so we dropped it. The new bot's remaining losses were mostly king captures, and studying them exposed a flaw in our opponent model: our board weights treated the opponent's unseen move as random, but in arena games players give a hidden check 16% of the time when one is available, compared with 5% if moves were random. Finally, strategy fusion, the textbook weakness of PIMC, was not the cause of those losses; it cost about 0.03 win probability on average.

## 7. AI use statement

*[Each member should edit their own part.]*

Almost all of the code in our repository was written with Claude Code, Anthropic's coding assistant. We decided what to build and how to judge it: the components, the experiments, and what counted as success. The assistant wrote the implementation, tests and analysis scripts. We checked its work with independent tests: comparing the C++ search against the Python version, confirming the tracker never lost the true board on 1.19M arena decisions, parity tests for the exported belief model, and replays of real arena positions.

The assistant also proposed and ran many of the diagnostic analyses, and we chose which ones to follow up. Some early conclusions reached with its help turned out to be wrong, and this report gives the corrected versions. For example, an early grading method based on our own search kernel was biased toward our planner, and a result that "70% of mistakes were fixed" was mostly noise. The literature summaries in our research notes were written with AI help, and we checked the papers we cite against the originals. This report was drafted with AI from our notes and results and then revised by us.

*[Each member: list the design decisions that were yours. Harrison: the diffusion formulation, judging bots by games against varied opponents, stopping PIMC tuning in favour of a new method, no king-specific rules. David: … Christine: …]*

## 8. Contributions

Christine built the board tracker: the exact Python version, the C++ rewrite that made it 43 times faster, the analysis showing that the true board was lost at the cut rather than never generated, and the path-weighted, 300,000-board version. Harrison built the belief model end to end (data pipeline, inputs and capture marks, training, evaluation and deployment), the tracker-input model, the comparisons with top teams, the aggregation experiment in Section 4, and the rebuilt bot with GT-CFR. David built the PIMC planner with its C++ search kernel and Stockfish evaluator, designed the decision rule and its risk terms, shipped every arena version from v2 to v18, and ran most of our self-play tests.
