# Fog-of-War Chess Bot: Final Report

**Team "baby there's no plane":** Harrison Liang, David Coll, Christine Onianwa
6.7980 Fall 2026, final project report

## 1. Overview

Our bot had three parts. A tracker kept the set of boards consistent with everything we had seen. A diffusion model estimated how likely each of those boards was. A planner sampled boards, searched each one with a chess engine, and averaged the results, an approach known as Perfect Information Monte Carlo (PIMC).

The tracker and the belief model both ended up working well, but the bot as a whole did not. Our arena score jumped with our first few versions and then stayed flat through 15 more. We finished at Elo 1577, 46th of 65 teams on the leaderboard. Most of this report is about why. Our best explanation, supported by an experiment in Section 4, is that the planner combined values across boards in a way that wasted the information the first two parts provided. Patching individual mistakes on top of that planner could not fix the underlying problem, and we only rebuilt the decision rule late.

## 2. Approach and course connections

In Fog-of-War chess each player sees only the squares their own pieces can reach, and a game is won by capturing the king. The arena clock is 3 minutes plus 2 seconds per move, which leaves a few seconds per decision.

In the terms of the course, this is a two-player zero-sum game with imperfect information. At each move our information set is the set of boards consistent with every observation so far, and a good move has to work across that whole set. The course covered two ways to act in such games. Regret-minimisation methods compute strategies that hold up against a strong opponent. These include counterfactual regret minimisation (CFR) and its variant CFR+, and search-based versions such as ReBeL (Recursive Belief-based Learning), Student of Games and Obscuro. PIMC is simpler: sample boards from the information set, solve each one as ordinary chess, and average the move values. Its known weaknesses are strategy fusion (it acts as if it could play a different move on each board) and ignoring what the opponent knows. We chose PIMC anyway because it let us use Stockfish directly, and moved to an equilibrium method (growing-tree CFR, or GT-CFR, as used in Obscuro) only at the end.

Every move went through the same steps. The tracker produced the set of consistent boards and the belief model weighted them. The planner then sampled some of those boards, scored each candidate move on each sampled board, and combined the scores into a single choice. Our risk terms were part of that last step.

## 3. What we tried

### 3.1 Tracking

The tracker starts from the initial position. After every observation it expands each board by every opponent move consistent with what we saw and throws out boards that contradict it. To bound memory, the set was capped at 100,000 boards, and above the cap a random subset was kept.

The cap turned out to be a serious bug that failed silently. Black has to account for one more unseen move than white, so its sets are about ten times larger, and a random cut often discarded the true board. Once dropped, the true board never came back. In our own games the true board was missing in 13-16% of decisions, and in 20-30% of decisions between moves 11 and 40.

We fixed this in three steps. First, keeping the boards the belief model rated most likely, instead of a random subset, raised the chance of keeping the true board from 66/26/11% to 96/91/77% for sets of 1.5-4k, 4-10k and 10-20k boards. This was also a large part of why we had scored 36% as black and 70% as white in local games. Second, ordering the tracker's own cap by likelihood cut the rate of losing the true board from 10.4% to 0.8% (as white). Third, a looser per-piece tracker, which over-approximates the set, never lost the true board on any of the 13,751 arena games we downloaded (1.19M decisions).

Keeping the true board did not by itself improve play. On the 1,074-position benchmark described in Section 4, making sure the true board was among the planner's candidates changed the blunder rate by only -0.2 points.

### 3.2 Belief model

The tracker tells us which boards are possible but not which are likely, so we trained a model to predict the hidden part of the board from what we have seen. Everything is computed from our own observations and moves. The board is mirrored when we play black, so our pieces always start on the first two ranks.

Each of the 64 squares gets four inputs. The first is what we currently see there (nothing, one of our pieces, or a visible enemy piece). The second is the last enemy piece we saw there, and the third is how long ago that was (1, 2, 3-5 or 6+ plies). The fourth is a mask showing which squares are hidden. We add "capture marks": when one of our pieces disappears without us moving it, an enemy piece must be standing on that square, and we record its type if we saw which piece left its square. Three global inputs complete the picture: the enemy pieces still on the board (the starting set minus what we have captured), the move number, and the side to move. The model is a 4-layer transformer of width 128 with 4 attention heads (0.81M parameters) over 73 tokens: the 64 squares, 7 piece-count tokens, and the move and side tokens. For every hidden square it outputs a distribution over empty or one of the six enemy piece types.

We trained it as a masked discrete diffusion model. During training, a random fraction of the hidden squares are filled in with their true contents, and the model learns to predict the rest. One network therefore gives both a one-shot predictor, with every hidden square masked, and a step-by-step sampler that fills squares in over a few passes. The training data were 19,263 arena games from 50 teams. We tested on 4,938 games (814k positions) from five other teams that the model never saw, which matters because opponents differ a lot in style. Each configuration was trained with a single seed.

In the bot, the model runs once per move with every hidden square masked. A board from the tracker is scored by adding up the log-probabilities of its contents on the hidden squares, which treats the squares as independent. This is much cheaper than the exact likelihood, but it ignores correlations between squares, such as pawn structure. Up to 1,536 boards per move were scored this way. Their weights were then sharpened or flattened with a temperature, and in v11 mixed 70/30 with a uniform distribution, before the planner sampled from them. The deployed model is quantised to 8-bit integers. It is 0.95 MB, agrees with the full-precision model on 99.6% of squares, and scores a batch in about 0.2 s on the arena's two CPUs.

As a model it worked well (Table 1). On the held-out teams it needed 0.27 bits per hidden square, against 0.85 for a frequency baseline and 1.63 for assuming pieces stay where we last saw them. Capture marks and more training data (17k to 30k replays) each helped a little. The middlegame was hardest: 0.35 bits per square for moves 11-30, against 0.17 in the first 10 moves. Its probabilities were well calibrated, with an expected calibration error of at most 0.005 for every piece type (bishops and rooks were slightly overconfident between 0.6 and 0.9). The model's own uncertainty also matched its actual error square by square.

**Table 1.** Belief model quality on five held-out teams (95% confidence intervals in brackets). Bits are per hidden square; lower is better.

| Model | Bits per hidden square | Bits per square, true board | Accuracy |
|---|---|---|---|
| Diffusion + capture marks | **0.271** [0.269, 0.274] | **0.281** | 0.889 |
| Diffusion, no capture marks | 0.288 | 0.296 | 0.885 |
| Frequency prior (by move and square) | 0.848 | – | – |
| Last seen position | 1.630 | – | – |

Table 2 breaks this down by piece. Overall accuracy is high mainly because most hidden squares are empty (95% correct). Squares holding an enemy piece are labelled correctly 55-87% of the time, depending on the piece. For locating a given piece, the true square is the model's first choice 40-63% of the time for pieces and among its top three 79-85% of the time. The enemy king was located best: 72% of the model's king probability lay within one square of the true king.

**Table 2.** Per-piece results on held-out teams. Accuracy: share of hidden squares holding that piece that the model labels correctly. Top-1 and top-3: how often the true square is the model's most likely, or among its three most likely, squares for that piece.

| Piece | Accuracy | Top-1 | Top-3 |
|---|---|---|---|
| Empty square | 0.954 | – | – |
| Pawn | 0.869 | 21%* | 56%* |
| Knight | 0.664 | 49% | 85% |
| Bishop | 0.639 | 46% | 84% |
| Rook | 0.606 | 40% | 79% |
| Queen | 0.547 | 63% | 79% |
| King | 0.547 | 63% | 84% |

*Pawns share probability across several pawns, so the rank of a single pawn understates the model.

The model has known limits. Capture marks older than about six plies carry little information. It never sees where we captured or immediate recaptures. It does not account for unseen promotions (about 3% of positions). When we sampled whole boards from it in two passes, the boards were sometimes incoherent, with too many doubled pawns. This is the same kind of correlation that the bot's independent per-square scoring ignores.

Inside the bot, however, better predictions did not lead to better moves. Flattening the distribution (temperature 3) gave the true board the highest likelihood, which is the best-calibrated setting. But the planner then sampled implausible boards too often, and the sharper temperature 1 won more games (15-8-1, not significant). Other weightings and calibration fixes changed the planner's decisions by at most 0.6 points. Even putting 25% of the weight directly on the true board did not reduce the v11 planner's blunders. Section 4 shows that this was a property of the planner rather than of the belief.

### 3.3 Planner and patches

The planner first used our own C++ alpha-beta search (4.3M nodes/s) and later Stockfish 19 on each board. It also used hand-written "fog terms", such as how exposed our king was to squares we could not see. Each round it sampled about 16 boards, scored a shortlist of moves on each, and picked a move using a mix of the average and the worst case.

The only clear improvement in the arena came early (Figure 1). Going from v1 to v4 raised our score from 0.18 to 0.50. However, that step connected the belief weighting (which had never actually been wired in), the new search kernel and a risk penalty all at once, so we cannot say which change mattered. In local games, Stockfish on each board was not clearly better than our kernel, and most fog terms made no detectable difference.

![Figure 1](figures/fig1_arena.png)
*Figure 1. Arena score per version, with 95% Wilson intervals (filled: at least 100 games). Scores are not adjusted for opponent strength, and the field got stronger over time.*

After that, we worked in a loop: look at losses, name a type of mistake, add a penalty for it, run a short self-play test, and ship or reject. Table 3 lists what we tried. None of it moved the arena score.

**Table 3.** Mistakes we tried to patch.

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

### 3.5 Rebuilding the decision rule

Once the evidence pointed at the decision rule, we stopped patching and built a new "lean" bot around an explicit way of handling risk. It draws 512 boards, half from the belief and half uniformly from the tracker's set, so that boards the model underrates still get considered. It scores every move on every board and ranks moves by their conditional value at risk (CVaR), the average over their worst 20% of boards, rather than by the overall average. On top of this we added GT-CFR. It runs regret minimisation over a small game tree that includes the opponent's replies, with Stockfish at the leaves. Two further changes mattered: a candidate list chosen half by value and half by capture safety, and a time budget based on the clock.

Table 4 shows the game sets we ran. The final version scored 20.5/26 (0.79) at the arena time control against a pool of our earlier bots, including 10/16 against v14 over the last three sets. These are small samples against our own bots, and we never submitted this version to the arena, so we treat the result as encouraging rather than proven. Two patterns were consistent even at this scale. GT-CFR beat ranking moves by CVaR alone, and copying more of Obscuro's machinery made the bot worse at our compute budget.

**Table 4.** Local game sets against our earlier bots (v8, v11, v14, and v14 with a naive opponent model), in the order we ran them. Score ± 1 standard error, number of games in parentheses. Each row adds to the one above unless it says otherwise.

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

This work produced two other findings. First, an earlier equilibrium solver missed the goal we set for it in advance (at most 4% avoidable losses on replay; it reached 5.7%, against 6.8% for v14), so we dropped it. Second, the new bot's remaining losses were mostly king captures, and studying them exposed a flaw in how we modelled the opponent. Our board weights treated the opponent's unseen move as random. In the arena games, players give a hidden check 16% of the time when one is available, compared with 5% if moves were random, so we underestimated hidden checks by 2-9x. Strategy fusion, the textbook weakness of PIMC, was not the cause; it cost about 0.03 win probability on average.

## 4. Why the bot did not do better

More thinking time was not the answer. One top-10 team used about 0.3 s per move, and tripling our planner's time only helped before move 20 (blunders fell 2.6 points in the opening). Seeing too little was not the answer either. Against opponents of similar strength, our moves were exactly as exposed to possible hidden attackers as top teams' moves (25.4% of possible boards for both).

The difference was in which moves we chose. Against opponents rated 1400-1750, v14 made a move that loses at least two pawns on the true board, when a safe move existed, 6.0 times per 100 moves. Every group of teams we compared against, including lower-rated ones, did this 1.8-3.0 times per 100. Using a simple model of score against material, those extra losses cost about 0.26 points per game. That is roughly the whole gap between our score against these opponents (0.62) and top teams' score (0.89).

To find where these moves came from, we used a benchmark of 1,074 real positions from v11's arena games. Each move is graded by Stockfish on the true board, and a move counts as a blunder if it is at least 300 cp (about a minor piece) worse than the best move. Figure 2 shows the results. The blue rows re-run v11's planner with different information. The orange rows score every move on the same 48 boards with plain Stockfish and then apply a simple rule. We wrote down predictions for the orange rows before running them, and three of the four held.

![Figure 2](figures/fig2_blunders.png)
*Figure 2. Blunder rate on 1,074 positions from v11's games (right) and each variant's difference from v11's planner, with 95% bootstrap intervals. Blue: v11's planner. Orange: plain Stockfish on the same boards, with the decision rule applied afterwards.*

Given only the true board, v11's planner blundered 3.9% of the time instead of 10.7%, so it played well once it knew the position. But guaranteeing that the true board was among its candidates, or giving it a quarter of the weight, did nothing. Plain Stockfish averaged over the same boards was only slightly better than v11 (8.9%; -1.8 points, 95% CI [-3.5, -0.1]). In positions that were still undecided (best move within ±5 pawns), it was no better at all (8.5% against 8.7%). A stronger evaluator was therefore not the fix. The weighting was. Giving the true board 25% weight in a plain average cut blunders to 4.1% (-4.8 points relative to the plain average, [-6.2, -3.5]), close to perfect information. The same change inside v11's planner did nothing (+1.3 points). The way v11 combined boards (a shortlist, a mix of average and worst case, and risk penalties) did not respond to board weights, so a better belief model could not have helped it. We did not test which of those parts was responsible. The one prediction that failed was that letting king-capture values dominate the average causes blunders: capping them made no difference, and the two rules picked the same move 96% of the time.

We ran two checks on these numbers. Plain Stockfish on the true board still shows 2.5% "blunders", but all of them are in positions that were already decided, where the 300 cp rule separates losing from losing badly. That 2.5% is the floor of the metric. Also, in 54 positions (5%) the v11 tracker had collapsed to a single wrong board, sometimes with impossible material such as a third knight with all eight pawns still on the board. Twenty-one of these happen even on an idle machine, so this was a real tracker failure; the rest were caused by the tracker's time limit under heavy load. Leaving these positions out does not change any conclusion.

Our testing process also hid all of this. Of the 35 self-play A/B tests (matches between two versions of our bot) we logged, 3 were significant at p < 0.05, close to the 1.75 expected by chance. The build that passed its tests as "v13" went 8-20 in the arena. Re-testing the positions where the bot had erred made fixes look better than they were: 70% of "fixed" mistakes also changed when the unchanged bot was simply run again. Finally, arena versions v15-v17 shipped an older belief model because of a packaging bug. That turned off the features those versions were meant to test, and because the bot was designed to keep playing when a component failed, the problem only showed up in our private logs.

## 5. What we got wrong technically

The biggest mistake was how the planner combined values across boards. It shortlisted moves, scored them with a mix of the average and the worst case over about 16 sampled boards, and then applied risk penalties. We built it this way to be robust when the belief was wrong, but the trade-off went too far: the rule barely responded to the board weights at all. Putting 25% of the weight on the true board changed nothing in v11's planner, while the same change in a plain weighted average cut blunders from 8.9% to 4.1% (Section 4). A risk measure computed over the belief's own distribution, such as the CVaR ranking we used later, keeps some robustness without throwing the belief away.

We also split the time budget badly between the number of boards and the search depth on each one. The planner ran a full engine search on a small number of boards. But a stronger evaluator bought only 1.8 points of blunder rate, and nothing in positions that were still undecided, while the true board was among the 48 sampled boards only 46% of the time. The rebuilt bot went the other way: it scored 512 boards with a cheap, exact capture outcome, and it scored above 0.5 against our earlier PIMC versions before we added any equilibrium search (Table 4).

Our opponent model was wrong in a way that mattered. The board weights treated the opponent's unseen move as uniformly random among legal moves. Real players give a hidden check when one is available 16% of the time, compared with 5% under that model. As a result we underrated exactly the boards where our king was in danger, by 2-9x, and these showed up as king captures in the rebuilt bot's losses.

The patches attacked symptoms downstream of the error. They were additive penalties of 50-100 cp applied after aggregation, against an error of about 800 cp that the aggregation itself created. No penalty of that size could flip those decisions. The fix had to change how values were combined, and we only did that when we rebuilt the decision rule.

The tracker traded correctness for bounded memory and time. The 100,000-board cap with random truncation lost the true board in 13-16% of decisions. The 1.5 s wall-clock limit per update made its output depend on machine load, and in 5% of benchmark positions it collapsed to a single wrong board. Truncating by likelihood and keeping the over-approximate tracker as a sound fallback fixed the first problem. The second needed a budget counted in boards or nodes rather than seconds.

Wall-clock budgets in the search caused the same kind of problem for evaluation. The same bot on the same positions changed 41% of its moves between runs, so our A/B tests and replays could not separate small changes, and fixed node budgets would have made replays repeatable. Similarly, the bot was designed to keep playing if a component failed to load. That kept it in games, but it also hid the packaging bug that silently removed the belief model's features in v15-v17.

The rebuilt bot changed most of these choices at once. It scores many boards cheaply, ranks moves with a risk measure computed over the belief, and with GT-CFR reasons about the opponent's replies. That is consistent with it beating every PIMC version in our local games, although those games cannot separate how much each change contributed.

## 6. AI use statement

*[Each member should edit their own part.]*

Almost all of the code in our repository was written with Claude Code, Anthropic's coding assistant. We decided what to build and how to judge it: the components, the experiments, and what counted as success. The assistant wrote the implementation, tests and analysis scripts. We checked its work with independent tests: comparing the C++ search against the Python version, confirming the tracker never lost the true board on 1.19M arena decisions, parity tests for the exported belief model, and replays of real arena positions.

The assistant also proposed and ran many of the diagnostic analyses, and we chose which ones to follow up. Some early conclusions reached with its help turned out to be wrong, and this report gives the corrected versions. For example, an early grading method based on our own search kernel was biased toward our planner, and a result that "70% of mistakes were fixed" was mostly noise. The literature summaries in our research notes were written with AI help, and we checked the papers we cite against the originals. This report was drafted with AI from our notes and results and then revised by us.

*[Each member: list the design decisions that were yours. Harrison: the diffusion formulation, judging bots by games against varied opponents, stopping PIMC tuning in favour of a new method, no king-specific rules. David: … Christine: …]*

## 7. Contributions

Christine built the board tracker, first in Python and then in C++, and a later version with larger capacity and faster updates. Harrison built the belief model end to end (data pipeline from arena replays, training, deployment), the likelihood-ordered tracker cap, the comparisons with top teams, and the final rebuilt bot with GT-CFR. David built the PIMC planner with its C++ search kernel and Stockfish evaluator, added the risk terms, shipped every arena version from v2 to v18, and ran most of our self-play tests.
