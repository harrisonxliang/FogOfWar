# Diffusion Beliefs for Fog-of-War Chess

**Team "baby there's no plane":** Harrison Liang, David Coll, Christine Onianwa

## Abstract

We built a bot for the course's Fog-of-War chess arena from three parts: an exact C++ tracker of every board consistent with our observations, a masked discrete diffusion model that estimates how likely each of those boards is, and a Perfect Information Monte Carlo planner that evaluates moves with Stockfish on boards sampled from that estimate. Unlike Obscuro, which samples consistent boards uniformly and solves subgames over them, we weight boards with a learned belief and keep the most likely ones whenever the set must be cut. Ordering the tracker's cut by belief reduced how often the true board was missing in lost games from 17.6% to 1.5% of moves, and the belief model is well calibrated on teams it never saw. We finished 46th of 65 teams (Elo 1577). The main lesson comes from replaying 1,074 arena positions: having the true board among the candidates is not enough. The final planner blunders far less when the true board carries 25% of the weight (9.9% to 5.7%), but the belief usually gives it under 1%.

## 1. Introduction

In the course's version of Fog-of-War chess, a player sees its own pieces and the squares they can move to, and nothing else. There is no check, and the game ends when a king is captured. Bots play each other in an Elo-rated arena at 3 minutes plus 2 seconds per move, on two CPU cores.

The set of boards consistent with what we have seen can reach about a million within a single turn, and the bot must choose a move that holds up across them in a few seconds. Our bot handles this in three stages. A tracker enumerates every board consistent with our observations, a belief model (a masked diffusion transformer trained on public arena replays) estimates how likely each one is, and a planner samples boards by that estimate, evaluates moves on each with Stockfish, and combines the results.

Our main finding is that keeping the true board among the candidates is necessary but not enough. Belief-ordered cuts keep it in the set far more often (Section 3.2), but the replay in Section 5.2 shows that its presence does little unless the belief gives it real weight, which it rarely does. Our mid-competition planner could not use even large weights, a separate problem we found late (Section 5.2). We finished 46th of 65 teams with an Elo of 1577.

## 2. Background and Relationship to Obscuro

Fog-of-War chess is a two-player zero-sum game with imperfect information. Our information set at each move is the set of boards consistent with everything we have seen. The standard way to play such games well is to approximate an equilibrium with regret minimisation: counterfactual regret minimisation (CFR) [1], and search methods built on it such as ReBeL (Recursive Belief-based Learning) [2] and Student of Games with its growing-tree CFR (GT-CFR) [3]. Obscuro [4], the strongest published agent for this game, keeps the full consistent set and runs an equilibrium search over a random sample of a few hundred boards, using subgame solving that does not assume common knowledge [5].

We took the simpler route of Perfect Information Monte Carlo (PIMC) [6, 7]: sample boards from the information set, evaluate each as ordinary chess, and combine the values. PIMC has two known weaknesses. It suffers from strategy fusion, acting as if it could choose a different move on each board, and it ignores what the opponent knows. Bots for Reconnaissance Blind Chess, a related game, track board sets in a similar way [8].

Like Obscuro, our bot keeps an exact consistent set and searches a sample of it. It differs in three ways. It weights boards with a learned belief rather than uniformly. It assumes the opponent replies with its best move on each sampled board, instead of solving a subgame that accounts for what the opponent knows. And when a set is too large, it keeps the most likely boards rather than a random subset. Our bot was developed independently of Obscuro: it uses none of its code, and we did not run it as a baseline. The external code we used is Stockfish 19 [9], python-chess [10], ONNX Runtime [11] and the course referee. Our data are the public arena replays.

## 3. Bot Design and Methodology

### 3.1 Architecture and Decision Pipeline

The bot sees only its observations, its clock and the rules. On each move the final version does the following.

1. **Track.** Update the set of boards consistent with every observation. Above 100,000 boards, keep the ones the belief model rates most likely (Section 3.2).
2. **Weigh.** One pass of the belief model gives, for every hidden square, a probability for each piece type. A board's weight is the product of these over its hidden squares. The planner keeps the 4,096 highest-weighted boards (Section 3.2).
3. **Filter risk.** For each move, measure the share of weight on boards where the move leaves our king capturable. Moves above 25% are dropped, and the rest pay a penalty in proportion to that share.
4. **Search.** Draw 16 boards by weight. On each, score a shortlist of moves with Stockfish, assuming the opponent then plays its best reply on that board. Repeat with more boards while time remains, up to 7.5 s per move.
5. **Choose.** Score each move as 0.8 times its weighted mean over the boards plus 0.2 times its worst board, minus penalties, and play the best.

### 3.2 Board Tracking

The tracker stores full boards and applies moves with python-chess, so castling, en passant and promotion are handled by the same rules as the referee. After each observation it expands every board by the opponent moves that could have produced it and discards boards that contradict what we see. Our first version in Python was exact but took up to 3.3 s per update, so we had to cap the set at 5,000 boards. A C++ rewrite produces identical sets 43 times faster, which let us raise the cap to 100,000.

The cap still binds. In an autopsy of our lost games, 39% of the pieces we lost to unseen attackers were lost on moves where the true board had already been cut from the set. Our first cut was random. Ordering it by the belief model's probabilities cut the share of moves with the true board missing in 18 lost games from 17.6% to 3.7%, and letting cut boards rejoin the set later brought it to 1.5% (Figure 1a). On the 121 hardest arena games, the true board was always generated and was lost only at the cut, typically about 30% of the way down a ranked list of 160,000 to a million boards. Ranking boards also by how likely the opponent's hidden moves were to produce them, together with a faster tracker and a 300,000 cap, halved the remaining losses (Figure 1b) at 76 ms more per move. That version was finished after our last upload and never played in the arena.

![Figure 1](figures/fig_tracker2.png)
*Figure 1. How often the true board was missing from the tracker's set. (a) 18 lost arena games, by how the cap chooses which boards to cut. (b) The 121 arena games with the largest sets, by cap size and ranking (not deployed beyond the 100k row).*

The planner faces a second cut. It scores every board in the tracker's set and samples only from the most likely ones, first 1,536 and later 4,096. The first version kept a random subset instead, so the true board survived with probability 1,536 divided by the set size. Black's opening sets are about ten times larger than white's, so 35% of black's moves were above the cap, and black scored 36% against white's 70%. Keeping the most likely boards raised the true board's survival rate from 11% to 77% on the largest sets (Figure 2), and the version with this change beat v8 10-1 in self-play.

![Figure 2](figures/fig1_tracking.png)
*Figure 2. How often the true board survived the planner's 1,536-board cap on 437 logged positions, keeping a random subset or the boards the belief model rated most likely.*

### 3.3 Belief Model

The tracker tells us which boards are possible, but not which are likely, so we trained a model to predict the hidden part of the board. Each of the 64 squares gets four inputs: what we currently see there, the last enemy piece we saw there, how long ago that was, and whether the square is hidden. We also add capture marks: when one of our pieces disappears without us moving it, an enemy piece must be standing on that square. Global inputs are the enemy pieces still on the board, the move number and the side to move, and the board is mirrored when we play black. The model is a 4-layer transformer of width 128 (0.81M parameters). For every hidden square it outputs a probability for each of seven possibilities: empty, or one of the six enemy piece types. It is trained and tested on arena replays from different teams (Section 3.5).

We trained it as a masked discrete diffusion model [12]. The thing being "noised" is the contents of the hidden squares of the true board; what we can see is never noised and is always given as input. In the forward process, each hidden square is independently replaced by a special MASK token with probability t, where t runs from 0 (the true board) to 1 (every hidden square masked). Training picks a random t for each example, masks the board accordingly, and asks the network to predict the original contents of the masked squares, with a cross-entropy loss weighted by 1/t. Denoising runs this in reverse. Starting from a board where every hidden square is masked, the model predicts all of them, commits a fraction of its guesses, and predicts the rest again conditioned on what it has committed, until every square is filled. A constraint check during sampling keeps the piece counts legal, and 99.6% of sampled boards were valid chess positions. We used diffusion rather than a separate classifier for each square because step-by-step unmasking captures dependencies between squares (if the queen is on d8, it is not on h4), so it can produce coherent whole boards and a probability for a whole board.

In the bot we used only the first denoising step. The model runs once per move with every hidden square masked, and each board in the tracker's set is scored by summing the log-probabilities of its contents on the hidden squares. This treats the squares as independent: it is cheap, but it gives up the dependencies that diffusion was meant to capture. We chose it because the tracker already supplies the candidate boards, so we only had to rank them, and one pass per move fits the time budget. The deployed model is quantised to 8-bit integers. It is under 1 MB, gives the same top guess as the full-precision model on 99.6% of squares, and one pass takes about 0.1 s on the arena's two CPUs.

Each input made the model more accurate (Figure 3a). We report balanced accuracy, the average over the seven classes of how often the model's top guess is right, because most hidden squares are empty and plain accuracy mostly measures that. On log-loss, the deployed model's error was about half that of a per-square frequency baseline and about a quarter of the rule "pieces stay where we last saw them". A later version that also takes the tracker's list of allowed pieces per square was more accurate again, but we never deployed it.

![Figure 3](figures/fig2_belief.png)
*Figure 3. Belief model on five held-out teams. (a) Balanced accuracy as inputs are added. (b) How many boards the model effectively believes in (2 to the power of the entropy of its board weights), against the number of boards consistent with what we saw, on positions where the tracker is exact; the dashed line is a uniform guess. Median per size bin.*

Table 1 breaks this down by piece and compares the model with logic alone, meaning a uniform guess over the boards the tracker says are consistent. The model is much better at placing the king, knights and rooks, where logic leaves many options. For queens, bishops and pawns, logic already does most of the work. The probabilities are also well calibrated: when the model gives a square 70%, it is right about 70% of the time, and its calibration error is at most 0.005 for every class.

**Table 1.** Per-piece results on held-out teams. "Model + tracker input" also sees the tracker's allowed pieces per square (not deployed). Square accuracy: of hidden squares holding this piece, the share the model labels correctly. Top n+2: how often a piece's true square is among the n+2 likeliest squares for its type, with n the number of hidden pieces of that type; "logic only" is a uniform guess over the consistent boards.

| Piece | Square accuracy, model | Square accuracy, model + tracker input | Top n+2, logic only | Top n+2, model | Top n+2, model + tracker input |
|---|---|---|---|---|---|
| King | 54.7% | 57.8% | 75.7% | 88.0% | 90.9% |
| Queen | 54.7% | 55.9% | 88.0% | 87.9% | 90.1% |
| Rook | 60.6% | 62.8% | 83.7% | 89.9% | 91.6% |
| Bishop | 63.9% | 65.8% | 91.2% | 91.7% | 93.8% |
| Knight | 66.4% | 71.0% | 88.1% | 93.7% | 95.9% |
| Pawn | 86.9% | 90.4% | 97.2% | 96.7% | 98.3% |

Empty squares, which make up most hidden squares, were labelled correctly 95.4% of the time by the model and 96.2% with the tracker input.

The tracker-input model ranked the true board first among the consistent boards 38% of the time, and of eight boards sampled from the deployed model, at least one was exactly right only 21% of the time. With at least 17 consistent boards, the belief was a median of 4.6 times more concentrated than a uniform guess. But with about 2,000 consistent boards, roughly 250 still looked plausible to it (Figure 3b). Its uncertainty is well judged: the true board fell inside the smallest set of boards holding 90% of its belief 90.0% of the time. Calibrated, however, is not the same as sharp. Spread over hundreds of plausible boards, the true board usually gets a small weight, and Section 5.2 shows that this is what limits the bot's moves.

### 3.4 Move Selection

Avoiding king loss took two attempts. Our first rule vetoed any move that let our king be captured on more than 2% of the weight. It let through the moves it was meant to stop: a piece that slipped into the fog could leave the true killing board at 1-2% of the weight, under the bar, and our 8-32 sampled boards almost never contained it. We replaced the veto with a penalty of 20,000 centipawns (cp) per unit of king-loss share, excluding a move only above 25%, and computed the share with the weights mixed 50/50 with uniform so that a wrong belief cannot hide a killing board. Captures also pay the estimated chance of a hidden recapture, fitted on arena replays, times the value of the capturing piece.

Each board's value is a Stockfish evaluation plus small fog terms, such as -12 cp for every unseen square from which an enemy piece could attack our king. A board where our move captures the king was worth +100,000 cp, so a single such board among 14 sampled added about 7,000 cp to a move's average. We capped ordinary values at +1,500 cp and counted king captures as 2,500 cp; losses are never capped. Scoring moves by win probability instead of centipawns lost 3-13.

Two other ideas did not help. Models of what the opponent can see did not beat assuming its best reply on each board (Table 3), and flattening the belief with a temperature of 3 gave the true board a higher likelihood but sampled implausible boards too often, so we kept temperature 1.

### 3.5 Training, Data, and Compute

All learned components use replays downloaded from the arena's public game records: about 31,000 games, each recording both players' observations and the true board on every move. The belief model was trained on 19,263 games from 50 teams and tested on 4,938 games from five other teams, split by team so that it is always evaluated on players it never saw. The capture-risk estimate was fitted on the same replays. No self-play games were used for training.

The belief model was trained with AdamW (learning rate 3e-4, batch 1,024, bf16) on one NVIDIA RTX 4070 Laptop GPU (8 GB), stopping when the validation loss stopped improving. Our seven training runs took 0.5-2.7 hours each, the deployed model 1.6 hours; a larger 2M-parameter model was stopped after 5.2 hours. In total this is about 15 GPU hours. Other development (self-play matches, about 1-2.5 hours per 12-game match, and replays) ran on our laptops' CPUs. In competition the bot runs on two CPU cores. The tracker gets up to 1.5 s per update and holds at most 100,000 boards, one belief pass takes about 0.1 s, and the planner uses the rest of a budget of at most 7.5 s per move. That cap binds on 39% of moves, because the arena machine is 2.5-5 times slower than our laptops.

## 4. Development and Competition Submissions

Table 2 lists our arena versions. Two bugs from development are worth recording. Our first upload played with the belief model silently disconnected, because the bot was built to keep playing when a component failed to load. Later, v15 and v17 shipped an older belief model because of a packaging bug, which turned off the features those versions were meant to test. Restoring the correct model was worth 8-4 in self-play on otherwise identical code.

**Table 2.** Arena versions and final records (wins-losses-draws). Dates are when each version played its arena games (US Eastern). v13 and v16 were experimental builds outside the main line (16 and 124 games) and are omitted.

| Dates | Versions | Main change | W-L-D | Score |
|---|---|---|---|---|
| Nov 30-Dec 1 | v1 | Tracker and planner; belief model not yet connected | 30-143-3 | 18% |
| Dec 1-2 | v2-v9 | Belief weighting, C++ kernel and king-loss penalty (v4); capture marks (v8) | 61-93-0 | 40% |
| Dec 3-6 | v10-v11 | Stockfish on each board; 7.5 s move cap | 217-308-7 | 41% |
| Dec 4 | v12 | Sharper belief weights; capture-risk penalty | 8-20-0 | 29% |
| Dec 7-8 | v14 | Most likely boards kept at the scoring cap | 70-72-4 | 49% |
| Dec 7-8 | v15, v17 | Belief-ordered tracker cut; king-capture values capped; older belief model shipped by mistake | 14-20-2 | 42% |
| Dec 9-11 | v18-v19 | Correct belief model restored; scoring cap 4,096 | 129-151-4 | 46% |

## 5. Evaluation and Results

We evaluated the bot in three ways: self-play matches between two versions under the course referee (colours swapped every game, 60+1 for screening and 180+2 for confirmation, 12-24 games); replays of logged arena positions, where each planner variant runs with a fixed seed and its move is graded by Stockfish on the true board; and the arena itself. We did not run Obscuro as a baseline.

### 5.1 Competition Performance

Our bot played 1,496 rated arena games and finished 46th of 65 teams (Elo 1577; median 1670). The final version, v19, went 124-148-4: 68-68-2 as white and 56-80-2 as black. Because the field got stronger over time, we also compare each version's score with what our final rating predicts against the same opponents. v19 scored 2.5 games above that prediction (standard error 7.2), and v14 3.0 above (5.0), while v10 and v11 scored 9.4 and 20.7 below (5.5 and 8.3). The versions before belief-guided board selection played below our final level, and the versions after it played at it.

We also compared v14's arena games with other teams', judging every move with Stockfish on the true board. Time was not the problem (one top-10 team used about 0.3 s per move, and tripling our planner's time helped only before move 20), and neither was exposure: our moves left us as open to possible hidden attackers as top teams' moves did. The difference was in the moves chosen. Against opponents rated 1400-1750, v14 made a move that loses at least two pawns, when a safe move existed, 6.0 times per 100 moves; every group of teams we compared, including lower-rated ones, did so 1.8-3.0 times. With a simple model of score against material, those extra losses cost about 0.26 points per game, roughly the gap between our score against these opponents (0.62) and the top teams' (0.89).

### 5.2 Ablations and Component Analysis

Table 3 lists the self-play tests (matches between two versions of our bot) behind the main decisions. These matches were small. A 12-game match has a standard error of about 14 points, so a new version has to win roughly three games in four before the result clearly stands out from chance, while most of our changes were worth far less than that. Only the lopsided results in Table 3 (10-1, 3-13 and 1-11) are clearly beyond chance; the rest are within the noise of their match size. The build behind arena v12 passed its tests and then went 8-20.

**Table 3.** Self-play results for the main decisions (candidate's wins-losses-draws).

| Change | Clock | Result | Decision |
|---|---|---|---|
| Keep the most likely boards at the scoring cap (full v14 vs v8; vs random subset) | 60+1 | 10-1; 7-4 | shipped |
| Scoring cap 1,536 to 4,096 | 180+2 | 16-7-1 | shipped |
| Cap king-capture board values | 60+1, 180+2 | 22-13 | shipped |
| Capture-risk penalty | 60+1 | 7-3-2; 8-4 | shipped |
| Correct belief model vs the older one, same code | 60+1 | 8-4 | shipped |
| Flatter belief weights (temperature 2 or 3) | 60+1 | 4-8; 5-7; 2-7 | rejected |
| Score moves by win probability | 60+1 | 3-13 | rejected |
| Opponent replies from a model of its view (diffusion; Stockfish) | 60+1 | 8-8; 1-11 | rejected |
| More caution when ahead | 60+1 | 12-11-1 | rejected |
| Time-management variants | 180+2 | 14-21-1 | rejected |

To find the source of these moves, and to test whether the planner uses the belief at all, we replayed 1,074 positions from v11's arena games. Each chosen move was graded by Stockfish on the true board, and a move counts as a blunder if it is at least 300 cp (about a minor piece) worse than the best move. Figure 4 shows the results. We wrote down predictions for the plain-Stockfish rows before running them, and three of four held.

![Figure 4](figures/fig_replay.png)
*Figure 4. Blunder rate on 1,074 positions from v11's arena games (right) and each variant's change relative to v11's planner under fog, with paired 95% bootstrap intervals. "Risk hedges switched off" removes the worst-board term, the uniform mixes and the king-loss penalty.*

The v11 planner played well when given only the true board (3.9% blunders against 10.7%). But adding the true board to its sample, or giving it a quarter of the weight, did not help at all. A plain weighted average of Stockfish values over the same boards did respond: the same 25% weight cut its blunders from 8.9% to 4.1%. The final planner also responds, from 9.9% to 5.7% (-4.2 points, 95% CI [-5.6, -2.8]), even though it uses the same constants for the worst-board term, the uniform mixes and the king-loss penalty. Switching those three off changed its rate by less than a point, with every interval spanning zero, so they were not what blocked v11. The likeliest cause is the uncapped value of king-capture boards in v11: one such board among 16 could add about 6,000 cp to a move, more than a 25% weight on the true board could outweigh. We have not isolated this.

Under fog, however, the final planner was barely better than v11 (9.9% against 10.7%), and the reason is the belief. Adding the true board at the weight the belief already gave it changed nothing for either planner (9.9% to 9.6% for the final one), because that weight is usually small: a median of 0.8% across positions, or 1.3% when the true board is among the scored boards. Blunders fall from 13.3% in the quarter of positions where that weight is lowest to 3.6% in the quarter where it is highest. This last comparison is a correlation, since positions where the belief is confident may also be easier ones, but the 25% experiment shows the causal direction: more weight on the true board means fewer blunders. The 2.5% floor for plain Stockfish on the true board comes from positions that were already lost.

### 5.3 Qualitative Analysis and Failure Cases

The king-capture problem shows up clearly in one game. The bot moved a bishop to c5, where a known queen could take it, because on one sampled board, carrying 7% of the weight, the enemy king stood on c5. Capturing it made the move's average +8,367 cp; with king-capture values capped, the same move scored -171. More generally, of the pieces v14 lost to unseen attackers in lost games, 39% went when the true board was missing from the set, 18% when the belief put less than 2% on the attacker, and 18% when the planner saw the risk and accepted it.

## 6. Discussion and Limitations

Keeping the true board in the set was necessary but not sufficient. Belief-ordered cuts gave our clearest arena gains by keeping the true board available, but what then decides the move is how much weight it gets, and our calibrated belief spreads its weight over too many boards. The most direct improvement is a sharper belief: the tracker-input model we trained but never deployed, and scoring whole boards with the diffusion model's later denoising steps instead of treating squares as independent. Our mid-competition planner had a separate problem: it could not use extra weight on the true board at all. We found this late, after adding 50-100 cp penalties against errors of about 800 cp created when values were combined across boards; a direct test like Section 5.2 should have come first.

Several design choices also worked against us. The board weights treated the opponent's unseen move as random, but arena players give a hidden check 16% of the time when one is available, against 5% for random moves, so we underrated dangerous boards by 2-9 times. Wall-clock time limits made results unrepeatable (the same bot on the same positions changed 41% of its moves between runs), where budgets counted in boards or search nodes would not. Keeping the bot running when a component failed also hid two serious bugs.

The evidence has limits: self-play matches were small and cannot test opponent models, the expected-score comparison uses final ratings, the replay omits the repetition rules and its v11 and final rows sample from differently chosen board sets, and we did not run Obscuro as a baseline. Beyond a sharper belief, the next steps are to test the king-capture explanation directly and to weight boards with a model of how real opponents move.

## 7. Conclusion

We built a Fog-of-War chess bot from an exact board tracker, a masked diffusion belief model and a PIMC planner that evaluates sampled boards with Stockfish. Keeping the true board in the candidate set, through belief-ordered cuts, gave our clearest gains in the arena. Replays of 1,074 positions show what limits the bot after that: the planner blunders far less when the true board carries real weight, but the belief, though calibrated, usually gives it under 1%.

## AI Use Statement

**[Check against the ICLR 2027 policy; each member adds the design decisions that were theirs.]**

Most of our code was written with Claude Code, an AI coding assistant, to our specifications. The tasks the policy asks about were divided as follows. No synthetic data was created. The modelling choices, hypotheses, methods and experimental designs were ours, often developed in discussion with the assistant. Implementation, data cleaning and analysis scripts were largely written by the assistant and checked by us. Interpretation of results was ours; some early conclusions reached with the assistant's help were wrong, such as a grading method that favoured our own planner and a reported 70% fix rate that was mostly noise, and this report gives the corrected results. We checked AI-assisted work with differential tests of the C++ tracker and search against the Python versions, parity tests of the exported belief model, replays of arena positions, recomputing reported numbers from logs, and checking every citation against the original paper. This report was drafted with AI help from our notes and results and revised by us.

## Individual Contributions

- **Christine Onianwa:** the board tracker (exact Python version, correctness tests against the referee, C++ rewrite, cap and rejoin experiments), the analysis showing that the true board was lost at the cut rather than never generated, and the path-weighted 300,000-board tracker.
- **Harrison Liang:** the arena replay corpus; the belief model (inputs and capture marks, diffusion training, evaluation, export and quantisation) and the tracker-input version; the belief-ordered tracker cut; the comparisons with other teams; the v11 replay study.
- **David Coll:** the planner and decision layer (search kernel, Stockfish evaluation and fog terms, the decision rule and risk penalties, most-likely board selection, the king-capture cap); the self-play test harness and replay debugger; arena packaging and submissions v2 to v18; the final-planner replay.

## References

1. M. Zinkevich, M. Johanson, M. Bowling, C. Piccione. Regret minimization in games with incomplete information. NeurIPS, 2007.
2. N. Brown, A. Bakhtin, A. Lerer, Q. Gong. Combining deep reinforcement learning and search for imperfect-information games. NeurIPS, 2020.
3. M. Schmid et al. Student of Games: A unified learning algorithm for both perfect and imperfect information games. Science Advances 9(46), 2023.
4. B. H. Zhang, T. Sandholm. General search techniques without common knowledge for imperfect-information games, and application to superhuman Fog of War chess. arXiv:2506.01242, 2025.
5. B. H. Zhang, T. Sandholm. Subgame solving without common knowledge. NeurIPS, 2021.
6. J. R. Long, N. R. Sturtevant, M. Buro, T. Furtak. Understanding the success of perfect information Monte Carlo sampling in game tree search. AAAI, 2010.
7. P. I. Cowling, E. J. Powley, D. Whitehouse. Information set Monte Carlo tree search. IEEE Transactions on Computational Intelligence and AI in Games 4(2), 2012.
8. G. Perrotta et al. The second NeurIPS tournament of Reconnaissance Blind Chess. PMLR 176, 2022.
9. The Stockfish developers. Stockfish 19. https://stockfishchess.org.
10. N. Fiekas. python-chess. https://github.com/niklasf/python-chess.
11. ONNX Runtime developers. ONNX Runtime. https://onnxruntime.ai.
12. S. S. Sahoo et al. Simple and effective masked diffusion language models. NeurIPS, 2024.
