# Strong bots for blind chess variants (RBC, Kriegspiel, Dark/Fog-of-War chess, Obscuro): how they choose moves under uncertainty

Scope note: RBC = Reconnaissance Blind Chess. It has king capture and no check, like the team's arena. Its observation model differs: a private 3x3 sense each turn, plus capture squares. Dark chess / FoW = the chess.com variant: you see the squares your pieces can move to, king capture wins, there is no check, and a player always knows their own legal moves. That is essentially the team's arena variant, so Obscuro and ZS21 are the most directly transferable sources. Source code was read directly for StrangeFish2. All other content comes from papers.

---

## 1. RBC winners and strong entries: board-set handling, move choice across boards, sensing, Stockfish use

### Takeaway
Every top RBC bot except Penumbra/Châteaux tracks the exhaustive set of consistent boards. Each one scores (board, move) pairs with a chess engine plus RBC-specific heuristics, then aggregates per move. The winners (StrangeFish, StrangeFish2) do not use pure expected value. They use a blend: StrangeFish2 uses 70% weighted mean + 30% worst case. That blend, combined with huge penalties for any board where the move leaves the king capturable, works as a soft veto on king-unsafe moves. The 2021 winner (Fianchetto) gained most from a proper Bayesian belief update driven by an opponent policy model.

### Cited Findings

**Competition results and timeline**
- NeurIPS 2019 winner: StrangeFish (G. and R. Perrotta). Runner-up: LaSalle Bot. 2020 online leaderboard winner: penumbra (G. Clark). NeurIPS 2021 winner: Fianchetto (Taufeeque, Tongia, Kalyanakrishnan), runner-up StrangeFish2. NeurIPS 2022 winners: StrangeFish2 and Fianchetto. The official page lists no competitions after 2022. — [RBC past competitions](https://rbc.jhuapl.edu/past_competitions)
- 2022: 18 bots played 9,180 games (60 per pair), with 15 min + 5 s per turn. Bayesian Elo results: StrangeFish2 1762, Fianchetto 1644, Kevin 1623, Châteaux (formerly penumbra) 1621, ROOKie 1551, Oracle 1465, Marmot 1329, JKU-CODA 1283, DynamicEntropy 1194, trout (baseline) 1116, attacker 1099, random 893. StrangeFish2 had a winning record against every bot and 68 more wins than the next bot. — [Gardner et al. 2023, NeurIPS 2022 report](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- 2022 non-transitive cycle among the 2nd–4th bots: Fianchetto beat Kevin, Kevin beat Châteaux, Châteaux beat Fianchetto. The organizers cite this as evidence of exploitability. — [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- 2021 (15 min per game, no increment): Fianchetto 1759 Elo with a 91% overall win rate and at least 66% against every opponent. Next were StrangeFish2 1662, penumbra 1584, Kevin 1544, Oracle 1503, Gnash 1454, Marmot 1315, DynamicEntropy 1299, Frampt 1208, GarrisonNRL 1140, trout 1127. — [Perrotta et al. 2022, NeurIPS 2021 report](https://proceedings.mlr.press/v176/perrotta22a/perrotta22a.pdf)
- Fianchetto's 2021 record was 931–89 against 17 agents, with at least 2:1 against each. — [Fianchetto thesis (Taufeeque, Tongia, Kalyanakrishnan)](https://taufeeque9.github.io/assets/pdf/bachelors_thesis.pdf)
- 2019: StrangeFish won with 20 more wins than second place and a winning record against every bot. The baseline "trout" formed a rough separator: many entries scored below it. trout keeps a single board built from the last observation of each square and plays Stockfish's move on it. — [Gardner et al. 2020, NeurIPS 2019 report](https://proceedings.mlr.press/v123/gardner20a/gardner20a.pdf)

**StrangeFish2 (2021 2nd, 2022 1st). Details from its source code.**
- Board set. It expands every board by every opponent move each turn and filters by sense results, own move results, and the opponent's capture square. Expansion is parallelized and begins during the opponent's turn. — [StrangeFish2 README](https://github.com/ginoperrotta/reconchess-strangefish2)
- Board-set backlog (2022). When the set is huge, it stores old board sets with the observations received since. It re-expands them lazily ("store possible boards for later consideration, permitting fast operation even when the board set size grows large"). — [StrangeFish2 strategy source docstring](https://github.com/ginoperrotta/reconchess-strangefish2/blob/master/strangefish/strangefish_strategy.py)
- Prioritized sub-sampling. Each newly generated board gets a priority based on what the opponent's hypothetical move did. Highest to lowest:
  - 5: the opponent evaded check.
  - 4: we are in check and cannot capture the checker.
  - 3: we are in check and can capture the checker.
  - 2: we could move into check.
  - 1: our queen is attacked.
  - 0: anything else.
  
  When time runs short, boards are scored in descending priority. The most dangerous hypotheses are therefore always evaluated first. — [StrangeFish2 `assign_priority` in utilities/__init__.py](https://github.com/ginoperrotta/reconchess-strangefish2/blob/master/strangefish/utilities/__init__.py)
- The 2022 report credits StrangeFish2's improvement to "board state value heuristics – which continue to augment Stockfish engine analysis – and … prioritized sub-sampling of tracked positions when time limits did not permit evaluation of all hypotheses." — [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- Board weighting (likelihood). Each board's weight is a logistic function of the opponent-perspective engine score of that board: w = 1/(1+exp(-2·ln3/3000 · score)) + 0.02. A +3000 cp score for the opponent maps to weight 0.9, 0 cp maps to 0.5, and the floor is 0.02. In other words, boards where the opponent played well are assumed somewhat more likely. Against random/attacker bots weighting is turned off (uniform). — [StrangeFish2 strategy source](https://github.com/ginoperrotta/reconchess-strangefish2/blob/master/strangefish/strangefish_strategy.py)
- Move aggregation. compound(move) = 0.7·weighted-mean + 0.3·min + 0.0·max over boards. The author's docstring says: "I used 70% average + 30% minimum score to evaluate move options." It then picks uniformly at random among all moves within 10 cp of the best compound score, to reduce deterministic patterns. — [StrangeFish2 strategy source](https://github.com/ginoperrotta/reconchess-strangefish2/blob/master/strangefish/strangefish_strategy.py)
- Move-evaluation sampling (described as "the most impactful strategic change" between 2021 and 2022):
  - Old approach: sample a board, then evaluate every move on it.
  - New approach: pick a move UCT-style (current compound score + exploration bonus, coefficient 1000·sqrt(ln N)·sqrt(1/n)), then evaluate it on an unevaluated board, chosen by priority.
  - It stops early if the same top move repeats 100 consecutive iterations.
  - The author says this "greatly reduced the occurrence of moves selected without being evaluated on the true board."
  
  — [StrangeFish2 strategy source](https://github.com/ginoperrotta/reconchess-strangefish2/blob/master/strangefish/strangefish_strategy.py)
- Per-(board, move) score, from `rbc_move_score.ScoreConfig`:
  - Stockfish search depth 7 per position, with results cached by transposition key.
  - Capturing the king: +9000 + material.
  - Engine mate: 8000·0.95^(moves-to-mate).
  - Moving into check (own king capturable after the move): −7000, plus an extra −2000 if already in check and still in check.
  - Opponent left in check (opponent's turn view): −4000.
  
  Because the min term carries weight 0.3, any single board on which a move leaves the king capturable lowers that move's compound score by about 2100+ cp. This acts as a near-veto. — [rbc_move_score.py](https://github.com/ginoperrotta/reconchess-strangefish2/blob/master/strangefish/utilities/rbc_move_score.py)
- Relative vs absolute score. Final score = score_after_move − 0.15·score_before_move (`use_absolute_score = 0.85`). Scores are therefore partly "change in advantage", which lowers variance between boards with different baseline evaluations. The original StrangeFish chose moves "to maximize the change in position advantage averaged across a random sample of possible board states." — [rbc_move_score.py](https://github.com/ginoperrotta/reconchess-strangefish2/blob/master/strangefish/utilities/rbc_move_score.py); [Gardner et al. 2020](https://proceedings.mlr.press/v123/gardner20a/gardner20a.pdf)
- RBC heuristics added to the Stockfish score (cp units). Each one is evaluated on every hypothesized board:
  - Own hanging material: −0.1 × value of own pieces on squares not defended by own pieces. Opponent hanging material: +0.1 × value.
  - Weak squares: −1 per weak square around own king, meaning empty squares on rays/knight jumps from the king that an opponent piece type could use. +1 per weak square around the opponent's king.
  - Capture penalty: −5 (captures reveal position).
  - Pass reward: +5 (increases opponent uncertainty).
  - Attacking the enemy king: +20, but only if the move is "sneaky" (not a capture, or a discovered attack). −15 if the opponent can answer by capturing.
  - Quiet check threats: +15 each for safe squares from which we could check next move. Each hanging opponent piece we attack also counts, at value/250.
  - Pawn pressure on pieces: +15 if the pawn is supported, +5 if not.
  - Passed pawns: +15 each.
  - Castling rights: +15.
  
  — [rbc_move_score.py](https://github.com/ginoperrotta/reconchess-strangefish2/blob/master/strangefish/utilities/rbc_move_score.py)
- Single-board shortcut. If exactly one board is possible, 90% of the time it plays Stockfish's move (2 s think), or captures the king if possible. — [StrangeFish2 strategy source](https://github.com/ginoperrotta/reconchess-strangefish2/blob/master/strangefish/strangefish_strategy.py)
- Time management. Remaining time is divided over a fixed 16-turn horizon, clamped to 3–40 s per turn, with 70% of the turn going to sensing and 30% to moving. Sense scoring samples up to 250 boards. Below 60 s left it runs a "last-ditch" aggressive mode: mean-only aggregation, 10× attacker reward, 10× king-capture score, and a halved into-check penalty. — [StrangeFish2 strategy source](https://github.com/ginoperrotta/reconchess-strangefish2/blob/master/strangefish/strangefish_strategy.py)
- Opponent-specific configs and opening books keyed by opponent name. Examples:
  - vs random/attacker: Stockfish depth 4, uniform board weights, a huge king-capture reward.
  - vs trout: depth 6, hanging-material penalty doubled to 0.2.
  
  — [StrangeFish2 strategy source](https://github.com/ginoperrotta/reconchess-strangefish2/blob/master/strangefish/strangefish_strategy.py)
- Sensing (the main change from StrangeFish → StrangeFish2). For each candidate sense square:
  1. Partition the board sample by the observation it would produce.
  2. Choose the move that would be played given each observation.
  3. Compute the expected outcome of that move.
  4. Pick the square that maximizes `1.0·E[outcome] + 0.2·worst outcome − 0.3·outcome-std + 0.15·move-score-variance`, plus an expected board-set-reduction term scaled at 50 boards per centipawn.
  
  If the unscored set exceeds about 10,000 boards (or 150 when time is short), it falls back to pure "minimize expected set size" sensing to save compute. — [StrangeFish2 README](https://github.com/ginoperrotta/reconchess-strangefish2) and [strategy source](https://github.com/ginoperrotta/reconchess-strangefish2/blob/master/strangefish/strangefish_strategy.py)
- Original StrangeFish (2019) sensing chose squares "to maximize expected influence on the following move decision", measured by score disparity in move choices across boards. — [Gardner et al. 2020](https://proceedings.mlr.press/v123/gardner20a/gardner20a.pdf)

**Fianchetto (2021 winner, 2022 co-winner). Built on the StrangeFish codebase. Version ablation table from the thesis.**
- Four changes on top of StrangeFish:
  1. Batched Lc0 evaluation instead of Stockfish.
  2. A Bayesian belief update with an Lc0-policy opponent model.
  3. RBC move incentives.
  4. Information-set-size regulation.
  
  — [Fianchetto thesis](https://taufeeque9.github.io/assets/pdf/bachelors_thesis.pdf)
- 60-game matches, overall W-L against {V0, StrangeFish2, Oracle, trout, attacker, random}:
  - V0 (StrangeFish): 258-102
  - V1 (+Lc0 eval): 240-120, slightly worse
  - V2 (+Bayesian belief with Lc0 opponent policy): 297-63
  - V3 (+RBC incentives): 303-57
  - V4 (+infoset regulation): 309-51
  
  Against StrangeFish2 specifically: 16-44 → 13-47 → 35-25 → 32-28 → 35-25. — [Fianchetto thesis, Table 1](https://taufeeque9.github.io/assets/pdf/bachelors_thesis.pdf)
- Throughput. Stockfish takes 0.005 s per call, about 200 boards/s, or 3,200 with 16 threads (one call per board-move pair). Lc0 handles about 95,232 boards/s batched (batch 1024, GTX 980), because one forward pass scores all moves of a board. — [Fianchetto thesis, Table 2](https://taufeeque9.github.io/assets/pdf/bachelors_thesis.pdf)
- Network size. A medium Lc0 net was best for RBC (RBC Elo 1502) compared with small (1248) and large (1350) nets, even though the large net was strongest at chess. The authors attribute this to the large net overfitting to chess. — [Fianchetto thesis, Table 3](https://taufeeque9.github.io/assets/pdf/bachelors_thesis.pdf)
- Belief. b'(s') ∝ Σ_s P(z|s')·P(s'|s,a)·b(s), with P(a|s) taken from Lc0's policy softmax plus move-specific incentive constants. StrangeFish instead assumed P(a|s) ∝ squash(StockfishScore(s')) independent of the prior on s. Fianchetto assigned consistently higher probability to the true board than StrangeFish over the course of games (Fig. 4). — [Fianchetto thesis](https://taufeeque9.github.io/assets/pdf/bachelors_thesis.pdf)
- Move rule: P(a|b) = Σ_s P(a|s)·P(s|b), a belief-weighted mix of per-board chess policies. The authors note this is suboptimal because it assumes perfect information in the future. — [Fianchetto thesis](https://taufeeque9.github.io/assets/pdf/bachelors_thesis.pdf)
- Infoset regulation (V4). The belief is λ·Bayesian + (1−λ)·uniform, with λ = 0.8 if |I| < 5000, 0.5 if 5000–20000, and 0 if > 20000. The rationale: a large set signals that the opponent model is wrong. The sense score is mean sense impact + f(|I|)·expected set reduction, with f rising from 1 at 5k to 50 at 50k+ boards. — [Fianchetto thesis](https://taufeeque9.github.io/assets/pdf/bachelors_thesis.pdf)
- 2022 Fianchetto added more weight to defensive sensing and moves, to detect attacking moves given low probability, with weights tuned per opponent (more defensive vs aggressive bots). It also used an opening book that prefers closed positions, "with the rationale that closed positions tend to have lower uncertainty and smaller information set sizes." — [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)

**Other entries: aggregation styles and placements**
- Oracle (2019 3rd, 2021 5th, 2022 6th). Exhaustive tracking. Senses to detect possible checks, otherwise to minimize the expected number of boards (assuming equal probability). Moves by plurality vote of Stockfish's top move across all boards. It was the strongest bot before the NeurIPS competitions. — [Gardner et al. 2020](https://proceedings.mlr.press/v123/gardner20a/gardner20a.pdf); [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- ROOKie (2022 5th, 1551). Voting. Each tracked board gives equal-weight votes for up to 5 moves and votes against any move that leaves the king in check. It senses to maximize expected vote consensus. Computing top moves is cheaper than full evaluation, so it can cover more boards. — [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- Kevin:
  - 2021 (4th): keeps a distribution over boards computed by depth-limited CFR (unsafe subgame solving over sampled boards, Stockfish at the leaves) to approximate the opponent's equilibrium. Moves maximize expected win probability. Senses to minimize the expected difference in value between its next move and the best move for the true state, i.e. expected regret, a value-of-information criterion.
  - 2022 (3rd): tracks a distribution over game histories, since opponent senses matter. A ResNet+LSTM imitation-learned on StrangeFish2 logs predicts opponent senses and moves. Moves maximize expected Stockfish value over histories.
  
  — [Perrotta et al. 2022](https://proceedings.mlr.press/v176/perrotta22a/perrotta22a.pdf); [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- JKU-CODA (2022 8th). A Siamese-network board likelihood. Evaluates all moves on the most likely boards and picks "the best combination of worst-case and weighted-average evaluation." — [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- wbernar5 (2019 5th). Tracks up to 500 states and plays the move with the best worst-case Stockfish score across them. URChIn (2021, 15th): worst case over the 20 most likely states. Its result was confounded by bugs. — [Gardner et al. 2020](https://proceedings.mlr.press/v123/gardner20a/gardner20a.pdf); [Perrotta et al. 2022](https://proceedings.mlr.press/v176/perrotta22a/perrotta22a.pdf)
- LaSalle Bot (2019 2nd). 32 per-piece location distributions. Senses the square whose occupancy probability is closest to 50%, with heuristics: potential checks first, ignore pieces that cannot attack, queen more important than pawns. Averages Stockfish evaluations over generated boards. — [Gardner et al. 2020](https://proceedings.mlr.press/v123/gardner20a/gardner20a.pdf)
- Gnash (2021 6th). Moves to maximize the Stockfish score after a short playout, using "time-limited prioritized search, scoring likely-good moves on likely-true boards first." — [Perrotta et al. 2022](https://proceedings.mlr.press/v176/perrotta22a/perrotta22a.pdf)
- Game-theoretic approaches placed mid-table. Examples: Marmot (MC-CFR with assumptions about the past, 6th/7th/7th), genetic (2019 4th: depth-3–4 CFR with uncertainty terms, check moves artificially encouraged), DynamicEntropy/Frampt (pessimistic single-observer ISMCTS, 8th–10th), GarrisonNRL (plurality of Maia-1700 best moves over ≤200 boards, 11th–13th). — [Perrotta et al. 2022](https://proceedings.mlr.press/v176/perrotta22a/perrotta22a.pdf); [Gardner et al. 2020](https://proceedings.mlr.press/v123/gardner20a/gardner20a.pdf); [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)

**Penumbra / Châteaux (2020 winner; 2021 3rd; 2022 4th as Châteaux)**
- Belief: an unweighted particle filter with 4,096 particles. Each particle is a set of up to 128 states from the opponent's perspective, found by rejection sampling with persistence 512. States are encoded as "synopses" of 104 binary 8×8 bitboards. It plays randomly if possible states exceed 9 million. — [Clark 2021, DSMCP (arXiv 2110.01810)](https://arxiv.org/abs/2110.01810)
- Planning: UCT-style bandit with network policy priors (c = 2), playouts of 6 plies for senses and 12 plies for moves, about 4,000 nodes/s. The 10-block, 128-wide ResNet has 14 "headsets", including 11 opponent-specific ones, trained on about 85.6k games / 16.8M actions. — [Clark 2021](https://arxiv.org/abs/2110.01810)
- Ablations (Elo, 1,000 games per baseline):
  - PenumbraMixture: 1747 ± 11
  - Without static forced-win analysis: 1739
  - Policy only in playouts: 1727
  - Pure UCT tree: 1641
  - Network only, no search: 1376, about −370 Elo
  - trout: 997
  
  — [Clark 2021](https://arxiv.org/abs/2110.01810)

### Inferences
- Applied to the team's bot: StrangeFish2's recipe of priority sampling plus a mean/min blend plus a king-capture veto maps well onto their PIMC. It corresponds to (a) choosing which 8–32 boards to evaluate by danger (check or capture threats to them) rather than by likelihood alone, and (b) adding a min/CVaR term. Note that StrangeFish2 evaluates on far more boards than 8–32. Its UCT-style move/board sampling exists precisely so that the true board is not missed for a chosen move.
- StrangeFish2's per-board static heuristics ("own pieces not defended by own pieces", weak king-ray squares) are cheap, and they are counted on every hypothesized board. That makes them a direct proxy for "material bleed to hidden attackers".

### Gaps
- No ablation was found isolating StrangeFish2's 70/30 mean/min choice against pure mean. The README says only that the weights are tunable.
- The exact Kevin/Châteaux 2022 parameters are not published beyond the report tables.
- No RBC competition after 2022 is documented on the official site. Bertram et al. report ranking 5th on the public leaderboard around 2024, but gave no Elo ([arXiv 2407.05864](https://arxiv.org/abs/2407.05864)).

---

## 2. Published analyses: which components mattered most (competition reports, ablations)

### Takeaway
The organizers' cross-bot analyses found three things. Keeping uncertainty low is necessary: top bots' median board count stayed at 35 or below in 2022 and mostly 20 or below in 2021. But minimizing it is not sufficient: the winners ranked mid-pack on that metric and won by sensing and moving for decision value. Agreement with Stockfish on the true board is necessary (about 50% or more) but not decisive. Within-bot ablations point to belief/opponent modeling (Fianchetto), search on top of a learned policy (Penumbra), and sampling/priority/heuristics (StrangeFish2) as the big wins. Caution/paranoia knobs gave no significant gain.

### Cited Findings
- 2022 median possible boards after sensing (and Stockfish top-3 move agreement on the true board): StrangeFish2 32 (62%), Fianchetto 20 (69%), Kevin 16 (74%), Châteaux 21 (53%), ROOKie 29 (72%), Oracle 16 (67%), trout 214 (44%), random 2278. StrangeFish2 ranked only 10th in board-count and 6th in engine agreement but was 1st overall. The report concludes: "simply minimizing uncertainty is insufficient. Accounting for the impact of exactly what one will do with an observation appears to be critical." — [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- The 2022 report gives two hypotheses for weak engine-agreement correlation. (1) Bots may benefit from being "more aggressive and risk-taking than in standard chess (e.g., placing pieces where they would be less strategically located if seen but enable attacks if temporarily unseen)". (2) Optimal play may be "to frequently protect against attacks that are not actually possible given the true board state." Both are labeled hypotheses, not tested. — [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- 2021: "minimizing the number of possible board states was critical to overall performance". The top 11 kept the median below 100, typically 20 or below, while lower bots were orders of magnitude larger. Penumbra and StrangeFish2 sensed with objectives other than set minimization and outperformed their board-count rank. In 2021, engine agreement correlated well with rank (Oracle 73%, Fianchetto 72%). — [Perrotta et al. 2022](https://proceedings.mlr.press/v176/perrotta22a/perrotta22a.pdf)
- 2021 opening statistics:
  - 1.e4: 37% of games, White won 71%.
  - 1.d4: 17%, White lost 66%.
  - 1.c4: 5%, White won 83%.
  
  The organizers read this as chess-engine bias against RBC-specific move strength. — [Perrotta et al. 2022](https://proceedings.mlr.press/v176/perrotta22a/perrotta22a.pdf)
- 2019: rank improved with ability to reduce possible states, "at the same time … sensing strategy must go beyond minimizing." StrangeFish had a 58% higher median state count than "A Bot" and 46% higher than Oracle, yet beat both. — [Gardner et al. 2020](https://proceedings.mlr.press/v123/gardner20a/gardner20a.pdf)
- Penumbra's historical-game analysis (98k games): win percentage tends to decrease as the number of possible states increases. — [Clark 2021](https://arxiv.org/abs/2110.01810)
- Penumbra caution/paranoia grid. Caution = fraction of playouts where the opponent gets better information. Paranoia = blending the minimum observed value into action selection. Across 0–30% each, Elo ranged 1666–1726 (±18–19). The best cell (10%/10%) scored 1726 vs 1711 with neither, which is within error. Bandit choice (UCB1 vs a PUCT variant, c = 1/2/4) also made no significant difference. — [Clark 2021](https://arxiv.org/abs/2110.01810)
- Fianchetto version ablation. The Bayesian belief with an Lc0 opponent model (V1→V2) was the largest jump: overall 240-120 → 297-63, and vs StrangeFish2 13-47 → 35-25. RBC incentives helped mainly vs StrangeFish. Infoset regulation gave "modest" gains, and the average infoset size dropped against every opponent. — [Fianchetto thesis](https://taufeeque9.github.io/assets/pdf/bachelors_thesis.pdf)
- Learned board weighting. A Siamese net trained on 582k games picks the true board top-1 52.9% of the time, against an average infoset of about 1,100 capped at 5k. The true board is in the top half 98% of the time. Softmin temperature t = 10 played best. Near-argmax weighting (t = 1) "performed significantly worse than the baselines", and very flat weighting (t = 50) also hurt. — [Bertram, Fürnkranz, Müller 2024 (arXiv 2407.05864)](https://arxiv.org/abs/2407.05864)
- A search-free policy network (supervised + PPO self-play) reached only 1330 Elo, 27th on the leaderboard. — [Bertram et al. 2022 (arXiv 2208.02029)](https://arxiv.org/abs/2208.02029)

### Inferences
- The Bertram temperature result is directly relevant to a team that already has calibrated weights. Over-trusting the most likely boards (near-argmax) hurt, and so did fully uniform weighting. Moderate sharpening was best. If the team's PIMC samples only 8–32 boards by likelihood, it is effectively doing low-temperature selection and may under-cover dangerous low-probability boards.
- In RBC, the "minimize uncertainty vs. decision value" lesson for sensing corresponds, in FoW, to choosing moves that also reveal squares around one's own king or pieces, i.e. information-gathering moves. ZS21 and Obscuro do this implicitly through search (see section 3).

### Gaps
- No published, controlled ablation of StrangeFish2's individual heuristics (hanging-material penalty, sneak bonus, priority sampling) was found. Evidence is the author's docstring and the report's attribution.
- No RBC study was found measuring "blunders under uncertainty" in the team's sense (eval loss versus the true-board best move).

---

## 3. Obscuro (Zhang & Sandholm 2025, ICLR 2026) and its predecessor ZS21: dark/FoW chess

### Takeaway
Obscuro is superhuman at FoW chess: 80% vs the #1-rated human over 20 games, 97% vs 1450–2006-rated humans. It is search-based: an exact possible-state set, a sampled subgame of a few hundred states, knowledge-limited unfrozen subgame solving (KLUSS), one-sided GT-CFR expansion, and Stockfish *depth-1* leaf evaluations clamped to [-1,1]. The final mixed strategy is partially purified. In ablations, purification (70.2% for full Obscuro vs no-purification) and KLUSS (58.0%) were the largest search-side gains. Replacing Stockfish's eval with material + visibility count lost 81.9–18.1. The authors stress that both search and evaluation matter.

### Cited Findings

**Obscuro architecture**
- Maintains the entire set P of positions consistent with observations (usually |P| ≤ 10^6). Each turn it samples a random subset of "no more than a few hundred positions" and loops: build the subgame (reusing the saved tree from last move), solve with PCFR+, expand with one-sided GT-CFR. At the end it purifies and samples a move. The pseudocode uses MinInfosetSize = 256 and MaxSupport = 3. — [Zhang & Sandholm, arXiv 2506.01242](https://arxiv.org/abs/2506.01242)
- Sampling is uniform at random from P. The authors list sampling from an opponent model instead as a possible future improvement. — [arXiv 2506.01242](https://arxiv.org/html/2506.01242)
- Average search statistics:
  - Depth 10.7 plies.
  - About 1.07M nodes and 14,404 infosets per search, of which about 181K nodes and 3,162 infosets are carried over from the previous search.
  - 17,264 possible positions on average.
  
  — [arXiv 2506.01242, Appendix](https://arxiv.org/html/2506.01242)
- KLUSS (2-KLUSS). Prunes positions that are common-knowledge-at-order-k impossible. Unlike KLSS, it does not freeze our own strategy at nodes outside our order-1 set: it re-optimizes them. It is "not always game-theoretically sound but is often sound in practice". It enables longer-horizon bluffs. — [arXiv 2506.01242](https://arxiv.org/html/2506.01242)
- One-sided GT-CFR. Only the expanding player follows a perturbed strategy: 50/50 uniform-over-support vs PUCT. The other player plays its equilibrium strategy, and the expanding player alternates each iteration. The authors prove the average strategy still converges to ε-Nash. — [arXiv 2506.01242](https://arxiv.org/html/2506.01242)
- Leaf evaluation. When a leaf is expanded, Stockfish 14 runs in MultiPV mode at depth 1 on the parent, scoring all children in one call. Results are clamped to [-1, +1] "in the same manner as done by ZS21", i.e. tanh(x/τ) with τ = 6 pawns per ZS21. A new infoset's regret minimizer is initialized with all weight on Stockfish's best child. (Note: an automated summary initially misread this as "depth 11". The source text says depth 1 followed by footnote 17.) — [arXiv 2506.01242, App. C.5](https://arxiv.org/html/2506.01242); [ZS21 App. D.1](https://arxiv.org/abs/2106.06068)
- "Opponent may know more." Newly sampled root nodes assume the opponent has perfect information, with alternate value min{Stockfish eval ṽ(h), v*}, where v* is Obscuro's expected value from the previous search. This keeps the agent from over-valuing states it cannot exploit. The authors call perfect-information assumptions pessimistic. KLUSS reduces that pessimism by keeping nodes the opponent might believe possible. — [arXiv 2506.01242, App. C.1](https://arxiv.org/html/2506.01242)
- Gadget. It uses Resolve or Maxmargin, switching to Resolve when the opponent would not always exit. Resolve's root distribution is an even mix of the opponent's blueprint distribution and uniform. Alternate values use the counterfactual value u(x,y|J), and reach "gift" values are included. — [arXiv 2506.01242, App. C.2–C.3](https://arxiv.org/html/2506.01242)
- Solver. PCFR+ plays the last iterate, not the average. The typical measured Nash gap was about half a pawn. — [arXiv 2506.01242, App. C.7](https://arxiv.org/html/2506.01242)
- Purification:
  - Sample only from the top m ≤ 3 actions.
  - Mixing is allowed only under Maxmargin (all margins nonnegative). Under Resolve it plays the top action deterministically.
  - Non-top actions qualify only if "stable", meaning continuously in the support for every iteration after half the time budget.
  - Excluded probability mass shifts to the top action.
  
  Purpose: "reduce the chance that transient fluctuations in the strategy … would affect the final action." — [arXiv 2506.01242, App. C.8](https://arxiv.org/html/2506.01242)
- Mixing is still necessary. Deterministic play is easy to predict in FoW, e.g. a mixed 2.Qa4/2.Nc3 opening trap. — [arXiv 2506.01242, App. E.2](https://arxiv.org/html/2506.01242)
- Time and hardware. Human matches were 3 min + 2 s per move on a 6-core consumer i5 desktop. Ablations used 5 s/move. — [arXiv 2506.01242](https://arxiv.org/html/2506.01242)

**Obscuro results**
- vs the top human (2318, #1 FoW blitz): 80% over 20 games (+16 =0 −4), about +241 Elo, p = 0.0118. vs humans rated 1450–2006: 97% over 100 completed games (+97 −3), with 17 of 117 games excluded. vs ZS21: 85.1% over 1,000 games (+834 =33 −133). vs random: 1,000 straight wins. — [arXiv 2506.01242](https://arxiv.org/html/2506.01242)
- Ablations at 5 s/move (each row is full Obscuro's score against the variant):
  - Purification off: 70.2% (1,000 games).
  - KLUSS off (KLSS-style freezing): 58.0% (1,000).
  - One-sided GT-CFR off (two-sided): 53.3% (10,000).
  - Uniform Resolve root distribution: 53.3% (10,000).
  - Simple-eval Obscuro (material + number of visible squares, replacing Stockfish's NNUE eval): full Obscuro scored 81.9%.
  - Simple-eval Obscuro still beat ZS21: 55.0% over 10,000 games.
  - Two-sided-GT-CFR-only Obscuro scored 72.6% vs ZS21.
  
  Authors: "the evaluation function has a significant impact … Yet, the search algorithm is also vital." They do not explicitly rank components. — [arXiv 2506.01242](https://arxiv.org/html/2506.01242)
- Time scaling: each doubling of time per move gave about 52–57% head-to-head, with diminishing returns (1/8 s vs 1/16 s: 56.4%; 16 s vs 8 s: 52.3%). — [arXiv 2506.01242](https://arxiv.org/html/2506.01242)
- FoW observations:
  - Self-play gave White 57.5% (10,000 games), attributed to the weak a4–e8 diagonal. Very short games almost always ended with a missed check threat on that diagonal. Self-play openings: 1.d4 66.4%, 1.c4 29.6%, 1.e4 1.9%. Against random, the only realistic loss risk was failing to defend Qa4+/Qa5+ in the opening.
  - Volatility: "Most games, including a majority of our 20 games against the world #1 player, are ultimately decided by one side outright 'blundering material' because of lack of knowledge." The authors frame strong play as "calculated risk-taking … More skilled players are better at taking calculated risks while restricting the probability of losing material, and at forcing their opponents into more risky situations."
  - Obscuro bluffs (e.g. capturing on a defended square when the opponent cannot know where the queen is) and takes calculated risks. One example: a risky queen hunt from a losing position that won against the #1 human.
  - It can lose in two moves with small probability.
  
  — [arXiv 2506.01242, App. E](https://arxiv.org/html/2506.01242)

**ZS21: prior state of the art, "Subgame solving without common knowledge" (NeurIPS 2021)**
- Depth-limited 1-KLSS with nested re-solving each turn. It maintains the exact infoset I, which "rarely exceeds size 10^7".
- Particles: at least L = 200 subgame root states, topped up by uniform sampling from I. New roots assume the opponent knows the exact node, with alternate payoff min(ũ(h), û).
- Value function: Stockfish 13 at depth 1, mapped with tanh(x/τ), τ = 6 pawns, "so that … after a certain point, a higher evaluation does not indicate a substantially higher probability of victory."
- Tree expansion: iterative deepening that prefers nodes in both players' supports. Otherwise it expands the "most interesting" child: the highest value, but checks, captures, and promotions always rank first.
- Information seeking: an explicit penalty 2^−H(a)·|I|/M (M = 10^7) on actions with low observation entropy, which only matters when I is huge.
- Draw handling: if a node could be drawn, its value is capped at 0, so the agent avoids draws only when winning.

— [Zhang & Sandholm 2021, arXiv 2106.06068, App. B.1, D](https://arxiv.org/abs/2106.06068)
- ZS21 results:
  - Beat a baseline 59.5–40.5 over 100 games. The baseline did imperfect-information search to depth 1, then perfect-information Stockfish.
  - A roughly 1700-rated author won 2 of 20+ games.
  - Lost 9–1 to FM Luis Chan (2416, #1 FoW blitz). It "demonstrated strong play in the opening and midgame … often gaining a large advantage before throwing it away in the endgame by playing too pessimistically."
  - Estimated rating about 2000.
  - Showed bluffing by attacking with unprotected pieces.
  
  — [arXiv 2106.06068](https://arxiv.org/abs/2106.06068)

### Inferences
- ZS21's documented failure mode closely matches the team's "we convert material leads worse than top bots" problem. ZS21 gained large advantages and then lost endgames by "playing too pessimistically". Its pessimism came from perfect-information-opponent assumptions at newly sampled roots, plus depth-limited solving that "equates to always assuming that the opponent knew the exact state of the game d timesteps ago". Obscuro fixed much of this with KLUSS: its largest ablation gap after purification, and 85% vs ZS21. A PIMC bot with a king-capture-risk penalty that treats the opponent as fully informed on every sampled board has a similar pessimistic bias.
- Purification is the cheapest Obscuro idea to borrow. Its rationale (don't let late, unstable strategy fluctuations pick the move) maps onto PIMC as: only play a move that is consistently top across sampled boards and iterations, and shift mass from unstable alternatives to the top move.
- The tanh(cp/600) clamp is relevant to aggregation. Averaging raw centipawns lets one board with a +2000 cp mirage dominate. Clamping makes per-board values behave like win-probability proxies. The team's recent `winprob_scale` work is consistent with this.
- Obscuro uses only depth-1 Stockfish at leaves but searches about 10.7 plies inside the imperfect-information tree. Its tactical safety comes from the imperfect-information search, not deep perfect-information engine calls on each sampled board. Deep per-board alpha-beta is what PIMC does, and it is known to over-assume information.

### Gaps
- The appendix pages state no explicit king-safety term. King safety appears to emerge from search: depth-10.7 trees, and terminal king-capture values from the clamped eval.
- The exact sampled-subset size per turn is given only as "no more than a few hundred" (MinInfosetSize 256).
- No public code was found for Obscuro or ZS21.

---

## 4. Kriegspiel bots: move selection and opponent treatment

### Takeaway
In Kriegspiel, sampling consistent boards and searching them works. Gradually admitting "last-observation-consistent" boards beat strict consistency head-to-head. An overconfident opponent model (opponent moves randomly / is uninformed) consistently beat a paranoid one (opponent picks the worst case for us), though their evaluation function was deliberately conservative. MCTS that abstracts away concrete boards and evaluates only one ply deep beat a tuned minimax player by over 100 Elo. Per the authors, the main driver was fewer tactical blunders from stable first-move evaluation.

### Cited Findings
- Parker, Nau, Subrahmanian (IJCAI 2005), sampling-based Kriegspiel. Approaches: strictly consistent boards (AOSP), last-observation-consistent boards (LOS), and a hybrid (HS) that starts fully consistent and fills with last-observation-consistent boards as the game progresses. HS won "24% more often". Results vs random:
  - LOS: 39% wins, 61% draws.
  - AOSP: 63% wins, 0% losses.
  - HS: 65% wins, 0.5% losses.
  
  About 560 games each. HS beat AOSP significantly head-to-head. — [Parker et al. 2005](https://www.cs.umd.edu/~nau/papers/parker2005game-tree.pdf)
- Parker, Nau, Subrahmanian (AAAI 2006; extended version). Information-set search with two opponent models: "paranoid" (an information-set analog of minimax) and "overconfident" (the opponent moves randomly / ignores information). Kriegspiel setup: 30 s/move, depth ≤ 3 ply, iterative statistical sampling. Average sample sizes were 1683 histories at depth 1, 321 at depth 2, and 67 at depth 3. The evaluation function "was developed to reward conservative kriegspiel play, as our experience suggests such play is generally better" (position, material, protection, threats). — [Parker, Nau, Subrahmanian, "Paranoia versus Overconfidence"](https://www.cs.umd.edu/~nau/papers/parker2010paranoia.pdf); [AAAI 2006](https://cdn.aaai.org/AAAI/2006/AAAI06-164.pdf)
- Results:
  - Overconfident vs paranoid head-to-head (500 games per cell): overconfident always scored positive, from +0.084 to +0.278 average score across depth pairings.
  - Against the 2005 HS bot: overconfident scored +0.194 / +0.122 / +0.012 at depths 1/2/3, paranoid −0.066 / +0.032 / +0.024.
  - The depth-3 results were inconclusive, attributed to small samples.
  
  Conclusion: the perfect-information assumption that the opponent plays the best move "isn't as useful in imperfect-information games." — [Parker et al. paranoia paper](https://www.cs.umd.edu/~nau/papers/parker2010paranoia.pdf)
- Ciancarini & Favini (IJCAI 2009; AIJ 2010 journal version), MCTS in Kriegspiel:
  - Approach A, standard MCTS on sampled concrete boards with random playouts, failed: <2% wins. Generated boards ignored piece correlations and so were unrealistic.
  - Approach B simulates only umpire messages, using per-square probability models: e.g. 99% chance a capturing piece is recaptured, 30% chance of losing a piece when check is announced. Playouts are k moves long with quiescence and are scored only by material difference.
  - Approach C is B with k = 1, computed analytically: each node is evaluated once, backup is max, and it is 10–20× faster.
  
  — [Ciancarini & Favini, IJCAI 2009](https://www.ijcai.org/Proceedings/09/Papers/086.pdf)
- Comparisons against a metaposition-based minimax player (about 1700 Elo on ICC, "good defense but … unable to find a good attack strategy", with hard-coded anti-blunder checks):
  - C-type programs ranked over 100 Elo above it and won "about three times more games than they lose".
  - At 1 s/move, k = 1 had a large advantage. At 4 s/move, longer simulations (k = 10) had a small edge.
  - "stable evaluation of the first move is the largest factor towards improving performance and avoiding tactical blunders when time is short."
  - The authors attribute C's success to UCT selection "favoring the paths of least danger and highest reward". They also note that hard pruning in minimax "can often remove an interesting, underestimated line of play".
  - They observe that "Kriegspiel favors a wise attacker."
  
  — [Ciancarini & Favini, IJCAI 2009](https://www.ijcai.org/Proceedings/09/Papers/086.pdf)

### Inferences
- The paranoid-vs-overconfident result is a caution against making the team's king-capture-risk penalty fully worst-case. It should be read alongside the fact that the winning Kriegspiel evaluation itself rewarded protection and conservative play. The best mix looks like "assume an imperfectly informed opponent in search, but statically penalize unprotected material and exposed king." That is essentially what StrangeFish2 does (mean + 0.3·min, plus hanging/weak-square penalties).
- Ciancarini & Favini's finding mirrors the team's blunder problem. When time is short, a cheap, stable one-ply danger evaluation over the belief beat deep but noisy lookahead.

### Gaps
- The AIJ 2010 journal version was not read (no PDF obtained). Its extra experiments, e.g. opponent-modeling variants and Darkboard 2.0 vs 1.0 numbers, are not captured here.
- Russell & Wolfe (IJCAI 2005) belief-state AND-OR search for Kriegspiel checkmates is cited by the RBC reports but was not read.

---

## 5. Explicit techniques for hidden-piece safety, king safety, "not hanging pieces"; aggressive vs defensive styles

### Takeaway
The strongest RBC bots encode fog-safety explicitly as per-board heuristics and king-capture vetoes. They prioritize dangerous hypotheses when sampling and sense near possible checks. Several also deliberately exploit the opponent's fog: sneaky non-capturing checks, passing, avoiding revealing captures. The evidence on style is mixed. Kriegspiel results favored an overconfident (less paranoid) model with a conservative evaluation. Fianchetto benefited from extra defensive weight against aggressive opponents. Obscuro's authors describe winning FoW play as calculated risk-taking while limiting material-loss probability.

### Cited Findings
- **King-capture veto**:
  - StrangeFish2: −7000 for moving into check, −2000 more for remaining in check, combined with a 30% worst-case weight. See section 1.
  - ROOKie: every board votes against moves that leave the king in check.
  - Oracle: chooses a check-detecting sense when it may be in check.
  
  — [rbc_move_score.py](https://github.com/ginoperrotta/reconchess-strangefish2/blob/master/strangefish/utilities/rbc_move_score.py); [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf); [Gardner et al. 2020](https://proceedings.mlr.press/v123/gardner20a/gardner20a.pdf)
- **Danger-first board sampling.** StrangeFish2 always scores boards first where the opponent's last move gives check, where we could move into check, or where our queen is attacked. — [StrangeFish2 utilities](https://github.com/ginoperrotta/reconchess-strangefish2/blob/master/strangefish/utilities/__init__.py)
- **Hanging-piece penalty under fog.** StrangeFish2 subtracts 0.1 × value of own pieces not defended by any own piece, and adds the same for the opponent, on every hypothesized board. Its "count_weak_squares" counts open ray/knight squares adjacent to the king that the opponent's remaining piece types could exploit. — [rbc_move_score.py](https://github.com/ginoperrotta/reconchess-strangefish2/blob/master/strangefish/utilities/rbc_move_score.py)
- **Sneak attacks and concealment** (aggressive use of fog):
  - StrangeFish2 rewards non-capturing ("sneaky") attacks on the enemy king (+20), penalizes them (−15) if the opponent can evade by capturing, rewards quiet check threats (+15 each), penalizes captures (−5, because they reveal position), and rewards passing (+5, to raise opponent uncertainty).
  - Fianchetto makes the sneak reward piece-wise dynamic, scaled to the risk to the moving piece, and similarly rewards risk-scaled pawn attacks on pieces.
  
  — [rbc_move_score.py](https://github.com/ginoperrotta/reconchess-strangefish2/blob/master/strangefish/utilities/rbc_move_score.py); [Fianchetto thesis](https://taufeeque9.github.io/assets/pdf/bachelors_thesis.pdf)
- **"Faraway defense" (Fianchetto).** When the king is likely in check, it blocks with a supported piece instead of moving the king. The opponent will likely sense the king, find it still on the line, and try to capture through, losing the attacker. — [Fianchetto thesis](https://taufeeque9.github.io/assets/pdf/bachelors_thesis.pdf)
- **Low-uncertainty openings.** Fianchetto (2022) used an opening book preferring closed positions because they "tend to have lower uncertainty and smaller information set sizes". It was also made more defensive against aggressive opponents. — [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf)
- **Information-gathering incentives in moves:**
  - StrangeFish2 has an optional bonus for moves expected to eliminate hypotheses, e.g. sliding moves through possibly occupied squares.
  - ZS21 penalizes low-entropy actions when the infoset is huge.
  - Obscuro's simple evaluation uses the number of visible squares per player as one of only two features. That eval beat ZS21 55.0% when paired with Obscuro's search.
  
  — [StrangeFish2 README](https://github.com/ginoperrotta/reconchess-strangefish2); [ZS21](https://arxiv.org/abs/2106.06068); [Obscuro](https://arxiv.org/html/2506.01242)
- **Endgame/conversion.**
  - ZS21 lost endgames from winning positions by being too pessimistic.
  - ZS21 caps values of potentially drawn nodes at 0, so it avoids draws only when ahead.
  - In FoW, K+Q vs K is a guaranteed win, but K+R vs K is *not* (two rooks restore the win). This was shown in a 2026 theory paper.
  - Obscuro notes K vs K is not automatically drawn in FoW.
  
  — [ZS21](https://arxiv.org/abs/2106.06068); [Gehnen & Stannat 2026 (arXiv 2601.18813)](https://arxiv.org/abs/2601.18813); [Obscuro App. E.8](https://arxiv.org/html/2506.01242)
- **Style evidence:**
  - Kriegspiel: overconfident beat paranoid in every pairing, but with a conservative evaluation. Ciancarini & Favini note "Kriegspiel favors a wise attacker", and their 1700-Elo minimax baseline was strong defensively but weak at attacking.
  - RBC 2022: the organizers hypothesize that both more aggressive and more over-defensive play could explain low engine agreement among strong bots. This is untested.
  - Obscuro: decisive games mostly come from material blunders caused by missing information. Strong play means taking calculated risks while limiting the chance of losing material, and pushing opponents into risky positions.
  
  — [Parker et al.](https://www.cs.umd.edu/~nau/papers/parker2010paranoia.pdf); [Ciancarini & Favini 2009](https://www.ijcai.org/Proceedings/09/Papers/086.pdf); [Gardner et al. 2023](https://proceedings.mlr.press/v220/gardner23a/gardner23a.pdf); [Obscuro](https://arxiv.org/html/2506.01242)
- **Penumbra's explicit caution/paranoia** produced no statistically significant gain: best +15 Elo within ±18 CI. — [Clark 2021](https://arxiv.org/abs/2110.01810)

### Inferences
- For the team's "material bleed to hidden attackers from move ~15", the most-evidenced cheap fixes are:
  1. A per-board static penalty for own pieces that are undefended by own pieces, plus king-ray weakness, averaged over the belief (StrangeFish2).
  2. Always include the most dangerous hypotheses in the evaluated sample, not just likely ones (StrangeFish2 priority, and Bertram's finding that argmax weighting hurts).
  3. Blend mean with min/CVaR rather than pure mean or pure worst case (StrangeFish2 70/30, JKU-CODA). The Kriegspiel and Penumbra evidence warns against fully paranoid search.
- For conversion of material leads: clamp evaluations (tanh(cp/600)) so extra material beyond a point is not worth risk. Prefer simplification and closed or low-uncertainty structures, which Fianchetto chose deliberately. Beware structural pessimism: ZS21 threw away won endgames, and K+R vs K is not a forced win in FoW, so keep heavier pieces or two rooks when converting.

### Gaps
- No controlled study was found that directly measures the effect of a "hanging pieces in fog" penalty on win rate in any of these variants.
- No public source describes chess.com-style FoW engines other than ZS21 and Obscuro.
- Human expert FoW strategy literature (e.g., on how top players convert) was not surveyed.
