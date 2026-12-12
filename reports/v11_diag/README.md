# v11 diagnosis (2026-12-06)

Data: 1,077 positions (plies 16-100, about every 4th of our moves) from 81 of v11's arena games, and 1,008 positions from recent games of the top 8 teams.

Judge: Stockfish 19 on the true board, 150k nodes, for every legal move. Leaving the king capturable scores as a loss. A "piece blunder" is a move that loses at least 300 cp against the best move.

The earlier judge, the cpp kernel at depth 5, shares the pre-v11 evaluation and is biased toward the old planner. The Stockfish judge reproduces the arena ordering (v11 > older planners), so it is used throughout. Scripts and results are in this folder.

## Findings

| Phase (ply) | v11 arena | top-8 teams |
|---|---|---|
| 16-40 | 5.3% | 7.0% |
| 40-70 | 12.2% | 7.4% |
| 70-100 | 16.8% | 12.4% |
| all | 10.0% [8.3, 11.9] | 8.5% [6.9, 10.2] |

Mean regret: v11 170 cp, top teams 125 cp.

1. The gap is in the middlegame and endgame. Our opening phase is already better than the top teams.
2. 92% of piece blunders (84 of 91) are punished by a piece we could not see when we moved.
3. Beliefs are flat. The true board's weight is a median of 4.9%, 3.9% and 1.7% across the three phases. It is missing from the scored set 23-35% of the time. Blunder rate is 12.0% when it is missing, vs 9.2% when present.
4. Compute helps only before ply 40 (3x time: −2.6 pts [−4.9, −0.2]). At ply 40+ it has no effect (+0.2, +1.0).
5. The decision rule isn't the bottleneck.
   - v11's selection beats the pre-v11 planner (+4.8 pts [+2.7, +6.9] vs v11 at 0.75 s).
   - A simple 48-board mean with a piece-risk penalty doesn't beat v11 (+1.2 [−0.7, +3.2]).
6. All 21 king-hanging moves came in already-lost positions (median alternative −3000 cp). They're a symptom, not a cause.
7. Seed noise: a different seed changes the move 36% of the time, with no change in blunder rate.

## Corrections to earlier (kernel-judged) claims

- "Compute starvation": true only for the pre-v11 code.
- "Belief risk underestimated 3-14x": that was the pre-v11 weighting. v11's temperature fixed most of it.
- "Risk penalty cuts blunders 2.6 pts": an artifact of the kernel judge.
- "Top teams 3.6% vs us 8.3%": with the kernel judge. Stockfish gives 8.5% vs 10.0%.
- Past rejections that relied on the kernel judge may deserve a recheck.

## Methods to test (each: replay v11 code on these positions, score with sfeval-style paired CIs, ply 40+ subset)

1. **Ceiling (oracle):** mix 25% weight onto the true board. This bounds what better inference or scouting can buy at ply 40+.
2. **Inference sharpness by phase:** `belief_temp` in {1.5, 3, 5} for ply >= 40 (calibration, L15).
3. **Coverage at large |S|:** max_scored 1536 → 4096, or danger-first ordering of scored worlds.
4. **Value of information (POMDP):** add a bonus for moves that reveal squares holding belief mass of hidden attackers on our pieces. Gate it on positions where knowing the truth changes the best move (EVPI).

## Test 1 results (ceiling), Stockfish judge, same budget and seed as v11 x1, n=1074

| v11 variant | piece blunders | mean regret |
|---|---|---|
| normal (fog) | 10.7% | 184 |
| real position guaranteed among candidates | 10.6% | 171 |
| real position weight >= 25% | 12.0% | 162 |
| given only the real position (perfect info) | 3.9% (−6.8 [−8.8, −4.8]) | 63 |

- Perfect information removes 83% of v11's fog blunders (moves 20-35: 13.7% → 4.2%; moves 35-50: 15.8% → 6.1%).
- Merely likelier beliefs (more coverage, 25% weight) remove none.
- Conclusion: v11's move evaluation is fine and the fog is the problem, but only near-certainty about the decision-relevant square helps.
- So tests 2-3 (belief temperature, coverage) are deprioritised in favour of value-of-information move selection (test 4).

Scripts: sweep_oracle.py, sweep_truthonly.py, analyze_oracle.py, analyze_truth.py.
