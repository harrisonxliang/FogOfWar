# Oracle decomposition on the final planner (Dec 12, 2026)

Question: when the belief puts real weight on the true board, does the final planner turn that into
better moves, and if not, which part of the aggregation rule blocks it? This is the test Harrison's
v11 diagnosis (origin/fow-value, reports/v11_diag) ran on the v11 planner, repeated on the final
(v18/v19) code with the aggregation terms switched off one at a time.

## Protocol
- Positions: the 1,077 judged v11 arena positions from reports/v11_diag/evalpos_v11_sub.jsonl
  (81 games, plies 16-100); 1,074 judged under every arm. Judge: Stockfish on the true board over
  every legal move (sfjudge_v11.jsonl). Regret = judged loss against the best move, capped at 3,000 cp;
  blunder = regret >= 300.
- Replay: live pipeline (tracker cap 100k with belief prior, capture-mark belief B_capmark_int8,
  score_worlds max 4,096, plausibility + opening priors, capture-risk penalties, plan_move) with the
  wall time the arena bot spent on that move (clipped to 0.5-7.5 s) and a fixed per-position seed, so
  arms are paired. Laptop, 7 workers: 3.61 widening rounds per move on average; Harrison's v11 replay
  on his box completed 3.86 on the same budgets (not in our favour).
- Arms: fog (as shipped); cover (true board appended to the scored set at the median weight when
  missing, 7.4% of positions); oracle25 (true board at >= 25% of the weight); oracle25 with
  lam = 0 (worst-board term off), epsilon = epsilon_veto = 0 (uniform mixes off), risk_penalty = 0
  and risk_cap > 1 (king-loss penalty off), and all three off ("plain": belief-weighted mean of the
  planner's own values).
- v11 rows: Harrison's sweep_v11code.jsonl (x1 = arena budget) and sweep_oracle.jsonl, same
  positions, same belief model, v11 planner (cap 1,536, random selection above the cap).
- Not in the replay: repetition/reversal discouragers (need game history). The v11 and final scored
  sets differ in composition (random vs belief-ranked), so the v11-to-final change bundles selection
  with the aggregation rule.

## Results, all 1,074 positions

| Arm | Blunder | Mean regret (cp) | vs fog (points, paired 95% CI) |
|---|---|---|---|
| v11 planner, fog | 10.7% | 184 | |
| v11 planner, cover | 10.6% | 171 | -0.1 [-1.7, +1.4] |
| v11 planner, oracle25 | 12.0% | 162 | +1.3 [-0.6, +3.3] |
| arena move actually played (v11 live) | 10.1% | 170 | -0.7 [-2.0, +0.8] |
| final planner, fog | 9.9% | 161 | |
| final, cover | 9.6% | 153 | -0.3 [-1.3, +0.8] |
| final, oracle25 | 5.7% | 107 | -4.2 [-5.6, -2.8] |
| final, oracle25, worst-board term off | 5.9% | 110 | -4.0 [-5.5, -2.5] |
| final, oracle25, uniform mixes off | 5.2% | 97 | -4.7 [-6.1, -3.2] |
| final, oracle25, king-loss penalty off | 5.5% | 97 | -4.4 [-5.8, -3.0] |
| final, oracle25, all three off (plain) | 4.9% | 89 | -4.9 [-6.4, -3.5] |

v11 rows are compared against the v11 fog row; final rows against the final fog row.

Knock-outs against oracle25 (paired): worst-board off +0.2 [-0.7, +1.1] points, regret +3 cp
[-8, +15]; mixes off -0.5 [-1.3, +0.4], regret -10 [-23, +4]; king-loss off -0.2 [-1.0, +0.7],
regret -9 [-26, +6]; plain -0.7 [-1.8, +0.3], regret -17 [-35, -2]. Each knock-out changes the chosen
move in 30-41% of positions.

By phase, final planner fog -> oracle25: moves 8-20 (n=469) 6.8% -> 2.8%; moves 20-35 (n=409)
10.0% -> 7.6%; moves 35-50 (n=196) 16.8% -> 8.7%. v11 planner fog -> oracle25: 6.0% -> 8.5%,
13.7% -> 13.2%, 15.8% -> 17.9%.

Where the true board was missing from the final scored set (n=79): fog 20.3%, cover 19.0%
(-1.3 [-7.6, +5.1]), oracle25 10.1% (-10.1 [-17.7, -3.8]). Where it was present (n=995): fog 9.0%,
oracle25 5.3%.

Fog blunder rate by the weight the belief gives the true board (truth present, quartiles):
0-0.1% weight 13.3%; 0.1-1.3% 11.6%; 1.3-17% 7.6%; 17-100% 3.6%. Median weight 0.8%.
The shipped planner already plays the oracle move in 57.8% of positions.

## Reading
1. Presence of the true board at its own weight does nothing (cover = fog, both planners). This
   matches the report's framing: the v14 gain came from ranking the whole scored set by belief,
   not from the single true board being there.
2. The v11 planner could not use a 25% true-board weight (10.7% -> 12.0%). The final planner can
   (9.9% -> 5.7%). Harrison's "the planner throws the belief away" was true of v11 and is not true
   of the shipped bot.
3. The aggregation terms are not the bottleneck. Removing the worst-board term, the uniform mixes
   and the king-loss penalty under the oracle moves the blunder rate by under one point (CI spans
   zero); the plain mean lowers mean regret by about 17 cp under a 25% oracle, a condition in which
   hedging against a wrong belief has little to protect. Under fog the capture-risk hedge was
   A/B-positive (7-3-2, 8-4).
4. What limits the bot is the weight under fog: median 0.8% on the true board; blunders run 13% in
   the lowest weight quartile and 4% in the highest. Sharper belief or more information, not a
   different mean, is the lever.

## Reproduce
From the repo root with .venv python (Stockfish from third_party/stockfish):

    git show origin/fow-value:reports/v11_diag/evalpos_v11_sub.jsonl > report/decomp/data/evalpos_v11_sub.jsonl
    git show origin/fow-value:reports/v11_diag/sfjudge_v11.jsonl     > report/decomp/data/sfjudge_v11.jsonl
    git show origin/fow-value:reports/v11_diag/sweep_v11code.jsonl   > report/decomp/data/sweep_v11code.jsonl
    git show origin/fow-value:reports/v11_diag/sweep_oracle.jsonl    > report/decomp/data/sweep_oracle.jsonl
    .venv/Scripts/python report/decomp/decomp_sweep.py --workers 7 --out report/decomp/rows.jsonl   # ~2 h on a laptop; resumable
    python report/decomp/analyze.py report/decomp/rows.jsonl
    python report/decomp/paired_vs_oracle.py
    python report/decomp/compare_v11_final.py

rows.jsonl here is the completed Dec 12 run (1,077 positions). Replays are read from
local_games/arena/{game}.json (the arena downloads).

## Open question: which v11-to-final change let the oracle weight through (not tested)
The aggregation constants (lam 0.2, epsilon 0.3, epsilon_veto 0.5, risk_penalty 20,000, risk_cap
0.25) are the same in v11 and the final planner, and the knock-outs above show they are not what
blocked v11. The planner changes between the two are: belief-guided selection above the scoring cap
(v14), belief temperature 3 -> 1 (v14), capture-risk penalty (v14), tracker prior from the belief
(v15), parked worlds (v16), king-capture value cap in the mean (win_cap 1500, v16; terminal_value
2500, v17) and the scored-set cap 1,536 -> 4,096 (v18).

Selection cannot be the reason the v11 oracle arm failed to respond: both oracle sweeps place the
true board in the scored set at >= 25% weight regardless of how the rest of the set was chosen
(same injection code). The king-capture cap is the strongest candidate: before v16 a sampled world
in which a move captures the king entered the mean at +100,000 cp, so one such world among the 16
sampled contributed about +6,000 cp to that move, more than four copies of the true board could
say about anything. With terminal worlds mapped to 2,500 cp the same world contributes about
160 cp. Test that would settle it: the final planner with win_cap = 0 and terminal_value = 0,
fog and oracle25, on the same 1,074 positions (two arms, about 45 minutes on a laptop).
