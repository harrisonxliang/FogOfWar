# Experiment plan for the final report (draft for review)

Goal: present every experiment, old and new, as an answer to one of six research questions.
Each question gets a fixed protocol, a primary metric, a pre-stated prediction and a proper statistical test.
Older results that were not measured this way are either re-run under the protocol or reported as exploratory, labelled as such.

---

## 1. Evaluation protocols (fixed before any run)

### P-MODEL: offline model and tracker evaluation
- Belief model: 5 teams never seen in training (4,938 games, 814k positions). Bits per hidden square, accuracy, ECE, with bootstrap CIs over games. **Already meets the bar; reported as is.**
- Tracker: soundness (true board inside the set) and truth retention under the cap, measured on one fixed set of arena games for every cap policy.

### P-ARENA: arena record per version (the only real-opponent evidence)
- 19 arena versions, 1,496 games (`reports/arena/our_games_2026-12-12.json`).
- Per version: W-D-L, Wilson 95% CI, white/black split, opponent-adjusted performance.
- Opponent-adjusted logistic model: result ~ version + (our rating - opponent rating) + colour, with ratings reconstructed at game time.
  Current ratings are only a proxy, and the field drifts upward over time.
- Versions with < 30 games are reported as inconclusive. Each version is mapped to its change set and author.

### P-POS: fixed-position decision benchmark (the main tool for comparing bot variants)
- **Positions:** v14's 667 real arena positions (`reports/v14_security`), plus 1,008 top-team positions (`reports/v11_diag`) as a reference.
- **Judge:** Stockfish 19 on the TRUE board, 150k nodes, every legal move; leaving the king capturable counts as a loss. The v11 diagnosis showed this judge reproduces the arena ordering of our versions. The earlier depth-5 kernel judge did not, so it is retired.
- **Primary metric:** blunder rate = share of decisions whose regret against the judge's best move is >= 300 cp.
  **Secondary:** mean regret (cp); king-hanging rate.
- **Determinism:** fixed node and board budgets instead of wall-clock, so a variant's move depends only on (position, seed). Budgets are calibrated to the median arena think time. 3 seeds per arm. This removes the 41% move churn we measured between identical wall-clock runs.
- **Test:** paired comparison over positions: McNemar on per-position blunder indicators, plus a paired bootstrap CI on the rate difference. With ~667 paired positions this resolves differences of roughly 2-3 points, which 12-game matches cannot.
- **Rule:** never evaluate on positions selected *because* the bot erred there without a re-roll control. Our "70% of mistakes flipped" result was regression to the mean.

### P-GAME: games (confirmation only)
- 180+2, color-balanced, fixed opponent pool (v8, v11, v14; frozen worktrees), at most N/2 games running in parallel so clocks are not starved.
- Score with Wilson 95% CI; two-sided binomial test on decisive games.
- Used only for 2-3 headline comparisons, with N fixed in advance by a power calculation (N=100 gives SE ~0.05).

### P-CORPUS: comparison with other teams
- 31k+ public arena replays. Comparisons against other teams use **matched opponent strength** (opponents rated 1400-1750), as in `value/gap_breakdown.py`. Mistake taxonomy from `value/loss_anatomy.py`.

---

## 2. Research questions

### RQ0. Did any change measurably move our arena strength? (P-ARENA, **new analysis of existing data**)
- Observed (Dec 12, current-rating proxy):
  - v1 0.18 [0.13, 0.24] (176 games) -> v4 0.50 [0.36, 0.64] (44): the one clear jump.
  - Every later version with >= 100 games sits at 0.38-0.49 with overlapping CIs: v10 0.42 (166), v11 0.41 (366), v14 0.49 (146), v16 0.38 (124), v19 0.46 (276).
  - v14's early 0.56 over 71 games regressed to 0.49 over 146.
- Prediction: after opponent adjustment, no pair among v10, v11, v14, v19 differs at p < 0.05.
- Reading: after Dec 2, nothing we shipped measurably changed arena strength. Local tests could not detect the differences we were chasing, and the arena could not either at the sample sizes each version got.

Status key: **keep** = already formal; **rerun** = re-measure under the protocol; **new** = not yet run.

### RQ1. Can we reconstruct the hidden board? (tracker + belief)
- H1a: the exact tracker is sound and the relaxed tracker is a sound over-approximation. **keep** (1.19M decisions, 0 failures).
- H1b: the diffusion model beats frequency and last-seen baselines on unseen teams. **keep** (0.281 vs 0.848 vs 1.63 bits/square; per-ablation rows: capture marks, data size, tracker inputs).
- H1c: truth retention under the cap. Policies: uniform cut, belief top-k (v14), likelihood-ordered cap, parked worlds, 300k enumeration (Christine). **rerun** all of them on one fixed game set (today they are measured on different game sets).
- Prediction: retention ordering uniform << top-k < likelihood-ordered ≈ parked; uniform loses the truth in >= 10% of midgame decisions.

### RQ2. Does a better belief produce better decisions?
- Arms on P-POS, holding the decision rule fixed at v14: uniform weights; capmark T=1 (shipped); capmark T=3 (best calibrated); oracle weights (true board weight 1, rest as usual).
- Prediction: T=1 vs T=3 within +-1 pt; uniform -> capmark < 2 pts; oracle weights < 3 pts. In short, belief quality is not the bottleneck.
- Replaces: the temperature A/Bs (15-8-1, 4-8/7-5), `belief_check`, the calibration ceiling (<= 0.6 pt). **rerun**

### RQ3. Where do the decision errors come from? (central experiment, **new**)
Same 667 positions, v14 decision rule, one component replaced per arm:
1. v14 as is;
2. true board forced into the sample;
3. true board only (perfect information, same search);
4. same belief boards, plain Stockfish per-board values instead of our wrapper;
5. same as 1 with king-capture values capped in the average.
- Reading: 1->2 = tracker loss; 2->3 = fog; 1->4 = value wrapper / aggregation; 1->5 = forced-win boards.
- Prediction (from the 30-case spot checks in `reports/v17`): most of the 1->3 gap is already closed by arm 4, so the aggregation over boards is at fault, not information. Tracker loss contributes 1-2 pts.

### RQ4. Can penalty terms in the decision rule fix those errors?
- Arms on P-POS, each knob alone on v14, at its tested value: capture-risk, king exposure, queen exposure, piece exposure, invisible attack, security penalty, v15 risk pass, v16 safety filter, v17 finalist verification, win-probability aggregation, win_cap.
- Plus the magnitude argument: on real mistakes the search prefers the losing move by ~800 cp, while the penalties are ~50-100 cp.
- Prediction: no single knob moves the blunder rate by more than 2 pts.
- Replaces: 20+ separate 12-game A/Bs and two-run replays. **rerun**

### RQ5. Do equilibrium-based or learned decision rules do better?
- Arms on P-POS: learned value net (v1, v2); 2-ply capture rule; stage-1 information-set solver; lean bot (one-pass, staged); lean + GT-CFR; final lean (U, C tokens).
- Then P-GAME, 3 arms x 100 games against the fixed pool: v14, lean 2-ply, final GT-CFR lean.
- Prediction: GT-CFR lean beats v14 on P-POS (blunders <= 5% vs ~7%) and scores >= 0.55 vs the pool.
- **rerun**: earlier sets mix time controls (600+5 vs 180+2) and change several settings at once.

### RQ6. How do we differ from teams that did well?
- P-CORPUS, matched opponents: avoidable losing moves per 100 moves, risk appetite vs risk selection, exposure of chosen moves, hidden-check rates.
- Calibration of the uniform opponent model: hidden checks played 16% of the time vs 5% under uniform.
- **keep**, with a refresh on the latest replays if time allows.

### Methodology audit (reported as a lesson, not a question)
- Of 35 logged local A/Bs (12-24 games each), **3 reached p < 0.05** on a two-sided binomial test of decisive games (10-1, 3-13, 1-11). About 1.75 would be expected by chance if no change did anything.
- Yet these A/Bs decided every ship or reject from v10 to v18. They did not predict the arena: internal v13 passed its A/Bs, then went 8-20 in the arena as arena v12.
- Replay noise: 41% of moves change between identical wall-clock runs.

---

## 3. Work and schedule

| When | Work |
|---|---|
| Fri | Build the P-POS harness: deterministic budgets in replay_debug and the lean bot; judge cache. Validate that P-POS orders v8 < v11 < v14 as the arena does. Write predictions into this file and commit before any run. |
| Fri night | RQ2, RQ3 and RQ4 arms (~25 arms x 3 seeds; ~6 h on 14 workers). RQ1c retention runs. |
| Sat | Analyse RQ2-4. RQ5 P-POS arms. Launch P-GAME overnight (~300 games, ~7 h at 6 parallel). Draft sections 1-4. |
| Sun | RQ5 games, figures, sections 5-7, full draft. |

Risks:
- Deterministic budgets make the bot play differently from the arena build. Mitigation: calibrate budgets to the median arena think time, and report the P-POS blunder rate of the wall-clock build alongside.
- P-POS judges single decisions, not game trajectories. The P-GAME confirmation covers that gap for RQ5 only.
