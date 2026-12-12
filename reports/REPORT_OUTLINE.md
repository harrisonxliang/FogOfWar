# Report outline: FoW chess bot (draft)

Target: 9 pages plus references and the AI statement (check whether the appendix counts toward the 10 pages).
Thesis to carry through the report: **our bot did not lose on information. It lost on decisions.**
The belief model was accurate and the tracker was sound. The losses came from (a) decisions that were
confidently over-optimistic on sampled boards, (b) a tracker that silently dropped the true board, and
(c) a uniform opponent model. Our evaluation was also too noisy to tell real gains from luck.

Every number below is a pointer to where it lives in the repo. Recheck each one before it goes into prose.

---

## 0. Abstract (≈0.25 p)
- What we built: a PIMC-style planner over a belief-weighted set of consistent boards, with a diffusion belief model, a C++ tracker and search kernel, and Stockfish leaves. Late in the project, a lean bot with Obscuro-style GT-CFR.
- Result (leaderboard snapshot Dec 11; competition ends Dec 11 23:59): Elo 1574, rank 45/65 overall and 43/59 student teams (student median 1673). Career record 575-22-895 over 1492 games. Active arena version 19: 120-4-148 (44.9%) over 272 games. Rating range over the last 200 games: 1520-1592. Refresh these after the deadline. Best arena version v14: 39-31-1 over 71 games, performance ~1663.
- Main finding: at matched opponents, v14 makes avoidable losing moves 3-4x as often as every other group (6.0 vs 1.8-3.0 per 100 moves). Priced in game points, these mistakes account for about the whole score gap to top teams.

## 1. Team and contributions (≈0.3 p). Required by the grading policy.
Draft from `git shortlog` / commit history. **Each member must confirm their own line.**
- **Harrison Liang**: diffusion belief model (data pipeline, MDLM training, ONNX/int8, capture marks, tracker-constraint inputs); replay downloader; likelihood-ordered tracker cap; security penalty; value network; behaviour-cloning policy; mistake and diagnostic studies (value/, reports/v15-v18); lean bot, relaxed tracker and GT-CFR (gt/).
- **David Coll**: planner and decision layer (boardeval/, bot/); C++ alpha-beta kernel; Stockfish hybrid evaluator; risk and capture-risk terms; belief temperature and top-k world selection; arena releases v2-v17; CHANGELOG and version notes; most self-play A/Bs.
- **Christine Onianwa**: exact board-set enumeration (Python, then C++ tracker). Add anything not in git.
- Timeline note for staff: the first submissions were Dec 1, and most work was compressed into Nov 25 to Dec 10. Our arena record includes many short-lived versions (v1-v17).

## 2. Problem and approach (≈0.75 p)
- FoW rules that matter for strategy: the king is captured rather than checkmated, vision comes from our own moves, and 180+2 is a short clock. Black carries one more unknown move, so its board sets are ~10x larger.
- Framing as an extensive-form game with imperfect information (L07): information sets are the sets of boards consistent with our observation history.
- Our pipeline, one paragraph per stage: Tracker → Belief → Sampling → Evaluator → Search → Opponent model → Choice → Time. This is the CHANGELOG schema, and it is a good organizing device for Section 4.
- **Figure 1:** pipeline diagram.

## 3. Course connections (≈0.5 p, or woven into Section 4. The policy asks for this explicitly.)
| Course topic | Where it shows up |
|---|---|
| L07 EFGs, information sets, perfect recall | tracker = exact information set; relaxed tracker = sound over-approximation |
| L08 CFR / CFR+ | stage-1 information-set solver; GT-CFR (Obscuro) in the lean bot |
| L06 importance sampling | belief-weighted board sampling; breadth control variate (full-set quiescence corrects a 16-board sample) |
| L09 deep MARL, decision-time planning, DeepNash/Ataraxos | learned value net and BC policy (both negative); DTP over sampled boards |
| L15 calibration | belief calibration (ECE ≤ 0.005); temperature T=3 wins log-loss but loses decisions; hidden checks underrated 2x |
| L16 large games, double-oracle-style growth | growing tree, move shortlists |
| Obscuro (Zhang & Sandholm, course staff), PIMC and strategy fusion literature | why PIMC is over-optimistic; fusion check |
Source: `research_notes/Course based FoW bot strategies/course_content_mapping.md`.

## 4. What we tried, why, and how it worked (≈4 p: the core)
For each item: **motivation (measurement) → change → evidence (W-L-D with SE/CI, or corpus metric) → verdict.**
Group by pipeline stage, not by date. Use one master table (Table 1) plus short prose for the important ones.

### 4.1 Belief: diffusion model (worked as a model, did not move decisions)
- 0.81M-param masked discrete diffusion transformer trained on 19k arena games. On 5 held-out teams: 0.281 bits/hidden square vs 0.848 for the frequency prior and 1.63 for last-seen. Accuracy 0.889, ECE ≤ 0.005. Capture marks: 0.288 → 0.271 ELBO bits (`belief/results/RESULTS.md`).
- In the bot: capmark weighting (log-loss 0.61 → 0.40). Temperature: T=3 is better calibrated but T=1 wins games (15-8-1 over 24).
- **Negative result:** `belief_check` / `joint_worlds` show the model ranks the real board well but does not change move choice. Calibration fixes add ≤ 0.6 pt. Lesson: belief accuracy was not the bottleneck.
- **Figure 2:** calibration plot plus input ladder (already made for the presentation).

### 4.2 Tracker: exact set, capping, truth loss (a real bug, found late)
- Exact C++ enumeration (Christine); 100k cap with a uniform random subset → the true board was missing in ~13-16% of decisions (20-30% in moves 11-40), and v14's avoidable-loss rate doubles when it is (11.8% vs 5.9%).
- Fixes: belief-guided top-k (true board kept 96/91/77% vs 66/26/11%, which fixed black's 36% vs white's 70%); likelihood-ordered cap (truth loss 10.4 → 0.8% white); relaxed per-piece tracker (sound on 1.19M decisions, 0 failures).

### 4.3 Evaluator and search
- C++ kernel (4.3 Mnodes/s, MVV-LVA -27% nodes, delta pruning -37%); Stockfish hybrid (plain SF lost 7-9 to the kernel; hybrid 8-7-1).
- Hand-built fog terms, each fit on the 31k-game corpus and then A/B'd: king exposure (kept), queen exposure (kept), piece exposure (6-9, rejected), invisible attack (5-7, rejected), vision, pawn and seen-key terms (neutral).

### 4.4 Choice and risk: the long tail of penalties (mostly failed, and this is the instructive part)
- Kept: capture-risk penalty (7-3-2, 8-4), opening book, draw steering, terminal value 2500 (15-9).
- **Packaging bug (from teammates' v18 note on origin/main):** arena v15-v17 shipped the old Nov 23 'planes' belief model instead of the capmark model. That silently disabled the tracker prior and belief-guided world selection, so v15-v17 arena results do not measure what we thought they measured. This is a failure cause in its own right; put it in Section 5.
- Rejected: win-probability aggregation (3-13, with mechanism), security penalty (0.485 over 133), v15 risk pass, v16 safety filter, v17 finalist verification (no replay gain).
- **Why they failed** (`reports/v15/why_risk.py`, `reports/v17/true_board_check.py`): on real mistakes the deep search rates the losing move ~800 cp above the safe one, consistently across 8 sampled boards (std ~90 cp). A 50-100 cp penalty cannot overturn that. Forced-win boards (≥ 50,000 cp) appear for the losing move in 27% of these cases.

### 4.5 Opponent modelling
- Method C (diffusion opponent) 8-8; fingerprinting rejected (11-25% identification); opponent-view Stockfish 1-11. Per-opponent oracle prior +0.46 nats: the signal exists, but it can't be identified at runtime.

### 4.6 Learned alternatives (negative)
- Value net: predicts outcomes well but picks bad moves (28-37% blunders vs v14's 9.1%). BC policy from top teams' fogged views: result ___.

### 4.7 Fresh-start lean bot and GT-CFR (Dec 8-10)
- Motivation: stop tuning PIMC. 512 boards (half belief, half uniform), 2-ply capture outcome, CVaR risk.
- Stage-1 solver failed its pre-stated kill criterion (5.7% vs ≤ 4% avoidable).
- Then: relaxed fallback, check weighting, staged deepening, GT-CFR, Stockfish leaves, value-picked boards, union shortlist, clock budget.
- **Table 2 (game sets vs our own v8/v11/v14/v14N; score vs real bots, ±1 SE):** games1 0.52±0.10 (26) · games3 0.62±0.07 (52) · games4 staged 0.62±0.10 · games6 GT-CFR 0.82±0.07 (28) · games13 U 0.83±0.07 (26) · **at 180+2: games14 0.44±0.18 (8), games15 C 0.79±0.08 (26)**.
- Caveats to state plainly: the opponents are our own earlier bots, the sets differ in time control and machine load, configurations change several tokens at once, and no lean build was validated in the arena (confirm).

## 5. Why the bot failed: diagnosis with evidence (≈1.5 p: the section graders will weigh most)
Argue in order, one claim per paragraph, each with its measurement:
1. **Not compute.** Knight Vision is about 2018 at 0.3 s/move. Top teams beat us with less time.
2. **Not information or exposure.** With opponents matched at 1400-1750, our chosen moves are exactly as exposed as top teams' (0.254 vs 0.254). Threat-exposure AUC is only 0.55-0.58. The belief model is accurate and does not change decisions.
3. **Avoidable decision errors.** 6.0 vs 1.8-3.0 per 100 moves. Priced at ~0.26 pts/game, about the whole 0.89 vs 0.62 gap. About 1/3 is risk appetite and 2/3 is risk selection: our risky moves come true 49% vs 21% for top teams (`value/loss_anatomy.py`, `value/gap_breakdown.py`).
4. **Mechanism: PIMC over-optimism, not fog.** Sampled boards are too alike and the deep search is confidently wrong. Our wrapper rates the losing move at ~-20 cp vs -144 cp for plain SF on the same boards. Forced-win boards dominate the mean.
5. **The tracker dropped the true board** in 13-16% of decisions, which doubled the error rate there. This also confounds our earlier belief-vs-truth analyses.
6. **Uniform opponent model:** real players play an available hidden check 16% of the time vs 5% under uniform, so the bot underrates hidden checks 2-9x.
7. **Release engineering:** v15-v17 ran the wrong belief model (packaging bug). The bot fails open, so this was only visible in the private stderr.
8. **Methodology:** 12-16-game A/Bs (SE ≈ 0.125) cannot resolve < 10% effects. Replays are wall-clock noisy (41% of moves change between identical runs). A selection effect fooled us once: "70% of mistakes flipped" was regression to the mean. So many ship/reject decisions were coin flips, and we spent the budget on knobs instead of on one principled method.
- **Figure 3:** mistake rate per 100 moves, us vs teams by rating band (matched opponents). **Figure 4:** score gap decomposition (bar chart).

## 6. Lessons and what we would do differently (≈0.4 p)
- Instrument the mechanism before building a fix. Pre-state the metric and the expected effect. Use re-roll controls.
- Fix the evaluation harness first: deterministic budgets and larger matches.
- Model the opponent as competent (equilibrium or a population prior) instead of uniform. Start GT-CFR earlier.

## 7. AI use statement (≈0.5-1 p, required to be extensive)
**Write this section yourselves.** Be specific, per member and per component:
- Which code was written mostly by an AI coding assistant (Claude Code) and how you reviewed it (tests, differential checks vs Python, replay checks).
- Which analyses an AI proposed vs which you directed. Which design decisions were human (e.g. "judge by games, not replay", "no king-specific rules", stopping PIMC tuning).
- Literature summaries in `research_notes/` and `reports/*strategies.md` were AI-assisted research. Say so, and say how you verified the claims you cite.
- Report prose: who wrote it. Graders penalise text the authors cannot explain.

## Appendix (if allowed outside the page limit)
- Full A/B table (CHANGELOG rows), arena record per version, hyperparameters, belief-model architecture.

---

## Additional studies worth running (ranked by value per hour)
1. **One rating scale for everything (no new games).** Fit Bradley-Terry/Elo over all local game sets plus the arena games. Every version then gets one number with a CI, which replaces scattered W-L tallies. ~1 h.
2. **Clean ablation ladder at 180+2.** Same opponents, same seeds, same machine load, ≥ 40 games per arm. Arms: lean base → +GT-CFR → +SF leaves → +U → +C. Today the gains are confounded with time control and multiple tokens. Pre-state the expected gain. Overnight.
3. **Oracle-information upper bound.** Run the planner on the true board (or with the true board forced into the sample) vs v14. If it still loses, belief is provably not the bottleneck. This is the single strongest piece of evidence for Section 5. ~Half a day.
4. **Hidden-check prior A/B.** Weight boards with a "competent opponent" population prior and test whether king losses drop. This is a direct test of claim 6. Needs a team decision: it touches the "no opponent prediction" preference.
5. **Arena confidence intervals.** Wilson intervals on each version's arena score and an opponent-adjusted perf CI. Needs only the API data you already have. ~30 min.

## Open items to fill in
- Final Elo/rank after the deadline (snapshot above is from Dec 11).
- Which build arena version 19 is: origin/main documents up to arena v18 (= internal v19). Possibly Christine's 'Enumeration v18 candidate' (003598f)? Ask the team.
- Whether any lean/GT-CFR build was uploaded.
- BC policy result.
- Time controls of games6 and games13 (600+5?). Confirm before comparing them with games15.
