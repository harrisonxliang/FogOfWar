# Improvement candidates from the Dec 7-8 five-lane sweep

**Status (Dec 8, 30-minute build after the go-ahead).** Built behind knobs, all defaults = v16 unless marked
SHIPPED: 1 (capture_risk_mode), 2 (terminal_value), 3 (conversion_mode), 4 (belief_temp_weight), 5 (score_cap),
6 keep_top 0.85 SHIPPED, 7 (opening_book 2) + 8 c5 SHIPPED, 10 (round_admission), 11 (tm_profile),
12 audit line SHIPPED, 15 rep_win_tax SHIPPED. Not built: 9 (needs a corpus download), 13, 14.
A/B results (60+1, 12 games each unless pooled): 2 terminal_value 2500 15-9 pooled -> SHIPPED (v17); 3 conversion
12-11-1 pooled -> off; 4 T_w 2 5-7 -> off; 1 exact risk 4-8 (over-fires: >= 100 cp on 83% of turns, median 399 cp;
quiet queen landings double-count the per-world search), captures-only 5-7 -> off pending a redesign that charges
only the mass the K-sample misses. 180+2 results (12 games each): 5 score_cap 4096 8-3-1 (confirmation run queued);
10 round_admission 4-7-1, with 11 'front' 4-8, with 11 'endgame' 6-6 -> 10 and 11 off. Poisoned-capture autopsy
(scratchpad/poison/): the real mechanism was the breadth control variate carrying unclipped king-capture mass ->
breadth_clip knob built (bot/breadth.py), offline acceptance passed, but 60+1 A/Bs 19-27-2 pooled over four runs -> OFF;
remaining poisoned captures are belief-weight failures (truth rank 5-119 at top-1 0.25-0.82) = next lever.
13 per-pair fast path built (bot/sf_search.py, knob sf_raw), 180+2 A/B running. 9 CLOSED: the recency gain was a
smoothing artefact (~0.02 nats/position real); the live candidate is opening_alpha 1 -> 5 (+0.19 nats on the same
metric, tracker-based check pending). The book's balanced-mean statistic is fragile (+6% games flips 3/59 moves). Tests: bot/test_capture_risk_exact.py, boardeval/test_terminal_value.py, bot/test_conversion.py,
bot/test_planner_dec8.py, bot/test_opening_book.py, bot/test_round_admission.py, bot/test_timeman.py.


Five parallel autopsies of our 97 v14/v15 arena games, the 31k-game corpus and the
pipeline itself (reports: scratchpad lanes/lane_A..E.md; parent verification in
NOTES.md "Dec 7-8 night"). Nothing below is built yet. Ranked by expected arena
gain within each group; "verified" = the parent recounted the headline number
from the lane's data file; "consistent" = it agrees with earlier measurements.

## Group 1 — Choice: the poisoned-capture leak (largest measured leak after the tracker)

1. **Exact belief-based recapture risk** (lanes A + E, verified). Evidence: on 458
   of our N/B/R/Q captures the live capture_risk table averages 68-106 cp in every
   risk bucket (no information), while the bot's own belief mass that the landing
   square is attacked predicts the realised hidden recapture: 6% when the mass is
   below 10%, 57-77% above it. Queen captures: 33 of 110 poisoned; a penalty from
   the exact mass (>= 150 cp) catches 25 of 33 and taxes 11 of 77 clean ones; the
   live proxy catches 0. 21 of the 28 leads we failed to convert started with a
   poisoned capture. Entails: bot/capture_risk.py gains an exact mode (hidden
   attackers per landing square over the top-512 scored worlds, the king counted
   as an attacker, 50/50 mix of table and belief), applied to all captures, quiet
   queen landings and promotions; knobs capture_risk_mode, queen_risk scale,
   optional veto when ahead by 3+. Half a day. Test: the 42 poisoned decisions and
   18 correct FoW mating sacrifices offline, then A/B 24 at 60+1 and 12 at 180+2.
   Risk: passivity (the hang_risk lesson); mitigated by charging only where the
   belief itself says the square is attacked.
2. **win_cap redesign** (lanes E + A, verified). Evidence: with win_cap 1500 every
   move saturates once the position is worth 1500+ in all worlds: "quiet +1800" =
   "king capture in 9 of 16 worlds" = 1560 < "progress +2200" = 1640 (lam 0.2); a
   terminal-only clip (values >= 50000 -> 2500) or win_cap 4000 restores the order
   while the fd1n9pis snipe shape still loses (-160 / -85). Lane A: of 28 king-
   adjacent queen captures, cap 1500 still buys 9 "mate in some worlds, lose the
   queen in the rest" gambles (all the arena losses in the set) and keeps 6 real
   mates. Entails: decide.aggregate clips terminal values only (knob
   terminal_value 2500) and/or scales the cap by belief-weighted material lead
   (ahead >= 3: 500, even 1000, behind: 3000); ~1 hour. Test: unit cases, the 9
   gambles + 6 mates + fd1n9pis replays, A/B 24 + 12 vs v16.
3. **Conversion mode: risk appetite by material lead** (lane A). Evidence: when
   ahead by 3+ we lose 47 net pawns per 100 moves vs 8 when even (poisoned
   captures 17.8, hidden snipes 26.1); 26 of 45 losses were conversion failures.
   Entails: lead-bucketed knobs: capture_risk x2 (or item 1 x1.5), lam 0.2 ->
   0.35, risk_cap 0.25 -> 0.15 when ahead by 3+, reversed when behind; cp
   aggregation unchanged (not the rejected win-probability aggregation). ~2 hours.
   Test: the 26 conversion losses' first post-peak decisions offline; A/B 24 + 12
   and the conversion rate of 3+ leads inside them.

## Group 2 — Belief / Tracker (item 2 answered)

4. **Two belief temperatures** (lane B; consistent with the Dec 3/4 findings).
   Evidence: on 3228 decisions and 144 real sniper decisions of our 97 games, T=3
   beats the live T=1 by +1.03 nats (ordinary) and +1.23 (snipers); snipes the
   belief called "< 2% likely" fall from 19% to 10%; the same ranking on both
   sets, so there is no sniper-specific calibration to make. T=3 everywhere lost
   the Dec 4 decisions A/B because the same weights drive the 16-world sample.
   Entails: sample/select at T=1, weigh (aggregate mean, veto, breadth) at
   belief_temp_weight 2-3; ~40 lines. Test: A/B T_w 2 and 3 vs 1, 24 at 60+1 then
   180+2. Risk: over-caution; start at 2.
5. **Scored set 1536 -> 4096, breadth pass held at 1536** (lane B). Evidence: on
   1015 decisions with |S| > 1664 the true board is in the scored set 75.5% ->
   85.8% (60k-200k sets 45% -> 62%; sniper decisions above the cap 71% -> 86%);
   the 128 random extras catch the truth 1% of the time. Entails: ~15 lines,
   +20 ms per move. Test: A/B at 180+2 only.
6. **Tracker cap tuning** (lane B). keep_top 0.7 -> 0.85: truth survives a cap cut
   97.1% -> 97.7% (187 real cap moments), truth absent 1.92% -> 1.57% on 35
   cap-reaching lost games; zero code. Plus a hard bound on the parked-worlds
   catch-up (85 of 2806 updates ran over the 1.5 s budget under load, max 1.98 s;
   ~20 lines of C++, timing test only). Rejected by the same lane: tracker cap
   150k/200k (worse: time-bound), coverage-based cut rule (no better than 85/15),
   plausibility/opening reweighting (<= 0.08 nats).

## Group 3 — Opening (item 7 answered)

7. **Observation-keyed opening book to our 5th move** (lane C, table verified).
   Evidence: 59 nodes keyed on (ply, our exact 64-square observation) with a
   >= 3-player edge over the node mean among 1700+ movers; it fires on 94-100% of
   our decisions at plies 1-6; our v14/v15 regret vs the book move +0.03 to +0.07
   points per game. Entails: belief/opening_book.json + a builder, a lookup in the
   entry.py book branch for plies <= 10, knob opening_book 2; 1-2 hours. Test:
   smoke only (self-play cannot judge openings against a diverse field); arena at
   40+ games. Risk: structures our planner did not choose; truncate to k <= 4 if
   early material worsens.
8. **1...c5 instead of 1...c6** (lane C, verified; the first node of item 7, one
   line on its own). Every estimator puts c5 0.03-0.10 points above c6 for black
   among strong players (balanced residual over players: c5 0.000, d5 -0.041,
   c6 -0.051, Nf6 -0.104); our c6 scored 46% in 48 games.
9. **Opening prior refresh with recency weighting** (lane C). Evidence: on our 97
   recent games the position prior built from the newest 8.5k corpus games scores
   -8.68 nats vs -9.14 for all 31k; the field's openings drift week to week.
   Entails: download Dec 2 -> now (~20k games), rebuild opening_prior.npz with
   weight 2^(-age/4 days); ~1 hour, mostly download. Risk: low (fail-open file).
   Also closed by this lane: opponent identification from early observations tops
   out at 13% (the protocol never gives the name), so no opponent-specific play.

## Group 4 — Time / Search

10. **Stockfish-aware round admission** (lane D; clock profile verified). Evidence:
    the widening schedule was tuned for the 0.4 ms kernel; at 5.7 ms per
    Stockfish pair the 32-world round never completes inside 7.5 s, the deep
    stages (d5-d7 on the leaders) are reached in 0% of 7.5 s and 11 s runs and
    100% at 20 s, and 10-43% of each turn's scored pairs are thrown away with the
    aborted round. Entails: predict a round's cost from this turn's ms per pair,
    shrink k or skip to the deep stage when it cannot finish; fixed node counts
    per depth instead of the load-dependent speed factor; knob round_admission.
    Half a day. Test: agreement with a 20 s reference at 7.5 s on 30+ positions,
    then A/B at 180+2.
11. **Time manager redesign** (lanes D + E, direction contested). Facts: 39% of our
    moves sit at the 7.5 s cap; games end with a median 55 s unused; at ply 80 we
    hold 38 s vs 85 for the field and score 35% in games that long; decisive
    losses happen at plies 15-30. Lane D front-loads (reserve-based, cap 11 s at
    plies 10-29, still ends safer); lane E saves for the endgame (cap 6 s then
    4.5 s, divisor 20/24, matches the 1900+ clock curve). Lane D's experiment
    found extra seconds buy nothing until item 10 fixes the round structure.
    Entails: budget_for(remaining, increment, ply) with 3-5 knobs, 1 hour each;
    plus stop deducting tracker time from the cap on 100k positions when the clock
    allows. Test: both schedules vs v16 at 180+2 only, after item 10.
12. **Decision audit line in stderr** (lane D, tooling). The k6lvabhg Qa3 move is
    not reproducible (rank 42-45 of 45 in every local run); the only consistent
    mechanism is the belief weights not reaching the aggregate that turn, and no
    stderr field can show it. Entails: one line per move with the top-5 aggregate
    scores, pairs scored, deep stages reached, worlds with |V| > 40000 and their
    mass, and whether log_weights was None; 1 hour; WSL dry run.
13. **Per-pair Python overhead** (lane D). Engine time is 60-77% of wall per pair;
    1.5-2.3 ms is Python (set_fen, castling cleanup, FEN cache key, board
    copies). Removing half buys 15-20% more pairs per turn. Half a day; values
    must stay bit-identical.
14. **Pooled-round aggregation** (lane D, unproven). Consecutive full-width rounds
    score the same candidates on independent samples and the later one replaces
    the earlier; pooling gives a 24-world estimate for free. Experiment on 5
    positions changed the move in 2 of 13 runs, one each way. Re-measure on 30+
    positions before building.

## Group 5 — small

15. **Anti-repetition when winning** (lane E). One thrown half point in 97 games
    (od1dv534: Qh4-h8-h4 at +600 cp); 1900+ bots draw 8% of their 3+ leads.
    Entails: tax a repeated (observation, move) 200 cp per recurrence when our
    value > +300; 10 lines; arena-only validation.

## Suggested first batch

Items 1, 2, 4, 7+8, 10, 12 (cheap, independent, each on its own A/B); 3, 5, 6, 9,
11 as the second wave; 13, 14, 15 opportunistic. Every A/B against v16 at both
clocks where the effect can show in self-play; openings and the time manager are
judged in the arena and at 180+2 respectively.
