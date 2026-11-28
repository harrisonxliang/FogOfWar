# Belief model B: results

The model is **arena30k_capmark_s0**:
- a 0.81M-parameter masked discrete diffusion transformer;
- trained on 19,263 arena games from 50 teams;
- uses capture-mark features.

The deployed file is `belief/B_capmark_int8.onnx`. The bot must build views with `ViewTracker(viewer_is_white, capture_marks=True)`.

All numbers are on the **test split**: 4,938 games (814k positions) against **5 teams never seen in training**. Every comparison below uses the identical test games. Brackets give 95% bootstrap CIs over games. Each training configuration was run with **one seed**; the handoff asks for 3, and those runs have not been done.

## Main table

Bits per hidden square (lower is better):

| Model / baseline | ELBO bits | One-step bits | Accuracy (all / per-class mean) | True-board log-lik. (bits) |
|---|---|---|---|---|
| **B, 30k games + capture marks** | **0.271** [0.269, 0.274] | **0.444** [0.441, 0.448] | **0.889 / 0.689** | **0.281** [0.272, 0.289] |
| B, 30k games | 0.288 [0.285, 0.290] | 0.464 [0.460, 0.468] | 0.885 / 0.675 | 0.296 [0.287, 0.304] |
| B, 17k games | 0.298 [0.295, 0.300] | 0.476 [0.472, 0.480] | 0.882 / 0.666 | n/a |
| Frequency prior (per ply bucket × square) | n/a | 0.848 [0.843, 0.853] | n/a | n/a |
| Last-seen (ε-smoothed) | n/a | 1.630 [1.621, 1.637] | n/a | n/a |

- **ELBO:** the model's diffusion bound on bits per hidden square.
- **One-step:** the same network at T = 1, with every unseen square masked; this is the per-square classifier.
- **True-board log-likelihood:** exact chain rule, `log_prob(view, true board)`, on 2,000 views.

**Per-class one-step accuracy** (B + capture marks): empty 0.954, P 0.869, N 0.664, B 0.639, R 0.606, Q 0.547, K 0.547.

**Calibration** (ECE of one-step marginals): ≤ 0.005 for every class; see `calibration.png`. Bishops and rooks are slightly overconfident between p = 0.6 and 0.9.

### By stratum (B + capture marks; ELBO bits / one-step bits)

| Stratum | Model | Frequency | Last-seen |
|---|---|---|---|
| ply 0–20 | 0.167 / 0.360 | 0.637 | 2.457 |
| ply 21–60 | 0.347 / 0.577 | 1.104 | 1.678 |
| ply 61+ | 0.259 / 0.369 | 0.729 | 1.138 |
| 0–24 unseen squares | 0.315 / 0.558 | 1.110 | 1.987 |
| 25–31 unseen | 0.277 / 0.491 | 0.907 | 1.967 |
| 32–39 unseen | 0.265 / 0.411 | 0.813 | 1.428 |
| 40–64 unseen | 0.246 / 0.342 | 0.654 | 1.103 |

## Acceptance criteria (handoff v1)

| Criterion | Result |
|---|---|
| ViewTracker features match the true board on 100% of plies, excluding logged promotion cases | ✅ 0 mismatches in 4.96M positions; every typed capture mark is correct |
| Beats last-seen and frequency baselines with non-overlapping CIs | ✅ |
| Sample validity ≥ 99% with constraints on | ✅ 99.60%; 100% excluding the 77 views with an unseen enemy promotion |
| ONNX parity | ✅ max \|logit diff\| 1.9e-5; 64/64 sampled boards identical |
| Batch 64, T = 4, p99 < 0.4 s in the 2-CPU container (int8) | ⚠️ Borderline: 341 ms and 422 ms on two runs of this architecture. T = 2 gives 192–226 ms. The handoff's first fallback (reduce T) is taken: **use T = 2**. |
| B.onnx < 5 MB; init + warm-up < 3 s | ✅ 3.3 MB fp32, 0.95 MB int8; 0.2–0.5 s |
| int8 kept only if one-step CE worsens < 1% | ✅ +0.06% (`int8_accuracy_capmark.json`); argmax agreement 99.6% |

Latency was measured on the 30k model, which has the same architecture and FLOPs (`bench_int8_arena30k_lookahead.md`).

## Sampled boards (2,000 views × 8 samples)

| T | Validity | Distinct boards of 8 | Square accuracy | Piece accuracy |
|---|---|---|---|---|
| 1 | 99.60% | 7.26 | 0.819 | 0.663 |
| **2** | 99.60% | 7.08 | 0.825 | 0.677 |
| 4 | 99.60% | 6.85 | 0.830 | 0.686 |
| 8 | 99.60% | 6.78 | 0.832 | 0.690 |

Without the sampler's constraints, validity is only 29% / 47% / 66% / 82% at T = 1 / 2 / 4 / 8.

## Analyses (`analysis/`, from `belief/analysis.py`)

**Belief decay** (`analysis/belief_decay.png`)
- For every piece type, the model's probability that a piece is still where it was last seen tracks the true rate closely from 1 to 60+ plies.
- One systematic error: it is slightly too pessimistic at 6–10 plies and slightly too optimistic past 40. This is because the model's age input lumps everything from 6 plies onward into "6+".
- Fresh capture marks (1–2 plies) are near-certain (99–100%) and the model matches. After that, the chance the capturer is still there falls from about 70% to 22%.

**Uncertainty vs error** (`analysis/uncertainty_vs_error.png`)
- Square by square, the model's entropy predicts its actual cross-entropy almost exactly (the decile curve lies on the diagonal).
- Over the game, it is slightly overconfident in plies 15–45, about 0.04–0.06 bits: the opening-to-middlegame transition of teams it has never seen.

**Localisation** (true square's rank among hidden squares, by the model's probability for that piece type)

| Piece | Top-1 | Top-3 | Top-5 |
|---|---|---|---|
| King | 63% | 84% | 90% |
| Queen | 63% | 79% | 86% |
| Rook | 40% | 79% | 88% |
| Bishop | 46% | 84% | 92% |
| Knight | 49% | 85% | 93% |
| Pawn* | 21% | 56% | 81% |

\* Pawns share their probability across several pawns, so a single pawn's rank understates the model.

72% of the model's king probability lies within one square of the true king.

**Whole-board realism of samples**

Means over 2,000 views; samples are 8 per view:

| Statistic (enemy side) | Truth | T = 1 | T = 2 | T = 4 |
|---|---|---|---|---|
| Doubled pawns | 0.155 | 0.419 | 0.287 | 0.217 |
| Isolated pawns | 0.709 | 0.888 | 0.803 | 0.757 |
| King on back rank in a castled zone (files a–c or g–h) | 0.470 | 0.414 | 0.434 | 0.444 |
| King rank (0 = own back rank) | 0.313 | 0.531 | 0.435 | 0.393 |
| King-rank distribution, TV distance to truth | n/a | 0.060 | 0.033 | 0.024 |
| Our king attacked by an enemy piece | 0.022 | 0.025 | 0.024 | 0.023 |
| Enemy king capturable on our move | 0.006 | 0.010 | 0.008 | 0.007 |

- Pawn advancement and piece-to-king distance match the truth at every T.
- Per-square accuracy barely changes with T. Whole-board coherence does: multi-step sampling roughly halves the excess doubled pawns and the king-placement error.
- This is the real cost of T = 2 against T = 4, and the one to watch in play.

**Diversity and coverage** (`analysis/diversity.png`, `analysis/diversity.json`; from `belief/diversity.py`)

Setup: 100 random test positions per game stage, 512 samples each, constrained sampler. "One square per step" is T = 64, i.e. sampling from the model's own joint.

| | Opening | Middlegame | Endgame |
|---|---|---|---|
| Distinct boards among 512 samples: T = 2 / 4 / one per step | 225 / 171 / 103 | 348 / 310 / 267 | 337 / 316 / 287 |
| True board among 8 samples: T = 2 / 4 / one per step | 42% / 43% / 47% | 14% / 16% / 19% | 11% / 7% / 16% |
| True board among 512 samples: T = 2 / 4 / one per step | 80% / 83% / 87% | 51% / 55% / 56% | 54% / 57% / 60% |
| Wrong squares in the closest of 8 samples: T = 2 / 4 / one per step | 2.2 / 2.1 / 1.9 | 3.6 / 3.7 / 3.2 | 3.5 / 3.5 / 3.1 |
| Model's whole-board uncertainty, bits (effective boards, median) | 5.0 (~17) | 9.5 (~650) | 10.8 (~1,450) |
| Bits the model gives the true board | 5.4 | 9.2 | 10.2 |
| Bits the model gives sampled boards: T = 2 / 4 / one per step | 14.7 / 9.1 / 5.0 | 16.0 / 12.4 / 9.5 | 14.4 / 12.5 / 10.5 |

- **Range:** the sampler keeps producing new boards, hundreds of distinct ones per 512 samples. The closest of only 8 samples is typically 2–4 squares from the truth.
- **Calibration at board level:** the model's whole-board uncertainty matches how surprised it is by the true board.
- **Fast samplers over-disperse:** T = 2 and T = 4 produce more distinct boards than the model's own joint, but they find the truth less often. By the model's own probabilities, T = 2 boards are 2^5–2^10 times less likely than the boards it believes in. That extra variety is mostly incoherence from filling many squares in one pass (compare the realism table).

**By opponent team** (one-step bits per hidden square, held-out teams)

| Opponent | Games | One-step bits | Accuracy |
|---|---|---|---|
| Prickly Bush | 1,232 | 0.400 [0.393, 0.407] | 0.901 |
| HYPOTHERMIA | 1,323 | 0.414 [0.407, 0.421] | 0.898 |
| Trojan Horse | 1,243 | 0.415 [0.407, 0.423] | 0.896 |
| minseok and friends | 34 | 0.429 [0.384, 0.469] | 0.890 |
| TA Baseline A | 1,313 | 0.530 [0.519, 0.541] | 0.862 |

TA Baseline A is the hardest opponent to predict.

**Example positions** (`heatmaps/capmark/`)
- **`random/`:** 2 openings, 2 middlegames and 2 endgames, drawn at random with seed 1.
- **`worst/`:** the 3 positions with the lowest one-step probability on the truth, out of 20,000 random positions. These are typically unusual early plans, such as early queenside castling at ply 15, where the model expects the standard setup.

## Known limits

- **Old captures:** capture marks older than about 6 plies are weak evidence, and the model never sees where the viewer captured, or immediate recaptures. See the f8-rook example in `heatmaps/capmark/test_ply50_ex691702.png`.
- **Unseen promotions:** about 3% of positions are outside the inventory constraint; `allow_promotion` is off.
- **Seeds and ablations:** single seed per configuration; the handoff's ablations and size sweep have not been run.
