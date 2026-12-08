"""Aggregation across worlds + the king-safety veto -> final move choice.

Input: V[move][world] — the evaluated outcome of each candidate move in each
sampled world — plus world weights (pass sample_worlds' agg_weights: that is
the renormalized-within-sample weighted mean of NOTES.md §3). Output: one move.

- aggregate: per-move score = (1 - lam) * weighted_mean + lam * worst_case.
  lam = 0 is expected value; lam -> 1 is paranoid (the proposal's danger tilt).
- veto (sample-level): a move is vetoed when the probability mass of sampled
  worlds where it loses the king exceeds `veto_threshold`. threshold = 0
  reproduces the proposal's binary "loses in ANY world" rule. If every move is
  vetoed (the large-S failure mode), fall back to the LEAST losing mass.
- veto_mass_full_s (set-level seam): the real delta veto runs over ALL of S,
  not the K sample — danger flags come from the tracker/rules, weights from
  the belief model with the conservative epsilon_veto mix. Plugs in when
  Christine's tracker lands.

Scale note: LOSS_SCORE matches the centipawn evaluators (+-WIN = 100k). The
normalized tanh pipeline passes loss_threshold=-0.999 instead — thresholds are
parameters, not constants baked into the logic.
"""
from __future__ import annotations

import numpy as np

LOSS_SCORE = -50_000.0  # cp scale: anything at or below counts as "loses the king"
LOSS_SCORE_TANH = -0.999  # same rule on the tanh_eval [-1, 1] scale


def _normalized_weights(values, weights):
    if weights is None:
        return np.full(values.shape[1], 1.0 / values.shape[1])
    weights = np.asarray(weights, dtype=np.float64)
    return weights / weights.sum()


WP_SENTINEL = 40_000.0  # |v| beyond this is a decided game (king loss/win), not cp
TERMINAL = 40_000.0     # v at or above this = we capture the king in that world


def to_win_prob(values, scale):
    """cp -> P(win) via a logistic with `scale` cp per logit unit; decided
    games map to exactly 0 / 1."""
    v = np.asarray(values, dtype=np.float64)
    u = 1.0 / (1.0 + np.exp(-np.clip(v / scale, -30.0, 30.0)))
    u = np.where(v <= -WP_SENTINEL, 0.0, u)
    return np.where(v >= WP_SENTINEL, 1.0, u)


def aggregate(values, weights=None, lam=0.0, wp_scale=0.0, win_cap=0.0,
              terminal_value=0.0):
    """values: (n_moves, n_worlds) array -> (n_moves,) scores.

    win_cap > 0 (Dec 7): clip each world's value at +win_cap BEFORE the mean.
    A sampled world in which our move captures the king is +100k cp; one such
    world in 14 lifts a move's mean by ~7000 cp, so a 7% snipe chance outbids
    a certain bishop (arena fd1n9pis: Bc5 into a known queen because the king
    might have stood on c5). King-LOSS worlds and the lam worst-case tilt are
    untouched: paranoia stays, only the hunt's upside is bounded.

    terminal_value > 0 (Dec 8, lane E): a sampled world in which our move
    captures the king (v >= TERMINAL) is worth exactly terminal_value cp in
    the mean instead of being clipped to win_cap like any +1500 position.
    With win_cap alone every move saturates once the position is worth 1500+
    in all worlds: "quiet +1800" = "mate in 9 of 16 worlds" = 1560 < "shuffle
    +2200" = 1640. Mapping terminal worlds to 2500 and leaving win_cap for the
    rest restores the order (mate in 9/16 -> 2060) while a 7% snipe gamble
    still adds only ~175 cp. King-LOSS worlds stay raw.

    wp_scale > 0 (Dec 3): aggregate in WIN-PROBABILITY space and return the
    certainty-equivalent cp (scale * logit of the aggregate). Averaging cp says a
    10% chance of -900 is worth a 90% chance of +100; averaging P(win) says the
    opposite once ahead (conversion) and the reverse when behind. The lam
    worst-case tilt applies in the same space, so any sampled king loss still
    costs lam of a game. Scores stay in cp so thresholds downstream hold.
    """
    v = np.asarray(values, dtype=np.float64)
    weights = _normalized_weights(v, weights)
    if wp_scale and wp_scale > 0:
        u = to_win_prob(v, wp_scale)
        agg = (1.0 - lam) * (u @ weights) + lam * u.min(axis=1)
        agg = np.clip(agg, 1e-6, 1.0 - 1e-6)
        return wp_scale * np.log(agg / (1.0 - agg))
    vm = np.minimum(v, win_cap) if win_cap and win_cap > 0 else v
    if terminal_value and terminal_value > 0:
        vm = np.where(v >= TERMINAL, terminal_value, vm)
    mean = vm @ weights
    worst = v.min(axis=1)
    return (1.0 - lam) * mean + lam * worst


def losing_mass(values, weights=None, loss_threshold=LOSS_SCORE):
    v = np.asarray(values, dtype=np.float64)
    weights = _normalized_weights(v, weights)
    return (v <= loss_threshold) @ weights


def veto_mass_full_s(danger_flags, log_weights=None, epsilon_veto=0.5):
    """Epsilon-mixed king-danger mass over ALL of S for one candidate move.

    danger_flags: per-world booleans (world lets them capture our king after
    this move) — exact, from the tracker/rules. log_weights: belief-model
    scores for the same worlds; None -> pure count veto (uniform mass).

    Blend identity (NOTES.md §3): with model weights w_hat,
        mass = (1 - eps) * w_hat(danger) + eps * count(danger) / |S|
    so the model can never suppress the danger mass below eps * count-share.
    Compare against delta (default 1% of S) at the call site.
    """
    danger = np.asarray(danger_flags, dtype=bool)
    if log_weights is None:
        return float(danger.mean())
    from boardeval.weighting import veto_weights  # lazy: keeps decide import-light
    return float(danger @ veto_weights(log_weights, epsilon_veto))


def choose(moves, values, weights=None, lam=0.0, veto_threshold=0.0,
           loss_threshold=LOSS_SCORE, wp_scale=0.0, win_cap=0.0,
           terminal_value=0.0):
    """Returns (move, diagnostics). Never returns None if `moves` is nonempty.

    veto_threshold: max tolerated probability mass of king-losing worlds.
    loss_threshold: the "loses the king" score floor (LOSS_SCORE for cp
    evaluators, LOSS_SCORE_TANH for tanh_eval).
    """
    scores = aggregate(values, weights, lam, wp_scale=wp_scale, win_cap=win_cap,
                       terminal_value=terminal_value)
    mass = losing_mass(values, weights, loss_threshold)
    allowed = mass <= veto_threshold
    diagnostics = {'scores': scores, 'losing_mass': mass,
                   'vetoed': int((~allowed).sum()), 'all_vetoed': not allowed.any()}
    if allowed.any():
        candidates = np.where(allowed)[0]
        best = candidates[np.argmax(scores[candidates])]
    else:
        # Every move loses somewhere: least-bad fallback by losing mass,
        # breaking ties by aggregate score.
        least = mass.min()
        candidates = np.where(mass <= least + 1e-12)[0]
        best = candidates[np.argmax(scores[candidates])]
    return moves[best], diagnostics
