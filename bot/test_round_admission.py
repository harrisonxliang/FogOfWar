#!/usr/bin/env python3
"""Unit tests for bot/round_admission.py (CANDIDATES #10).

    .venv/Scripts/python -m pytest bot/test_round_admission.py -q -s
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bot.round_admission import (  # noqa: E402
    MIN_WORLDS, PairClock, admit_round, deep_reserve_seconds,
    depth_cost_multiplier)


@dataclass
class Cfg:
    round_admission: float = 1.0
    deep_topk: int = 5
    deep_schedule: tuple = ((5, 5), (3, 6), (2, 7))
    sf_nodes: tuple = (4000, 16000, 32000, 64000)
    widening: tuple = ((8, 6), (8, None), (16, None), (32, None))


SPP = 0.0057   # lane D E4: 5.7 ms per scored pair at the arena cap


def test_knob_off_returns_input_unchanged():
    cfg = Cfg(round_admission=0.0)
    assert admit_round(32, None, 45, SPP, 0.01, cfg) == (32, None)
    assert admit_round(8, 6, 45, SPP, -5.0, cfg) == (8, 6)
    # negative knob also means off
    assert admit_round(32, None, 45, SPP, 0.0, Cfg(round_admission=-1)) == (32, None)


def test_depth_multipliers_follow_sf_nodes():
    cfg = Cfg()
    assert depth_cost_multiplier(3, cfg.sf_nodes) == 1.0
    assert abs(depth_cost_multiplier(5, cfg.sf_nodes) - 2.95) < 1e-9
    assert abs(depth_cost_multiplier(6, cfg.sf_nodes) - 5.55) < 1e-9
    assert abs(depth_cost_multiplier(7, cfg.sf_nodes) - 10.75) < 1e-9
    # garbage table -> default table, never raises
    assert depth_cost_multiplier(7, None) == depth_cost_multiplier(7, cfg.sf_nodes)
    assert depth_cost_multiplier('x', (1, 2)) == 1.0


def test_deep_reserve_sums_stages():
    cfg = Cfg()
    # 16 worlds, 45 allowed: 5*16*2.95 + 3*16*5.55 + 2*16*10.75 pairs-equiv
    pairs_eq = 5 * 16 * 2.95 + 3 * 16 * 5.55 + 2 * 16 * 10.75
    r = deep_reserve_seconds(cfg, 45, SPP, worlds=16)
    assert abs(r - pairs_eq * SPP) < 1e-9
    print(f'\ndeep reserve at 16 worlds, 5.7 ms/pair: {r:.2f} s; '
          f'at 8 worlds: {deep_reserve_seconds(cfg, 45, SPP, worlds=8):.2f} s')
    # topk is clamped by n_allowed
    r2 = deep_reserve_seconds(cfg, 2, SPP, worlds=16)
    assert abs(r2 - (2 * 16 * 2.95 + 2 * 16 * 5.55 + 2 * 16 * 10.75) * SPP) < 1e-9
    # deep_topk 0 -> no reserve; no rate -> no reserve
    assert deep_reserve_seconds(Cfg(deep_topk=0), 45, SPP) == 0.0
    assert deep_reserve_seconds(cfg, 45, 0.0) == 0.0
    assert deep_reserve_seconds(cfg, 45, SPP, worlds=0) == 0.0


def test_round_that_fits_is_unchanged():
    cfg = Cfg(round_admission=1.0)
    # 8 x 6 = 48 pairs = 0.27 s; reserve at 8 worlds ~2.4 s; 7.4 s left
    assert admit_round(8, 6, 45, SPP, 7.4, cfg) == (8, 6)
    # fixed reserve variant
    assert admit_round(8, None, 45, SPP, 7.0, cfg, deep_reserve=2.0) == (8, None)
    # m >= n_allowed behaves like None
    assert admit_round(8, 100, 45, SPP, 7.0, cfg, deep_reserve=2.0) == (8, 100)


def test_round_that_does_not_fit_shrinks_k_to_largest_fitting():
    cfg = Cfg(round_admission=1.0)
    # Fixed reserve: 16 x 45 x 5.7 ms = 4.10 s; 3.0 s left minus 1.0 reserve
    # leaves 2.0 s -> floor(2.0 / (45 * 0.0057)) = 7 worlds.
    out = admit_round(16, None, 45, SPP, 3.0, cfg, deep_reserve=1.0)
    assert out == (7, None), out
    k, _ = out
    assert k * 45 * SPP + 1.0 <= 3.0
    assert (k + 1) * 45 * SPP + 1.0 > 3.0
    # Computed reserve: cost(k') = k' * (45 * spp + r1), r1 = per-world deep cost
    r1 = deep_reserve_seconds(cfg, 45, SPP, worlds=1)
    left = 5.0
    out = admit_round(32, None, 45, SPP, left, cfg)
    assert out is not None and out[1] is None
    k = out[0]
    assert MIN_WORLDS <= k < 32
    assert k * (45 * SPP) + deep_reserve_seconds(cfg, 45, SPP, worlds=k) <= left
    assert (k + 1) * (45 * SPP) + deep_reserve_seconds(cfg, 45, SPP, worlds=k + 1) > left
    print(f'\n32x45 round with {left} s left -> k={k} (per-world cost '
          f'{45 * SPP:.3f} s round + {r1:.3f} s deep)')
    # Safety multiplier shrinks further
    out13 = admit_round(32, None, 45, SPP, left, Cfg(round_admission=1.3))
    assert out13 is not None and out13[0] < k
    # Shrink keeps m
    out = admit_round(16, 6, 45, SPP, 0.5, cfg, deep_reserve=0.0)
    assert out is not None and out[1] == 6 and out[0] == int(0.5 // (6 * SPP))


def test_k_floor_forbids_narrower_than_completed():
    cfg = Cfg(round_admission=1.0)
    # 32 -> would shrink to 7; with a completed 8-world round the floor is 9
    assert admit_round(32, None, 45, SPP, 3.0, cfg, deep_reserve=1.0) == (7, None)
    assert admit_round(32, None, 45, SPP, 3.0, cfg, deep_reserve=1.0, k_floor=9) is None
    # floor is clamped to [MIN_WORLDS, k]: below MIN_WORLDS it is MIN_WORLDS;
    # at or above k it means "run at full size or skip" (a shrunken k' < k)
    assert admit_round(32, None, 45, SPP, 3.0, cfg, deep_reserve=1.0, k_floor=1) == (7, None)
    assert admit_round(8, None, 45, SPP, 3.0, cfg, deep_reserve=1.0, k_floor=99) is None
    assert admit_round(8, None, 45, SPP, 9.0, cfg, deep_reserve=1.0, k_floor=99) == (8, None)


def test_impossible_round_returns_none():
    cfg = Cfg(round_admission=1.0)
    # even 4 worlds x 45 = 1.03 s does not fit in 0.5 s
    assert admit_round(32, None, 45, SPP, 0.5, cfg, deep_reserve=0.0) is None
    # reserve alone exceeds the time left
    assert admit_round(8, 6, 45, SPP, 1.0, cfg, deep_reserve=5.0) is None
    # no time at all
    assert admit_round(8, 6, 45, SPP, 0.0, cfg) is None
    assert admit_round(8, 6, 45, SPP, -1.0, cfg) is None


def test_arena_turn_walkthrough():
    """7.5 s, 45 allowed, 5.7 ms/pair: rounds 1-2 admitted, round 3 shrunk or
    skipped, and the deep stage is reached with its reserve intact."""
    cfg = Cfg(round_admission=1.0)
    left = 7.5
    plan = []
    last = None   # (k, m) of the last completed round, as the planner tracks it
    for k, m in cfg.widening:
        floor = (last[0] + 1) if (last is not None and last[1] is None
                                  and m is None) else MIN_WORLDS
        dec = admit_round(k, m, 45, SPP, left, cfg, k_floor=floor)
        if dec is None:
            plan.append((k, m, None))
            break
        kk, mm = dec
        m_eff = 45 if mm is None else mm
        cost = kk * m_eff * SPP
        plan.append((k, m, dec, round(cost, 2)))
        left -= cost
        last = dec
    print('\narena walkthrough:', plan, f'left for deep: {left:.2f} s')
    assert plan[0][2] == (8, 6)
    assert plan[1][2] == (8, None)
    # every admitted full-width round is wider than the one before it
    ks = [p[2][0] for p in plan if p[2] is not None and p[1] is None]
    assert ks == sorted(set(ks)), ks
    # whatever ran last, the deep schedule on its worlds still fits
    last_k = next(p[2][0] for p in reversed(plan) if p[2] is not None)
    assert deep_reserve_seconds(cfg, 45, SPP, worlds=last_k) <= left + 1e-9


def test_never_raises_on_garbage():
    cfg = Cfg(round_admission=1.0)
    assert admit_round('a', None, 45, SPP, 5.0, cfg) == ('a', None)
    assert admit_round(8, 6, 0, SPP, 5.0, cfg) == (8, 6)           # nothing to score
    assert admit_round(8, 6, 45, float('nan'), 5.0, cfg) == (8, 6)  # no usable rate
    assert admit_round(8, 6, 45, SPP, float('nan'), cfg) is None    # no usable time
    assert admit_round(8, 6, 45, SPP, 5.0, object()) == (8, 6)      # no knob -> off


def test_pairclock_default_then_measured():
    pc = PairClock()
    assert pc.sec_per_pair(0.0057) == 0.0057
    pc.note(48, 0.24)                    # 5.0 ms/pair
    assert abs(pc.sec_per_pair(0.0057) - 0.005) < 1e-12
    pc.note(360, 2.16)                   # 6.0 ms/pair; pairs-weighted mean
    assert abs(pc.sec_per_pair(0.0057) - 2.40 / 408) < 1e-12
    assert pc.last == (360, 2.16) and pc.rounds == 2
    # ignored measurements leave the clock unchanged
    pc.note(0, 1.0)
    pc.note(10, -1.0)
    pc.note('x', 'y')
    pc.note(10, float('nan'))
    assert pc.rounds == 2 and pc.pairs == 408
