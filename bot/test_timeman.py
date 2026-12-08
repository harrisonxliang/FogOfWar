#!/usr/bin/env python3
"""Unit tests for bot/timeman.py (CANDIDATES #11).

    .venv/Scripts/python -m pytest bot/test_timeman.py -q -s
"""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bot import entry  # noqa: E402
from bot.timeman import MOVE_CAP, PROFILES, budget_for, simulate_game  # noqa: E402


def test_v16_bit_identical_to_entry_budget_for():
    assert MOVE_CAP == entry.MOVE_CAP
    rems = [0.0, 0.05, 0.3, 1.0, 3.7, 10.0, 19.99, 20.0, 45.0, 60.0, 79.9,
            80.0, 100.0, 120.0, 150.0, 180.0, 300.0, 1234.5]
    incs = [0.0, 0.5, 1.0, 2.0, 3.0, 10.0]
    n = 0
    for rem in rems:
        for inc in incs:
            for ply in (0, 1, 10, 29, 30, 59, 60, 100):
                a = entry.budget_for(rem, inc)
                b = budget_for(rem, inc, ply, 'v16')
                assert a == b, (rem, inc, ply, a, b)
                # unknown profile falls back to v16
                assert budget_for(rem, inc, ply, 'nonsense') == a
                assert budget_for(rem, inc, ply, None) == a
                n += 1
    print(f'\nv16 bit-identical on {n} (remaining, increment, ply) points')


def test_bounds_and_robustness():
    for prof in PROFILES:
        for rem in (0.0, 0.1, 0.39, 0.4, 1.0, 5.0, 25.0, 100.0, 180.0):
            for ply in (0, 15, 45, 99):
                b = budget_for(rem, 2.0, ply, prof)
                assert b >= 0.1
                assert b <= max(0.1, rem / 4.0) + 1e-12, (prof, rem, ply, b)
        # garbage never raises
        assert budget_for(float('nan'), 2.0, 0, prof) == 0.1
        assert budget_for('x', None, 'y', prof) == 0.1
        assert budget_for(180.0, -5.0, 0, prof) >= 0.1
        assert budget_for(180.0, 2.0, 0, prof, move_cap=0) >= 0.1


def test_front_profile_shape():
    # +3 s at plies 10-29 while the clock is healthy; 7.5 cap elsewhere
    assert budget_for(150.0, 2.0, 12, 'front') == 11.0
    assert budget_for(150.0, 2.0, 28, 'front') == 11.0
    assert budget_for(150.0, 2.0, 59, 'front') == 11.0   # lane D: ply < 60
    assert budget_for(150.0, 2.0, 60, 'front') == 7.5
    assert budget_for(150.0, 2.0, 4, 'front') == 7.5     # opening: no 11 s cap
    assert budget_for(80.0, 2.0, 12, 'front') <= 7.5     # needs remaining > 80
    # reserve term: at 20 s left only the increment share is spent
    assert abs(budget_for(20.0, 2.0, 70, 'front') - 1.6) < 1e-12


def test_endgame_profile_shape():
    assert budget_for(180.0, 2.0, 0, 'endgame') == 6.0
    assert budget_for(180.0, 2.0, 19, 'endgame') == 6.0
    assert budget_for(180.0, 2.0, 20, 'endgame') == 4.5
    # divisor 20 before ply 40, 24 after (binds once remaining/div + 1.6 < 4.5)
    assert abs(budget_for(50.0, 2.0, 38, 'endgame') - (50.0 / 20 + 1.6)) < 1e-12
    assert abs(budget_for(50.0, 2.0, 40, 'endgame') - (50.0 / 24 + 1.6)) < 1e-12
    # a 20 s move_cap never lifts the profile's own caps
    assert budget_for(180.0, 2.0, 0, 'endgame', move_cap=20.0) == 6.0


def _report(profile, clocks, budgets, white):
    def at_ply(p):
        i = (p - (0 if white else 1)) // 2
        return budgets[i], clocks[i]
    cells = []
    for p in (10, 30, 60, 100):
        if (p - (0 if white else 1)) % 2 == 0:
            b, c = at_ply(p)
        else:
            b, c = at_ply(p - 1)
        cells.append(f'ply {p}: budget {b:5.2f} s, clock after {c:6.1f} s')
    print(f'\n[{profile:>7}] ' + ' | '.join(cells) +
          f' | terminal {clocks[-1]:.1f} s | min {min(clocks):.1f} s')


def test_full_spend_180_plus_2_never_forfeits():
    """100 own moves, every move spends its whole budget: the clock must stay
    positive and end with a reserve. Lane D's 0.15 s per-move overhead is
    also simulated (the tracker/scoring deductions in entry.py are INSIDE
    the budget, so 0.15 s is the only extra)."""
    terminal = {}
    for prof in PROFILES:
        for white in (True, False):
            clocks, budgets = simulate_game(prof, 180.0, 2.0, 100, white=white)
            assert min(clocks) > 0.0, (prof, white, min(clocks))
            if white:
                _report(prof, clocks, budgets, white)
                terminal[prof] = clocks[-1]
            clocks_oh, _ = simulate_game(prof, 180.0, 2.0, 100, white=white,
                                         overhead=0.15)
            assert min(clocks_oh) > 0.0, (prof, white, 'with overhead')
    # terminal reserves after 100 own moves (ply 200, full spend, no
    # overhead): the shipped rule keeps ~8 s; front tapers toward its 20 s
    # reserve + increment share (~25 s); endgame ~14 s (its cap is the
    # increment-plus term by then).
    assert terminal['v16'] > 5.0
    assert terminal['front'] > 20.0
    assert terminal['endgame'] > 10.0
    # endgame: lane E's simulated 115 / 90 / 65 / 46 at plies 40 / 60 / 80 / 100
    clocks, _ = simulate_game('endgame', 180.0, 2.0, 100, white=True)
    for ply, want in ((40, 115.0), (60, 90.0), (80, 65.0), (100, 46.0)):
        got = clocks[ply // 2 - 1]
        assert abs(got - want) < 3.0, (ply, got, want)
