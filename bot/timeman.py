"""Time manager profiles (CANDIDATES #11; lanes D C2 and E E2).

``budget_for(remaining, increment, ply, profile, move_cap)`` returns the
seconds the planner may spend on this move BEFORE entry.py's deductions
(tracker and scoring time, the opening cap for our first five moves, the
0.5 * remaining guard). ``ply`` is the number of plies already played,
``2 * our_move_count + (0 if white else 1)``.

Profiles
  'v16'     the shipped rule, bit-identical to bot/entry.py budget_for:
            max(0.1, min(remaining/16 + 0.8*inc, remaining/4, move_cap)).
            Lane D E1: 39% of moves at the 7.5 s cap, 55-68 s unused at the
            end, 48 s per game above a 20 s reserve.
  'front'   lane D C2, the reserve-based front-loaded rule from its E2
            simulation on 97 arena games:
            min((remaining - 20)/12 + 0.8*inc, remaining/4, cap) with
            cap = 11 s while remaining > 80 and 10 <= ply < 60, else move_cap.
            (The ply >= 10 condition is this module's choice: lane D states
            the +3 s is for plies 10-29 where games are decided; plies < 10
            are covered by entry.py's opening cap anyway.) Simulated at full
            spend it gives 10.4 / 9.1 s at plies 10-29 and ends SAFER than
            v16 (p10 final clock 28 s vs 19 s): the (remaining - 20) term
            tapers the spend toward a ~25 s floor.
  'endgame' lane E E2, matching the 1900+ clock curve (116/87/68/53 s left at
            plies 40/60/80/100 vs our 100/61/38/24):
            min(remaining/div + 0.8*inc, remaining/4, cap) with cap = 6.0 s
            while ply < 20 then 4.5 s, div = 20 before ply 40 then 24.
            Simulated at full spend on 180+2 (our moves on even plies):
            115 / 90 / 65 / 46 s at plies 40 / 60 / 80 / 100. The 0.8*inc
            term is kept (the lane's simulation numbers reproduce only with
            it; it is what makes the late budgets exceed the increment).

Unknown profile -> 'v16'. The result is clamped to [0.1, remaining/4] and
never raises (bad inputs are coerced; non-finite -> 0.1).
"""
from __future__ import annotations

MOVE_CAP = 7.5
PROFILES = ('v16', 'front', 'endgame')

# 'front' (lane D C2 / E2 row 2)
FRONT_RESERVE = 20.0
FRONT_DIV = 12.0
FRONT_CAP = 11.0
FRONT_CAP_MIN_REMAINING = 80.0
FRONT_CAP_PLY_LO = 10
FRONT_CAP_PLY_HI = 60       # exclusive

# 'endgame' (lane E E2)
END_CAP_EARLY = 6.0
END_CAP_LATE = 4.5
END_CAP_SWITCH_PLY = 20
END_DIV_EARLY = 20.0
END_DIV_LATE = 24.0
END_DIV_SWITCH_PLY = 40


def budget_for(remaining, increment, ply=0, profile='v16',
               move_cap=MOVE_CAP) -> float:
    try:
        rem = _finite(remaining, 0.0)
        inc = max(0.0, _finite(increment, 0.0))
        p = _as_int(ply, 0)
        cap = _finite(move_cap, MOVE_CAP)
        if cap <= 0.0:
            cap = MOVE_CAP
        prof = profile if profile in PROFILES else 'v16'

        if prof == 'front':
            raw = (rem - FRONT_RESERVE) / FRONT_DIV + 0.8 * inc
            if rem > FRONT_CAP_MIN_REMAINING and FRONT_CAP_PLY_LO <= p < FRONT_CAP_PLY_HI:
                c = max(cap, FRONT_CAP)
            else:
                c = cap
            val = max(0.1, min(raw, rem / 4.0, c))
        elif prof == 'endgame':
            c = min(cap, END_CAP_EARLY if p < END_CAP_SWITCH_PLY else END_CAP_LATE)
            div = END_DIV_EARLY if p < END_DIV_SWITCH_PLY else END_DIV_LATE
            val = max(0.1, min(rem / div + 0.8 * inc, rem / 4.0, c))
        else:
            # 'v16': the exact expression of bot/entry.py budget_for.
            val = max(0.1, min(rem / 16.0 + 0.8 * inc, rem / 4.0, cap))

        # Contract: never below 0.1, never above remaining/4 (when that is
        # itself >= 0.1; a clock under 0.4 s cannot honour both, 0.1 wins).
        upper = rem / 4.0
        if upper >= 0.1:
            val = min(val, upper)
        return max(0.1, float(val))
    except Exception:
        return 0.1


def simulate_game(profile, base=180.0, increment=2.0, own_moves=100,
                  white=True, overhead=0.0, move_cap=MOVE_CAP):
    """Clock trajectory when EVERY move spends its full budget (+ overhead).

    Returns (clock_after_each_move: list[float], budgets: list[float]) indexed
    by our move number; ``ply`` for move i is ``2*i + (0 if white else 1)``.
    The increment is credited after the move (arena rule: remaining + inc).
    """
    rem = float(base)
    clocks, budgets = [], []
    for i in range(int(own_moves)):
        ply = 2 * i + (0 if white else 1)
        b = budget_for(rem, increment, ply, profile, move_cap)
        budgets.append(b)
        rem = rem - b - overhead + increment
        clocks.append(rem)
    return clocks, budgets


def _finite(x, default):
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError):
        return default
    if v != v or v in (float('inf'), float('-inf')):
        return default
    return v


def _as_int(x, default):
    try:
        return int(x)
    except (TypeError, ValueError, OverflowError):
        return default
