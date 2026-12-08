"""Stockfish-aware round admission (CANDIDATES #10, lane D C1).

The widening schedule ((8, 6), (8, None), (16, None), (32, None)) was fitted to
the C++ kernel at ~0.4 ms per (world, move) pair. With Stockfish as the value
function a pair costs ~5.7 ms (lane D E4), so at the arena's 7.5 s cap the
32-world round never completes, the deep stages (d5/d6/d7 on the leaders) are
reached in 0% of turns, and 10-43% of the pairs scored each turn belong to the
aborted round and are discarded (NOTES section 5: a partial round is never
adopted). This module predicts a round's cost from the pair rate measured
THIS turn and either admits it, shrinks its world count, or skips straight to
the deep stage. Pure functions, no I/O, never raise.

Depth cost model (``depth_cost_multiplier``): bot/sf_search._limit_for maps the
planner depth to a node budget from cfg.sf_nodes = (d<=3, d<=5, d<=6, d>=7),
default (4000, 16000, 32000, 64000). Engine time is linear in nodes at a
constant nps, but only ~65% of the wall per pair is engine (lane D E4: 1.5-2.3
of 5.7 ms is Python: board copy, FEN, cache key, fog terms). So a pair at
depth d costs, relative to a widening pair at depth <= 3,

    mult(d) = OVERHEAD_SHARE + (1 - OVERHEAD_SHARE) * nodes(d) / nodes(<=3)

i.e. 1.0 / 2.95 / 5.55 / 10.75 for d3 / d5 / d6 / d7 with the default table.

Knob: cfg.round_admission is the SAFETY MULTIPLIER on the predicted round cost
(1.0 = trust the prediction, 1.3 = demand a 30% margin); 0 = feature off,
``admit_round`` returns the scheduled round unchanged.
"""
from __future__ import annotations

OVERHEAD_SHARE = 0.35      # Python share of the wall per pair (lane D E4)
MIN_WORLDS = 4             # never shrink a round below this many worlds
DEFAULT_SF_NODES = (4000, 16000, 32000, 64000)


class PairClock:
    """This turn's measured cost per scored (world, move) pair.

    ``note(pairs, seconds)`` is called once per COMPLETED round with the pairs
    it scored and the wall it took. ``sec_per_pair(default)`` returns the
    pairs-weighted running mean over everything noted this turn, or ``default``
    until something was noted.

    Why the running mean and not the last round: the quantity is roughly
    stationary within a turn (same engine, same box load, same node table), so
    pooling rounds lowers the variance; round 1 alone is 48 pairs and its rate
    is noisy (engine warm-up, memo misses). The mean is pairs-weighted so the
    larger later rounds dominate as they arrive. Memo hits (pairs re-scored
    from an earlier round) make later rounds slightly cheaper than predicted,
    which errs on the safe side.
    """

    __slots__ = ('pairs', 'seconds', 'last', 'rounds')

    def __init__(self):
        self.pairs = 0
        self.seconds = 0.0
        self.last = None       # (pairs, seconds) of the most recent note
        self.rounds = 0

    def note(self, pairs: int, seconds: float) -> None:
        try:
            p = int(pairs)
            s = float(seconds)
        except (TypeError, ValueError):
            return
        if p <= 0 or not (s >= 0.0):   # also rejects NaN
            return
        self.pairs += p
        self.seconds += s
        self.last = (p, s)
        self.rounds += 1

    def sec_per_pair(self, default: float) -> float:
        if self.pairs <= 0 or self.seconds <= 0.0:
            return float(default)
        return self.seconds / self.pairs


def depth_cost_multiplier(depth: int, sf_nodes=None) -> float:
    """Wall cost of one pair at ``depth`` relative to a widening pair (d<=3)."""
    table = _nodes_table(sf_nodes)
    d = _as_int(depth, 3)
    if d <= 3:
        n = table[0]
    elif d <= 5:
        n = table[1]
    elif d <= 6:
        n = table[2]
    else:
        n = table[3]
    base = max(1.0, float(table[0]))
    return OVERHEAD_SHARE + (1.0 - OVERHEAD_SHARE) * (float(n) / base)


def deep_reserve_seconds(cfg, n_allowed: int, sec_per_pair: float,
                         worlds: int = 16, stages=None) -> float:
    """Seconds the deep schedule wants after the widening rounds.

    Sum over the (topk, depth) stages of ``stages`` (default cfg.deep_schedule)
    of ``min(topk, n_allowed) * worlds * sec_per_pair * mult(depth)``. The deep
    stages run on the LAST COMPLETED round's world sample, so ``worlds`` should
    be the k of the round being admitted (``admit_round`` does this when it is
    asked to compute the reserve itself). Killer-world augmentation (a few extra
    worlds) is ignored. Returns 0 when cfg.deep_topk == 0 or there are no
    stages.
    """
    try:
        if int(getattr(cfg, 'deep_topk', 1) or 0) <= 0:
            return 0.0
    except (TypeError, ValueError):
        pass
    if stages is None:
        stages = getattr(cfg, 'deep_schedule', ()) or ()
    spp = _as_float(sec_per_pair, 0.0)
    w = max(0, _as_int(worlds, 0))
    n = max(0, _as_int(n_allowed, 0))
    if spp <= 0.0 or w <= 0 or n <= 0:
        return 0.0
    sf_nodes = getattr(cfg, 'sf_nodes', None)
    total = 0.0
    for stage in stages:
        try:
            topk, depth = stage
        except (TypeError, ValueError):
            continue
        tk = min(max(0, _as_int(topk, 0)), n)
        if tk <= 0:
            continue
        total += tk * w * spp * depth_cost_multiplier(depth, sf_nodes)
    return total


def admit_round(k, m, n_allowed, sec_per_pair, seconds_left, cfg,
                deep_reserve=None, k_floor=MIN_WORLDS):
    """Decide whether / how large the scheduled widening round (k, m) runs.

    Returns ``(k, m)`` unchanged when the predicted cost
    ``k * m_eff * sec_per_pair * cfg.round_admission`` fits in
    ``seconds_left - deep_reserve``; otherwise ``(k', m)`` with the LARGEST
    k' in [MIN_WORLDS, k) that fits; ``None`` when even MIN_WORLDS does not
    fit, meaning: skip the remaining rounds and go to the deep stage now.
    ``m is None`` means every allowed move (m_eff = n_allowed).

    ``deep_reserve``: seconds to keep for the deep schedule. Pass a float to
    fix it, or ``None`` to have it computed per candidate k' via
    ``deep_reserve_seconds(cfg, n_allowed, sec_per_pair, worlds=k')`` (the
    deep stage runs on the admitted round's worlds, so the reserve shrinks
    with k'; this keeps the shrink self-consistent).

    ``k_floor``: the smallest k' a SHRUNKEN round may have (default
    MIN_WORLDS). A round that re-scores the same candidate set on fewer worlds
    than an already completed round adds nothing but a fresh sample (lane D
    E3: that is what flips decisions), and the deep stage would then run on
    the narrower sample. The integrator passes ``last_k + 1`` when the
    previous completed round was full-width too (m None -> None); the floor
    never rises above k itself and never drops below MIN_WORLDS.

    Feature off (cfg.round_admission <= 0) or unusable inputs (no rate yet,
    m_eff == 0): returns ``(k, m)``. Never raises.
    """
    try:
        safety = _as_float(getattr(cfg, 'round_admission', 0.0), 0.0)
        if safety <= 0.0:
            return (k, m)
        k0 = _as_int(k, 0)
        n = max(0, _as_int(n_allowed, 0))
        m_eff = n if (m is None or _as_int(m, 0) >= n) else _as_int(m, 0)
        spp = _as_float(sec_per_pair, 0.0)
        left = _as_float(seconds_left, 0.0)
        if k0 <= 0 or m_eff <= 0 or spp <= 0.0:
            return (k, m)
        if left <= 0.0:
            return None

        def reserve(kk):
            if deep_reserve is None:
                return deep_reserve_seconds(cfg, n, spp, worlds=kk)
            return max(0.0, _as_float(deep_reserve, 0.0))

        per_world = m_eff * spp * safety        # round cost per world

        def fits(kk):
            return kk * per_world + reserve(kk) <= left

        if fits(k0):
            return (k, m)
        # Largest k' < k0 that fits. Both terms are linear in k' when the
        # reserve is computed (reserve = k' * r1), so solve directly, then
        # verify (guards the fixed-reserve case and float rounding).
        if deep_reserve is None:
            r1 = reserve(1)
            denom = per_world + r1
        else:
            r1 = 0.0
            denom = per_world
        avail = left - (reserve(1) if deep_reserve is not None else 0.0)
        kk = int(avail // denom) if denom > 0.0 else 0
        floor = max(MIN_WORLDS, min(_as_int(k_floor, MIN_WORLDS), k0))
        kk = min(kk, k0 - 1)
        while kk >= floor and not fits(kk):
            kk -= 1
        if kk < floor:
            return None
        return (kk, m)
    except Exception:
        return (k, m)


# --- helpers -----------------------------------------------------------------

def _nodes_table(sf_nodes):
    try:
        table = tuple(float(x) for x in sf_nodes)
        if len(table) >= 4 and all(x > 0 for x in table):
            return table
    except (TypeError, ValueError):
        pass
    return DEFAULT_SF_NODES


def _as_int(x, default):
    try:
        v = int(x)
    except (TypeError, ValueError, OverflowError):
        return default
    return v


def _as_float(x, default):
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError):
        return default
    if v != v or v in (float('inf'), float('-inf')):   # NaN / inf
        return default
    return v
