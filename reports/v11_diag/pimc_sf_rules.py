"""Grade the pre-registered decision rules R1-R4 on pimc_sf.jsonl against the Stockfish
judge (sfjudge_v11.jsonl), next to the existing v11 arms on the same positions.
Paired bootstrap CIs (positions resampled) vs 'v11 code offline (x1)'.

    cd reports/v11_diag && ../../.venv/bin/python pimc_sf_rules.py [pimc_sf.jsonl ...]

The last block ("positions still in play") was added AFTER seeing interim data, not
pre-registered: it restricts to positions whose judge-best value is within +-500 cp, because
in decided positions the 300 cp rule counts lost-vs-mated and winning-vs-mating as blunders.
"""
import json
import sys

import numpy as np

E = {(r['game'], r['ply']): r for r in map(json.loads, open('evalpos_v11_sub.jsonl'))}
SJ = {(r['game'], r['ply']): r['SJ'] for r in map(json.loads, open('sfjudge_v11.jsonl'))}
V = {(r['game'], r['ply']): r for r in map(json.loads, open('sweep_v11code.jsonl'))}
TO = {(r['game'], r['ply']): r for r in map(json.loads, open('sweep_truthonly.jsonl'))}
OR = {(r['game'], r['ply']): r for r in map(json.loads, open('sweep_oracle.jsonl'))}
P = {(r['game'], r['ply']): r for f in (sys.argv[1:] or ['pimc_sf.jsonl']) for r in map(json.loads, open(f))}
WIN = 100_000


def sreg(k, u):
    """Judge regret (cp, capped 3000) of move u at position k; None if ungradable."""
    J = [x for x in SJ[k] if x is not None]
    if u not in E[k]['legal'] or not J:
        return None
    v = SJ[k][E[k]['legal'].index(u)]
    return None if v is None else min(max(J) - v, 3000)


def matrix(r, clip):
    M = np.array([[np.nan if v is None else v for v in row] for row in r['M']], float)
    t = np.array([np.nan if v is None else v for v in r['T']], float)
    if clip:
        M = np.clip(M, -3000, 3000)
        t = np.clip(t, -3000, 3000)
    allnan = np.isnan(M).all(axis=1)
    mu = np.nanmean(np.where(allnan[:, None], 0.0, M), axis=1, keepdims=True)
    M = np.where(np.isnan(M), mu, M)
    t = np.where(np.isnan(t), mu[:, 0], t)
    return M, t, allnan, np.asarray(r['w'], float)


def pick(r, scores, allnan):
    s = np.where(allnan, -1e18, scores)
    return r['moves'][int(np.argmax(s))]


def r1(r):
    M, t, bad, w = matrix(r, clip=False)
    return pick(r, M @ w, bad)


def r2(r):
    M, t, bad, w = matrix(r, clip=True)
    return pick(r, M @ w, bad)


def r3(r):
    M, t, bad, w = matrix(r, clip=True)
    return pick(r, 0.75 * (M @ w) + 0.25 * t, bad)


def r4(r):
    M, t, bad, w = matrix(r, clip=True)
    return pick(r, t, np.zeros_like(bad))


ARMS = {
    'v11 planner, fog (x1)': lambda k: V[k]['x1'],
    'v11 planner, other seed': lambda k: V[k]['x1s2'],
    'v11 planner, truth guaranteed': lambda k: OR[k]['cover'],
    'v11 planner, truth weight >=25%': lambda k: OR[k]['oracle25'],
    'v11 planner, TRUE board only': lambda k: TO[k]['truth_only'],
    'R1 plain-SF mean, king +-100000': lambda k: r1(P[k]),
    'R2 plain-SF mean, clipped +-3000': lambda k: r2(P[k]),
    'R3 R2 + 25% on the true board': lambda k: r3(P[k]),
    'R4 plain SF, TRUE board only': lambda k: r4(P[k]),
}

K = [k for k in P if k in V and k in TO and k in OR and k in SJ]
K = [k for k in K if all(sreg(k, f(k)) is not None for f in ARMS.values())]
rng = np.random.default_rng(0)
B = rng.integers(0, len(K), (4000, len(K)))


def ci(d):
    m = d[B].mean(1)
    return f'{d.mean():+5.1%} [{np.percentile(m, 2.5):+.1%}, {np.percentile(m, 97.5):+.1%}]'


def best(k):
    return max(x for x in SJ[k] if x is not None)


BLOCKS = [(lambda k, lo=lo, hi=hi: lo <= k[1] < hi, lab) for lo, hi, lab in
          ((16, 40, 'moves 8-20'), (40, 70, 'moves 20-35'), (70, 999, 'moves 35+'))]
BLOCKS += [(lambda k: True, 'all'), (lambda k: abs(best(k)) < 500, 'positions still in play (post hoc)')]
for keep, lab in BLOCKS:
    ks = [i for i, k in enumerate(K) if keep(k)]
    if not ks:
        continue
    reg = {a: np.array([sreg(K[i], f(K[i])) for i in ks], float) for a, f in ARMS.items()}
    base = (reg['v11 planner, fog (x1)'] >= 300).astype(float)
    print(f'\n{lab}  n={len(ks)}')
    for a, x in reg.items():
        bl = (x >= 300).astype(float)
        d = bl - base
        if lab == 'all':  # shared resamples, same as ci()
            m = d[B].mean(1)
            c = f'{d.mean():+5.1%} [{np.percentile(m, 2.5):+.1%}, {np.percentile(m, 97.5):+.1%}]'
        else:
            bb = rng.integers(0, len(ks), (3000, len(ks))); m = d[bb].mean(1)
            c = f'{d.mean():+5.1%} [{np.percentile(m, 2.5):+.1%}, {np.percentile(m, 97.5):+.1%}]'
        print(f'  {a:36s} blunders {bl.mean():5.1%}  regret {x.mean():4.0f}   vs v11 planner {c}')

rows = [P[k] for k in K]
print(f'\ntrue board among the 48 sampled boards: {np.mean([r["truth_in_sample"] for r in rows]):.0%}')
nan = np.mean([np.mean([v is None for row in r['M'] for v in row]) for r in rows])
win = np.mean([np.mean([v is not None and abs(v) >= WIN for row in r['M'] for v in row]) for r in rows])
print(f'cells NaN (illegal/invalid): {nan:.1%};  cells with immediate king capture either way: {win:.1%}')
same12 = np.mean([r1(r) == r2(r) for r in rows])
print(f'R1 and R2 pick the same move in {same12:.0%} of positions')
