#!/usr/bin/env python3
"""Offline cut-rule evaluation on a cut log (tracker/enum_cutlog.py).

For each logged cut (N children, keep K = cap) and a rule, the probability the
TRUE board survives:
  topk(score)            : 1 if fewer than K children score above it
  v17                    : top 0.85K by prior, then 0.15K uniform from the rest
  fc(score, T, floor)    : Fearnhead-Clifford optimal resampling of
                           p = (1-floor)*softmax(score/T) + floor/N with K kept:
                           keep prob min(1, p/c), c solves sum min(1, p_i/c) = K
                           (population estimated from the 20k-child sample)
score = prior + lam * path_weight. Reports the mean miss probability (lower is
better) overall and on the cuts v17 loses.
    python tracker/enum_cutrules.py data/enum/cutlog1.npz
"""
import json, sys
import numpy as np


def load(p):
    z = np.load(p, allow_pickle=False)
    return json.loads(str(z['meta'])), z['truth'].astype(np.float64), z['sample'].astype(np.float64)


def rule_topk(st, ss, n, k):
    above = (ss > st).mean() * n
    return 1.0 if above < k else 0.0


def rule_v17(pt, ps, n, k):
    top = 0.85 * k
    above = (ps > pt).mean() * n
    if above < top:
        return 1.0
    return min(1.0, (k - top) / max(n - top, 1))


def rule_fc(st, ss, n, k, T, floor):
    x = ss / T
    m = max(x.max(), st / T)
    e = np.exp(x - m); et = np.exp(st / T - m)
    z = e.mean() * n                      # population normaliser estimate
    p = (1 - floor) * e / z + floor / n   # per-sample-child prob (population scale)
    pt = (1 - floor) * et / z + floor / n
    scale = n / len(ss)
    lo, hi = 1e-30, 1.0
    for _ in range(80):                   # find c: scale * sum min(1, p/c) = k
        c = np.sqrt(lo * hi)
        if scale * np.minimum(1.0, p / c).sum() > k: lo = c
        else: hi = c
    return min(1.0, pt / hi)


def main():
    meta, truth, sample = load(sys.argv[1])
    n = np.array([m['n'] for m in meta], float); k = np.array([m['cut'] for m in meta], float)
    lost_v17 = np.array([rule_v17(truth[i, 0], sample[i, :, 0], n[i], k[i]) < 1 for i in range(len(meta))])
    print(f'{len(meta)} cuts; v17 rule loses the truth with prob>0 on {lost_v17.sum()}')
    rows = []
    def ev(name, f):
        keep = np.array([f(i) for i in range(len(meta))])
        rows.append((1 - keep.mean(), name, 1 - keep[lost_v17].mean() if lost_v17.any() else np.nan))
    ev('v17 (top .85 prior + uniform)', lambda i: rule_v17(truth[i, 0], sample[i, :, 0], n[i], k[i]))
    for lam in (0, 0.25, 0.5, 1, 2):
        sc = lambda i, lam=lam: (truth[i, 0] + lam * truth[i, 1], sample[i, :, 0] + lam * sample[i, :, 1])
        ev(f'topk  prior+{lam}w', lambda i, sc=sc: rule_topk(*sc(i), n[i], k[i]))
        for T in (1, 2, 4, 8):
            for fl in (0.0, 0.05, 0.15, 0.3):
                ev(f'fc    prior+{lam}w T={T} floor={fl}', lambda i, sc=sc, T=T, fl=fl: rule_fc(*sc(i), n[i], k[i], T, fl))
    rows.sort()
    print(f"{'miss prob':>9}  {'on v17-lost':>11}  rule")
    for miss, name, ml in rows[:25]:
        print(f'{miss:9.4f}  {ml:11.4f}  {name}')
    v = [r for r in rows if r[1].startswith('v17')][0]
    print(f'{v[0]:9.4f}  {v[2]:11.4f}  {v[1]}  <- current')


if __name__ == '__main__':
    main()
