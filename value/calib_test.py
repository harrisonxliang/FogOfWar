"""How much of the belief-limited gap is fixable calibration error vs irreducible uncertainty?

Uses data/danger_test.json (value/danger_test.py): per legal move, the predicted
opponent capture gain averaged over sampled boards, and the true gain on the real
board. Captured material is known exactly (in FoW a capture target is always visible).

  1. reliability: predicted vs true opponent gain, by predicted bucket
  2. recalibration (2-fold, by game): isotonic map predicted -> true gain, and a
     fitted weight alpha in score = captured - alpha * predicted gain; rerun the
     rule. The blunder reduction is the fixable part.
  3. blunders by how uncertain the position is (size of the tracker's consistent set)

    .venv/bin/python -m value.calib_test
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def pav(x, y):
    """Isotonic (non-decreasing) regression of y on x; returns a predict function."""
    o = np.argsort(x)
    xs, ys = x[o], y[o].astype(float)
    vals, wts, xr = [], [], []
    for xi, yi in zip(xs, ys):
        vals.append(yi); wts.append(1.0); xr.append(xi)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
            w = wts[-2] + wts[-1]
            vals[-2:], wts[-2:], xr[-2:] = [v], [w], [xr[-1]]
    xr, vals = np.array(xr), np.array(vals)
    return lambda q: vals[np.clip(np.searchsorted(xr, q, side='left'), 0, len(vals) - 1)]


def main():
    z = np.load(ROOT / 'data/rank_v14.npz')
    nm = z['n_moves']
    off = np.concatenate([[0], np.cumsum(nm)])
    sf = [z['sf'][off[i]:off[i + 1]] for i in range(len(nm))]
    R = json.load(open(ROOT / 'data/danger_test.json'))
    pos = {(r['game'], r['ply']): r for r in map(json.loads, open(ROOT / 'reports/v14_security/sweep_v14.jsonl'))}
    S = np.array([pos[(r['game'], r['ply'])]['S'] for r in R])
    tg = [np.asarray(r['true_opp_gain']) for r in R]
    cap = [np.asarray(r['true']) + g for r, g in zip(R, tg)]          # captured material (known)
    fold = np.array([zlib.crc32(r['game'].encode()) % 2 for r in R])

    def blunder(choice):
        return float(np.mean([sf[i].max() - sf[i][c] >= 300 for i, c in enumerate(choice)]))

    ch_oracle = [int(np.argmax(c - g)) for c, g in zip(cap, tg)]
    print(f'{len(R)} positions; reference (true board): {blunder(ch_oracle):.1%} blunders\n')
    for name in ('belief16', 'uniform200', 'belief200'):
        pg = [c - np.asarray(r[name]) for c, r in zip(cap, R)]          # predicted opponent gain
        P, T = np.concatenate(pg), np.concatenate(tg)
        print(f'== {name}')
        print('   predicted gain bucket   n moves   mean predicted   mean true   share truly losing >=2')
        for lo, hi in ((0, 0.05), (0.05, 0.5), (0.5, 1.5), (1.5, 3), (3, 6), (6, 99)):
            m = (P >= lo) & (P < hi)
            if m.sum():
                print(f'   [{lo:4.2f}, {hi:5.2f})        {m.sum():7d}   {P[m].mean():12.2f}   {T[m].mean():9.2f}   {np.mean(T[m] >= 2):10.1%}')
        r2 = 1 - ((T - P) ** 2).mean() / T.var()
        print(f'   R^2 of predicted vs true gain: {r2:.3f};  corr {np.corrcoef(P, T)[0, 1]:.3f}')
        raw = [int(np.argmax(c - p)) for c, p in zip(cap, pg)]
        # cross-fitted recalibration
        iso, alp = [None] * len(R), [None] * len(R)
        for f in (0, 1):
            tr, te = fold != f, fold == f
            Pt = np.concatenate([pg[i] for i in np.flatnonzero(tr)]); Tt = np.concatenate([tg[i] for i in np.flatnonzero(tr)])
            fmap = pav(Pt, Tt)
            best = min(np.arange(0.25, 3.01, 0.25), key=lambda a: blunder_sub([int(np.argmax(cap[i] - a * pg[i])) for i in np.flatnonzero(tr)], [sf[i] for i in np.flatnonzero(tr)]))
            for i in np.flatnonzero(te):
                iso[i] = int(np.argmax(cap[i] - fmap(pg[i])))
                alp[i] = int(np.argmax(cap[i] - best * pg[i]))
            print(f'   fold {f}: fitted alpha {best:.2f}')
        print(f'   blunders: raw {blunder(raw):.1%}   isotonic-recalibrated {blunder(iso):.1%}   alpha-reweighted {blunder(alp):.1%}')
        for lab, m in (('S = 1 (board fully known)', S <= 1), ('S 2-100', (S > 1) & (S <= 100)), ('S 101-10k', (S > 100) & (S <= 10000)), ('S > 10k', S > 10000)):
            idx = np.flatnonzero(m)
            if len(idx):
                b = np.mean([sf[i].max() - sf[i][raw[i]] >= 300 for i in idx]); bo = np.mean([sf[i].max() - sf[i][ch_oracle[i]] >= 300 for i in idx])
                print(f'   {lab:26s} n={len(idx):3d}  rule {b:5.1%}  reference {bo:5.1%}  gap {b - bo:+.1%}')
        print()


def blunder_sub(choice, sfs):
    return float(np.mean([s.max() - s[c] >= 300 for c, s in zip(choice, sfs)]))


if __name__ == '__main__':
    main()
