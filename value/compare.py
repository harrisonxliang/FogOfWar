"""Compare the value network with the baselines on identical held-out positions.

    .venv/bin/python -m value.compare --run checkpoints/value_v0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from value.train import metrics

ROOT = Path(__file__).resolve().parent.parent


def logloss_rows(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-7, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=str(ROOT / 'checkpoints/value_v0'))
    args = ap.parse_args()
    run = Path(args.run)
    tp = np.load(run / 'test_preds.npz')
    bl = np.load(run / 'baselines.npz')
    rows, y = bl['rows'], bl['y']
    assert (tp['y'][rows] == y).all(), 'row alignment broken'
    preds = {'material + gap': bl['p_material'], 'v14 judge: Stockfish avg over 8 belief boards + gap': bl['p_sf_pimc'],
             'value net (gap input)': tp['p_gap'][rows], 'value net (gap set to 0)': tp['p_zero'][rows],
             'ORACLE: Stockfish on true board + gap': bl['p_sf_true']}
    t = tp['t'][rows]
    game = tp['game'][rows]
    print(f'{len(rows)} positions from {len(np.unique(game))} held-out-team games\n')
    for lab, sel in (('all', np.ones(len(y), bool)), ('frames 16-39', t < 40), ('frames 40-79', (t >= 40) & (t < 80)), ('frames 80+', t >= 80)):
        print(f'{lab} (n={sel.sum()}):')
        for name, p in preds.items():
            m = metrics(p[sel], y[sel])
            print(f"   {name:52s} logloss {m['logloss']:.4f}  acc {m['acc']:.3f}  brier {m['brier_score']:.4f}")
    # game-clustered bootstrap of the logloss difference: value net vs v14's judge
    rng = np.random.default_rng(0)
    ug = np.unique(game)
    d = logloss_rows(preds['value net (gap input)'], y) - logloss_rows(preds['v14 judge: Stockfish avg over 8 belief boards + gap'], y)
    d0 = logloss_rows(preds['value net (gap set to 0)'], y) - logloss_rows(preds['v14 judge: Stockfish avg over 8 belief boards + gap'], y)
    by = {g: np.flatnonzero(game == g) for g in ug}
    for lab, dd in (('gap input', d), ('gap 0', d0)):
        bs = []
        for _ in range(3000):
            pick = np.concatenate([by[g] for g in rng.choice(ug, len(ug))])
            bs.append(dd[pick].mean())
        print(f'\nvalue net ({lab}) minus v14 judge, logloss: {dd.mean():+.4f}  95% CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]  (negative = value net better)')


if __name__ == '__main__':
    main()
