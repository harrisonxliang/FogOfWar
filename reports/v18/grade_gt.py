"""Grade stage 1 (sweep_gt.jsonl) against v14 on the same positions.

Baseline per position = mean of v14's two replay runs (reports/v17/sweep_v17.jsonl),
which halves v14's run-to-run noise; v14's arena move is shown too. Paired bootstrap
CIs over positions. Predictions P1-P4 are in sweep_gt.py.
"""
import json
import sys

import numpy as np

R = '/home/mrpotato/classes/6.7980/FogOfWar'
z = np.load(R + '/data/rank_v14.npz')
nm = z['n_moves']; off = np.concatenate([[0], np.cumsum(nm)])
idx = {(str(g), int(p)): i for i, (g, p) in enumerate(zip(z['game'], z['ply']))}
SF = [z['sf'][off[i]:off[i + 1]] for i in range(len(nm))]
MV = [list(z['moves'][off[i]:off[i + 1]]) for i in range(len(nm))]
NET = [np.asarray(r['true']) for r in json.load(open(R + '/data/danger_test.json'))]

gt = {(r['game'], r['ply']): r for r in map(json.loads, open(sys.argv[1] if len(sys.argv) > 1 else 'sweep_gt.jsonl'))}
v17 = {(r['game'], r['ply']): r for r in map(json.loads, open(R + '/reports/v17/sweep_v17.jsonl'))}


def st(i, u):
    if u not in MV[i]:
        return None
    j = MV[i].index(u)
    reg = float(min(3000, max(0, SF[i].max() - SF[i][j])))
    return np.array([reg, reg >= 300, NET[i][j] <= -2 and NET[i].max() > -2], float)


keys = [k for k in gt if k in idx and k in v17]
ARMS = ['gt', 'pimc', 'screen', 'arena', 'v14', 'v14_2']
S = {}
for k in keys:
    i = idx[k]
    row = dict(gt[k]); row['arena'] = gt[k]['played']; row['v14'] = v17[k]['v14']; row['v14_2'] = v17[k]['v14_2']
    s = {a: st(i, row[a]) for a in ARMS}
    if all(v is not None for v in s.values()):
        S[k] = s
ks = sorted(S)
print(f'{len(ks)} positions graded')
base = np.array([(S[k]['v14'] + S[k]['v14_2']) / 2 for k in ks])
rng = np.random.default_rng(0); B = rng.integers(0, len(ks), (4000, len(ks)))
print(f"{'arm':8s} {'regret':>7s} {'blunder':>8s} {'avoid.':>7s}   avoidable vs v14 [95% CI]   blunder vs v14 [95% CI]   regret vs v14 [95% CI]")
print(f"{'v14 avg':8s} {base[:, 0].mean():5.0f}cp {base[:, 1].mean():8.1%} {base[:, 2].mean():7.1%}")
for a in ARMS:
    x = np.array([S[k][a] for k in ks]); d = x - base
    ci = lambda c, m=1: (np.percentile(d[:, c][B].mean(1) * m, 2.5), np.percentile(d[:, c][B].mean(1) * m, 97.5))
    a2, b2, r2 = ci(2, 100), ci(1, 100), ci(0)
    print(f'{a:8s} {x[:, 0].mean():5.0f}cp {x[:, 1].mean():8.1%} {x[:, 2].mean():7.1%}   '
          f'{d[:, 2].mean() * 100:+5.1f} [{a2[0]:+.1f}, {a2[1]:+.1f}]        {d[:, 1].mean() * 100:+5.1f} [{b2[0]:+.1f}, {b2[1]:+.1f}]      '
          f'{d[:, 0].mean():+4.0f} [{r2[0]:+.0f}, {r2[1]:+.0f}]')
g = np.array([S[k]['gt'] for k in ks]); p = np.array([S[k]['pimc'] for k in ks]); d = g - p
print(f"\ngt vs pimc (same tree): moves differ in {np.mean([gt[k]['gt'] != gt[k]['pimc'] for k in ks]):.0%}; "
      f"avoidable {d[:, 2].mean() * 100:+.1f} [{np.percentile(d[:, 2][B].mean(1) * 100, 2.5):+.1f}, {np.percentile(d[:, 2][B].mean(1) * 100, 97.5):+.1f}], "
      f"regret {d[:, 0].mean():+.0f}cp")
print(f"shortlist contains the v14-run move: {np.mean([v17[k]['v14'] in gt[k]['shortlist'] for k in ks]):.0%}; "
      f"contains Stockfish's best move: {np.mean([MV[idx[k]][int(np.argmax(SF[idx[k]]))] in gt[k]['shortlist'] for k in ks]):.0%}")
print(f"seconds per decision: median {np.median([gt[k]['secs'] for k in ks]):.0f}, mean {np.mean([gt[k]['secs'] for k in ks]):.0f}")
