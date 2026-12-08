"""Grade sweep_v15.jsonl with the benchmark's Stockfish scores (data/rank_v14.npz)
and true-board nets (data/danger_test.json). Paired bootstrap vs the v14 arm."""
import json
import sys

import numpy as np

R = '/home/mrpotato/classes/6.7980/FogOfWar'
z = np.load(R + '/data/rank_v14.npz')
nm = z['n_moves']; off = np.concatenate([[0], np.cumsum(nm)])
idx = {(str(g), int(p)): i for i, (g, p) in enumerate(zip(z['game'], z['ply']))}
sf = [z['sf'][off[i]:off[i + 1]] for i in range(len(nm))]
mv = [list(z['moves'][off[i]:off[i + 1]]) for i in range(len(nm))]
net = [np.asarray(r['true']) for r in json.load(open(R + '/data/danger_test.json'))]
rows = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else 'sweep_v15.jsonl')]
rows = [r for r in rows if (r['game'], r['ply']) in idx]
ARMS = [a for a in ('v14', 'v15_mix', 'v15_r1', 'v15_r2') if a in rows[0]]


def stats(r, arm):
    i = idx[(r['game'], r['ply'])]
    u = r[arm]
    if u not in mv[i]:
        return None
    j = mv[i].index(u)
    reg = float(min(3000, max(0, sf[i].max() - sf[i][j])))
    return reg, float(reg >= 300), float(net[i][j] <= -2 and net[i].max() > -2)


S = {a: [stats(r, a) for r in rows] for a in ARMS}
ok = [k for k in range(len(rows)) if all(S[a][k] is not None for a in ARMS)]
print(f'{len(rows)} positions graded ({len(ok)} with every arm gradable)')
rng = np.random.default_rng(0); B = rng.integers(0, len(ok), (4000, len(ok)))
base = np.array([S['v14'][k] for k in ok])
print(f"{'arm':10s} {'regret':>8s} {'blunder':>8s} {'avoid.':>7s} {'changed':>8s}   blunder vs v14 [95% CI]      regret vs v14 [95% CI]")
for a in ARMS:
    x = np.array([S[a][k] for k in ok])
    ch = np.mean([rows[k][a] != rows[k]['v14'] for k in ok])
    d = x - base
    cb = d[:, 1][B].mean(1) * 100; cr = d[:, 0][B].mean(1)
    print(f'{a:10s} {x[:, 0].mean():6.0f}cp {x[:, 1].mean():8.1%} {x[:, 2].mean():7.1%} {ch:8.1%}   '
          f'{d[:, 1].mean() * 100:+.1f} [{np.percentile(cb, 2.5):+.1f}, {np.percentile(cb, 97.5):+.1f}]       '
          f'{d[:, 0].mean():+.0f} [{np.percentile(cr, 2.5):+.0f}, {np.percentile(cr, 97.5):+.0f}]')
fired = [r['v14_breadth'] for r in rows]
print(f"\nv14 breadth pass fired on {np.mean([f is not None for f in fired]):.0%} of positions; "
      f"median worlds when fired {np.median([f['worlds'] for f in fired if f]):.0f}; "
      f"v15 median boards {np.median([r['v15_r1_breadth']['worlds'] for r in rows if r.get('v15_r1_breadth')]):.0f}")
print('completed rounds (mean): ' + ', '.join(f"{a} {np.mean([r[a + '_rounds'] or 0 for r in rows]):.2f}" for a in ARMS))
