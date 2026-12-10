#!/usr/bin/env python3
"""Compare enum_bench.py result files on the same games (paired)."""
import json, sys
import numpy as np


def load(p):
    d = json.load(open(p))
    return {(g['game'], g['side']): g for g in d['games']}


def stats(gs, keys):
    rows = [x for k in keys for x in gs[k]['rows']]
    big = [x for x in rows if x['S'] >= 20_000]
    ms = np.array([x['upd_ms'] for x in rows])
    top = [x['top'] for x in rows if 'top' in x]
    absent_games = sum(any(not x['truth'] for x in gs[k]['rows']) for k in keys)
    lost = [e for k in keys for e in gs[k].get('events', []) if e['kind'] == 'lost']
    cause = {'cap': sum(e['capped'] and not e['truncated'] for e in lost),
             'cap+trunc': sum(e['capped'] and e['truncated'] for e in lost),
             'trunc': sum(e['truncated'] and not e['capped'] for e in lost),
             'other': sum(not e['capped'] and not e['truncated'] for e in lost)}
    return (f"absent {np.mean([not x['truth'] for x in rows]):6.2%}  |S|>=20k {np.mean([not x['truth'] for x in big]):6.2%} (n={len(big)})  "
            f"games-with-absence {absent_games}/{len(keys)}  upd ms mean {ms.mean():4.0f} p90 {np.percentile(ms, 90):5.0f} "
            f"p99 {np.percentile(ms, 99):5.0f}  top1536 {np.mean(top) if top else float('nan'):.1%} (n={len(top)})  losses {len(lost)} {cause}")


files = sys.argv[1:]
sets = [load(p) for p in files]
keys = sorted(set.intersection(*[set(s) for s in sets]))
print(f'{len(keys)} common games')
for p, s in zip(files, sets):
    print(f'{p:40} {stats(s, keys)}')
if len(sets) == 2:
    a, b = sets
    diff = [sum(not x['truth'] for x in b[k]['rows']) - sum(not x['truth'] for x in a[k]['rows']) for k in keys]
    print(f'per-game absent-move change (2nd - 1st): better {sum(d < 0 for d in diff)}  worse {sum(d > 0 for d in diff)}  net {sum(diff)}')
