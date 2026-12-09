#!/usr/bin/env python3
"""Do some arena opponents defeat our belief model (e.g. by randomizing their moves)?

Per opponent team, replays held-out arena games (created after the belief model, Dec 2) from
the OTHER player's view with the lean bot's tracker (cap 100k, 1.5 s), once per cap rule, and
records whether the real board is in the set at each viewer decision. Only games where the set
was ever capped count. If the belief model is misled by an opponent, prior75's gain over the
uniform cap shrinks or turns negative for that opponent.
Decision rule (stated before running): raise the random share only if some opponent with >= 4
capped games shows prior75 below uniform.

    .venv/bin/python gt/noise_check.py --games 5 --jobs 3
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

RULES = {'uniform': 0.0, 'prior75': 0.75}
TEAMS = ['Greek Gift', 'Foggy Fischer', 'Next', 'duck', 'Magnus RLsen', 'Farsight', 'Knight Vision',
         'Fogitos', '2jesters1king', 'Ex Republics', 'Strongly Invisible', 'Instructors', 'TA Baseline A']


def run(args):
    path, side, rule = args
    import chess
    from referee import FowBoard
    from tracker.cpp_tracker import CppTracker, fields_from_board
    from bot.beliefs import make_weighter
    g = json.load(gzip.open(path)); fr = g['frames']; key = 'white' if side else 'black'
    tr = CppTracker(side, cap=100_000, seed=0, time_budget=1.5)
    W = make_weighter(str(ROOT / 'belief/B_capmark_int8.onnx'), side)
    keep = RULES[rule]; tb = FowBoard(); rows = []
    try:
        for p in range(len(fr) - 1):
            if p > 0:
                tb.push(chess.Move.from_uci(fr[p]['move']))
            obs = fr[p][key]
            W.observe(obs)
            if keep > 0:
                tr.set_prior(W.log_marginals(), 1.0 - keep)
            tr.update(obs)
            if tb.turn != side:
                continue
            F = tr.dump_fields(); t = np.array(list(fields_from_board(tb)), dtype=np.uint64)
            rows.append({'mv': p // 2 + 1, 'in_set': bool(np.all(F[:, :8] == t[None, :8], axis=1).any()),
                         'capped': int(tr.stats['capped'])})
            mv = fr[p + 1]['move']; tr.record_move(chess.Move.from_uci(mv)); W.record_move(mv)
    except Exception as e:  # noqa: BLE001
        return Path(path).name, side, rule, rows, repr(e)[:100]
    return Path(path).name, side, rule, rows, None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--games', type=int, default=5); ap.add_argument('--jobs', type=int, default=3)
    args = ap.parse_args()
    by_team = collections.defaultdict(list)
    for f in sorted(Path(ROOT / 'data/raw_dec7/games').glob('*.json.gz')):
        g = json.load(gzip.open(f))
        if g['createdAt'] < '2026-12-05' or len(g['frames']) < 50:
            continue
        for opp, viewer_side in ((g['white'], False), (g['black'], True)):
            if opp in TEAMS and len(by_team[opp]) < args.games:
                by_team[opp].append((str(f), viewer_side))
    jobs = [(f, s, r) for t in TEAMS for f, s in by_team[t] for r in RULES]
    with Pool(args.jobs) as pool:
        res = pool.map(run, jobs)
    json.dump({'teams': {t: by_team[t] for t in TEAMS}, 'res': res}, open(ROOT / 'reports/noise_check.json', 'w'))
    look = {(n, s, r): (rows, err) for n, s, r, rows, err in res}
    print(f"{'opponent':20s} games  capped  uniform  prior75   (real board in set, decisions after the first cap)")
    for t in TEAMS:
        u = []; p = []; ng = 0
        for f, s in by_team[t]:
            n = Path(f).name; ru, eu = look[(n, s, 'uniform')]; rp, ep = look[(n, s, 'prior75')]
            if eu or ep:
                print(f'  error {n}: {eu or ep}'); continue
            first = next((x['mv'] for x in ru if x['capped']), None)
            if first is None:
                continue
            ng += 1
            u += [x['in_set'] for x in ru if x['mv'] >= first]; p += [x['in_set'] for x in rp if x['mv'] >= first]
        cells = f'{np.mean(u):8.0%} {np.mean(p):8.0%}' if u else f'{"-":>8} {"-":>8}'
        print(f'{t:20s} {len(by_team[t]):5d} {ng:7d} {cells}   n={len(u)}')


if __name__ == '__main__':
    main()
