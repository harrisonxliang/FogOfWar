#!/usr/bin/env python3
"""ft_root_search: (1) exact equivalence with cpp_search when TT/PVS/pruning are off;
(2) nodes, time and agreement with the exact search for each technique, by depth.

    .venv/bin/python gt/rsearch_test.py
"""
import json, random, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import chess, numpy as np
from referee import FowBoard
from bot.cpp_search import cpp_search
from gt.rsearch import root_search

random.seed(0); pos = []
for f in sorted((ROOT / 'reports/games3').glob('*__*__*.json'))[:40]:
    g = json.loads(f.read_text()); b = FowBoard()
    for p in range(1, len(g['frames'])):
        b.push(chess.Move.from_uci(g['frames'][p]['move']))
        if p % 7 == 0 and 12 <= p <= 120:
            pos.append(b.copy(stack=False))
pos = random.sample(pos, 40)

print('(1) exactness, flags 0 vs cpp_search per move')
for d in (0, 1, 2):
    bad = tot = 0
    for b in pos[:20]:
        me = b.turn; moves = list(b.pseudo_legal_moves)
        v, _, done, _ = root_search(b, not me, moves, d, flags=0)
        for i, m in enumerate(moves):
            x = b.copy(stack=False); x.push(m)
            tot += 1; bad += abs(v[i] - cpp_search(x, not me, d)) > 1e-6
    print(f'   depth {d}: {bad} mismatches of {tot}')

def run(d, flags, ps):
    t0 = time.perf_counter(); N = 0; vals = []
    for b in ps:
        v, _, done, n = root_search(b, not b.turn, list(b.pseudo_legal_moves), d, flags=flags); N += n; vals.append(v)
    return (time.perf_counter() - t0) / len(ps) * 1e3, N / len(ps), vals

print('(2) per board, all moves: ms | nodes | vs exact (flags 0): share of moves within 25cp; best-move agreement')
for d in (1, 2, 3, 4, 5, 6):
    ps = pos if d <= 3 else pos[:20]
    ref = run(d, 0, ps) if d <= 4 else None
    for name, fl in (('exact', 0), ('TT+PVS', 3), ('+null', 7), ('+null+LMR', 15)):
        if d >= 5 and fl < 7:
            continue
        ms, nodes, vals = run(d, fl, ps)
        line = f'   depth {d} {name:10s} {ms:8.1f} ms {nodes:10.0f} nodes'
        if ref is not None:
            close = np.mean([np.mean(np.abs(np.clip(a, -2e3, 2e3) - np.clip(r, -2e3, 2e3)) <= 25) for a, r in zip(vals, ref[2])])
            agree = np.mean([np.argmin(a) == np.argmin(r) for a, r in zip(vals, ref[2])])
            line += f'   within 25cp {close:.1%}   same best {agree:.0%}'
        print(line)
