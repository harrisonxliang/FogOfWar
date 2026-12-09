#!/usr/bin/env python3
"""Tune the kernel's pruning dials against a deep reference (decision quality only).

  ref:  150 true-board positions from games1-3 (both sides, moves 6-60); every move
        scored by ft_root_search with only TT + PVS (no pruning) at --depth.
  eval: for each pruning setting (and depth), every move again; against the reference:
        regret      = reference win prob of the reference's best move minus that of
                      the setting's best move (0 = the best move kept)
        move error  = mean |win-prob difference| over all moves
        nodes, ms

    .venv/bin/python gt/search_tune.py ref --depth 5
    .venv/bin/python gt/search_tune.py eval --ref-depth 5
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

OUT = ROOT / 'reports/search_tune'


def positions(n=150, seed=0):
    import chess
    from referee import FowBoard
    rng = random.Random(seed); pool = []
    for d in ('games1', 'games2', 'games3'):
        for f in sorted((ROOT / 'reports' / d).glob('*__*__*.json')):
            g = json.loads(f.read_text()); b = FowBoard()
            for p in range(1, len(g['frames'])):
                b.push(chess.Move.from_uci(g['frames'][p]['move']))
                if 10 <= p <= 120 and b.king(True) and b.king(False) and not b.is_attacked_by(b.turn, b.king(not b.turn)):
                    pool.append(b.fen())
    return rng.sample(pool, n)


def wp_us(v):
    """Opponent-perspective value -> our win probability (king loss/capture -> 0/1)."""
    v = np.asarray(v, float)
    return 1.0 / (1.0 + np.exp(np.clip(v, -5000, 5000) / 250.0))


def _score(args):
    fen, depth, flags, prune = args
    import chess
    from referee import FowBoard
    from gt.rsearch import root_search, set_prune
    set_prune(**prune)
    b = FowBoard(fen); moves = list(b.pseudo_legal_moves)
    t0 = time.perf_counter()
    v, _, done, nodes = root_search(b, not b.turn, moves, depth, flags=flags)
    return [m.uci() for m in moves], v.tolist(), nodes, time.perf_counter() - t0, done


def cmd_ref(a):
    fens = positions()
    with Pool(14) as pool:
        res = pool.map(_score, [(f, a.depth, 3, {}) for f in fens])
    json.dump([{'fen': f, 'moves': r[0], 'v': r[1], 'nodes': r[2], 'secs': r[3]} for f, r in zip(fens, res)],
              open(OUT / f'ref_d{a.depth}.json', 'w'))
    print(f'reference depth {a.depth}: {len(fens)} positions, mean {np.mean([r[3] for r in res]):.2f} s, '
          f'{np.mean([r[2] for r in res]):.0f} nodes per board')


SETTINGS = {
    'none (TT+PVS)':        (3, {}),
    'null':                 (7, {}),
    'null+LMR':             (15, {}),
    'null+LMR+fut':         (31, {}),
    'LMR gentle':           (31, dict(lmr_moves=6, lmr_base=0.25, lmr_div=3.0)),
    'LMR strong':           (31, dict(lmr_moves=2, lmr_base=1.0, lmr_div=1.75)),
    'fut d2':               (31, dict(fut_depth=2, fut_margin=200)),
    'fut d3 wide':          (31, dict(fut_depth=3, fut_margin=300)),
    'LMP d3':               (31, dict(lmp_depth=3, lmp_base=4)),
    'LMP d3 tight':         (31, dict(lmp_depth=3, lmp_base=2)),
    'qsee':                 (31, dict(qsee=1)),
    'null strong':          (31, dict(nmp_r=3, nmp_div=4)),
    'all strong':           (31, dict(lmr_moves=2, lmr_base=1.0, lmr_div=1.75, fut_depth=3, fut_margin=300,
                                      lmp_depth=3, lmp_base=2, qsee=1, nmp_r=3, nmp_div=4)),
    'all medium':           (31, dict(fut_depth=2, fut_margin=250, lmp_depth=3, lmp_base=4, qsee=1)),
    'safe combo':           (31, dict(lmr_moves=2, lmr_base=1.0, lmr_div=1.75, qsee=1)),
    'safe combo+':          (31, dict(lmr_moves=2, lmr_base=1.0, lmr_div=1.75, qsee=1, fut_depth=2, fut_margin=200,
                                      nmp_r=3, nmp_div=4)),
    'safe combo++':         (31, dict(lmr_moves=2, lmr_base=1.25, lmr_div=1.5, qsee=1, fut_depth=3, fut_margin=250,
                                      nmp_r=3, nmp_div=4)),
}


def cmd_eval(a):
    ref = json.load(open(OUT / f'ref_d{a.ref_depth}.json'))
    names = a.only.split(',') if a.only else list(SETTINGS)
    rows = []
    with Pool(14) as pool:
        for name in names:
            flags, prune = SETTINGS[name]
            for depth in sorted({a.ref_depth, *[int(x) for x in a.depths.split(',') if x]}):
                res = pool.map(_score, [(r['fen'], depth, flags, prune) for r in ref])
                reg, err, nodes, secs = [], [], [], []
                for r, (mv, v, n, s, done) in zip(ref, res):
                    assert mv == r['moves']
                    rv, cv = wp_us(r['v']), wp_us(v)
                    legal = np.asarray(r['v']) > -1e299
                    reg.append(rv[legal].max() - rv[legal][np.argmax(cv[legal])])
                    err.append(np.mean(np.abs(rv[legal] - cv[legal])))
                    nodes.append(n); secs.append(s)
                reg = np.asarray(reg)
                row = dict(name=name, depth=depth, regret=float(reg.mean()), regret_gt05=float((reg > 0.05).mean()),
                           move_err=float(np.mean(err)), nodes=float(np.mean(nodes)), ms=float(np.mean(secs) * 1e3))
                rows.append(row)
                print(f"{name:16s} depth {depth}: regret {row['regret']:.4f} (>0.05 in {row['regret_gt05']:5.1%})  "
                      f"move err {row['move_err']:.4f}  nodes {row['nodes']:9.0f}  {row['ms']:8.1f} ms", flush=True)
    json.dump(rows, open(OUT / f'eval_ref{a.ref_depth}{"_" + a.tag if a.tag else ""}.json', 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('ref'); r.add_argument('--depth', type=int, default=5)
    e = sub.add_parser('eval'); e.add_argument('--ref-depth', type=int, default=5)
    e.add_argument('--depths', default=''); e.add_argument('--only', default=''); e.add_argument('--tag', default='')
    a = ap.parse_args()
    {'ref': cmd_ref, 'eval': cmd_eval}[a.cmd](a)


if __name__ == '__main__':
    main()
