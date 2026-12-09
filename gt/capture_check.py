#!/usr/bin/env python3
"""H2: do opponents exploit what an all-seeing opponent would, and do hidden defenders fool them?

Every decision of each side in the real-bot games (games1-4), on the real board:
capture opportunities (captures of a non-king piece) classified by their real net for
the capturer (material won minus the best capture-sequence reply, pawns):
   profitable   net >= +2
   neutral      -1 < net < +2
   losing       net <= -1 (the target is defended well enough)
and, for losing captures, by whether every defender of the target square is visible to
the capturer ('defenders seen') or at least one is hidden ('a defender hidden').
Rates: share of opportunities taken; share of decisions with a profitable capture where
the side took one. Our lean bot is the control (it searches as if the opponent sees
everything and samples boards for what it cannot see).
Prediction: if the opponent's uncertainty about us is exploitable, opponents take
profitable captures clearly less often than an all-seeing player would (rate well below
our bot's), and take LOSING captures clearly more often when a defender is hidden than
when all are seen.

    .venv/bin/python gt/capture_check.py
"""
from __future__ import annotations

import collections
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import chess  # noqa: E402


def main():
    from referee import FowBoard
    from value.loss_anatomy import net_of
    opp = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))   # who -> bucket -> [taken, n]
    dec = collections.defaultdict(lambda: [0, 0])                                     # who -> [took profitable, had]
    files = [f for d in ('games1', 'games2', 'games3', 'games4_onepass', 'games4_staged')
             for f in sorted(glob.glob(str(ROOT / 'reports' / d / '*__*__*.json')))
             if 'random' not in f and 'baseline' not in f]
    for f in files:
        g = json.load(open(f))
        lean_white = g['white_name'].startswith('lean')
        names = {True: g['white_name'], False: g['black_name']}
        fr = g['frames']; tb = FowBoard()
        for p in range(1, len(fr)):
            mover = tb.turn; mv = chess.Move.from_uci(fr[p]['move'])
            who = 'lean (control)' if mover == lean_white else names[mover]
            obs = fr[p - 1]['white' if mover else 'black']
            caps = [m for m in tb.pseudo_legal_moves if tb.piece_at(m.to_square) is not None
                    and tb.piece_at(m.to_square).color != mover and tb.piece_type_at(m.to_square) != chess.KING]
            best = -99.0
            for m in caps:
                net = net_of(tb, m, mover)[0]
                best = max(best, net)
                if net >= 2:
                    b = 'profitable'
                elif net > -1:
                    b = 'neutral'
                else:
                    defs = list(tb.attackers(not mover, m.to_square))
                    hidden = any(obs[s] == '?' for s in defs)
                    b = 'losing, a defender hidden' if hidden else 'losing, defenders seen'
                for k in (who, 'ALL OPPONENTS' if who != 'lean (control)' else None):
                    if k:
                        opp[k][b][1] += 1; opp[k][b][0] += int(m == mv)
            if best >= 2:
                took = net_of(tb, mv, mover)[0] >= 2 if tb.piece_at(mv.to_square) is not None else False
                for k in (who, 'ALL OPPONENTS' if who != 'lean (control)' else None):
                    if k:
                        dec[k][1] += 1; dec[k][0] += int(took)
            tb.push(mv)
    order = ['ALL OPPONENTS', 'lean (control)'] + sorted(k for k in opp if k not in ('ALL OPPONENTS', 'lean (control)'))
    out = {}
    for k in order:
        d = dec[k]
        print(f"== {k}: decisions with a profitable capture {d[1]}, took one {d[0] / max(d[1], 1):.0%}")
        out[k] = {'profitable_decisions': d}
        for b in ('profitable', 'neutral', 'losing, defenders seen', 'losing, a defender hidden'):
            t, n = opp[k][b]
            lo, hi = (np.nan, np.nan)
            if n:
                ph = t / n; se = (ph * (1 - ph) / n) ** 0.5
                lo, hi = max(0, ph - 1.96 * se), min(1, ph + 1.96 * se)
            print(f"   {b:28s} opportunities {n:5d}   taken {t / max(n, 1):6.1%}   [{lo:.1%}, {hi:.1%}]")
            out[k][b] = [t, n]
    json.dump(out, open(ROOT / 'reports/capture_check.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
