#!/usr/bin/env python3
"""Does the relaxed per-piece tracker always contain the true board, and how loose is it?

At every own decision: (1) can the true opponent pieces be matched to the tokens
(must be 100%), (2) number of squares the opponent's pieces could be on (relaxed) vs
the true number of opponent pieces and vs the exact tracker's union of opponent-
occupied squares over its set (when that set still contains the truth).

    .venv/bin/python gt/relax_check.py --games reports/games1 --side-name lean_q20_r512
    .venv/bin/python gt/relax_check.py --arena <dir> --side-name "baby there's no plane"
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402


def run(args):
    path, name, arena = args
    import chess
    from referee import FowBoard
    from tracker.cpp_tracker import CppTracker
    from gt.relax_tracker import RelaxTracker
    g = json.load(gzip.open(path)) if arena else json.loads(Path(path).read_text())
    side = (g['white'] == name) if arena else (g['white_name'] == name)
    key = 'white' if side else 'black'
    fr = g['frames']
    rt = RelaxTracker(side)
    tr = CppTracker(side, cap=100_000, seed=0, time_budget=1.5)
    tb = FowBoard(); rows = []; unexplained = 0
    rt.observe(fr[0][key]); tr.update(fr[0][key])
    last_our_move = None
    for p in range(1, len(fr)):
        mv = chess.Move.from_uci(fr[p]['move'])
        mover_us = tb.turn == side
        prev = fr[p - 1][key]
        if mover_us:
            to = mv.to_square
            if prev[to] not in '?-' and (prev[to].isupper() != side):
                rt.we_captured(to, prev[to].lower())
            elif tb.piece_at(mv.from_square).piece_type == chess.PAWN and (mv.from_square & 7) != (to & 7) and prev[to] == '-':
                rt.we_captured(to - 8 if side else to + 8, 'p')       # our en passant
            tr.record_move(mv)
            last_our_move = mv
        tb.push(mv)
        obs = fr[p][key]
        if not mover_us:
            ours_prev = {s for s, c in enumerate(prev) if c not in '?-' and c.isupper() == side}
            ours_now = {s for s, c in enumerate(obs) if c not in '?-' and c.isupper() == side}
            gone = ours_prev - ours_now
            if gone:
                x = gone.pop()
                ep = None
                if (last_our_move is not None and x == last_our_move.to_square and prev[x].lower() == 'p'
                        and abs(last_our_move.to_square - last_our_move.from_square) == 16):
                    ep = x - 8 if side else x + 8
                if not rt.opponent_moved(captured_at=x, ep_land=ep):
                    unexplained += 1
            else:
                rt.opponent_moved()
        rt.observe(obs)
        tr.update(obs)
        if tb.turn == side and p < len(fr) - 1:
            true_opp = [s for s, pc in tb.piece_map().items() if pc.color != side]
            fen = tb.board_fen()
            worlds = tr.worlds()
            in_set = any(w.board_fen() == fen for w in worlds)
            union = 0
            for w in worlds:
                union |= w.occupied_co[not side]
            rows.append({'mv': (p + 1) // 2 + 1 if side else p // 2 + 1, 'ok': rt.contains(tb), 'relax': len(rt.possible_squares()),
                         'tok': float(np.mean([len(t[1]) for t in rt.tokens])) if rt.tokens else 0.0,
                         'n_opp': len(true_opp), 'exact_union': bin(union).count('1'), 'exact_in': in_set,
                         'unexplained': unexplained})
    return Path(path).name, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--games'); ap.add_argument('--arena'); ap.add_argument('--side-name', required=True)
    args = ap.parse_args()
    if args.games:
        files = [str(f) for f in sorted(Path(args.games).glob('*__*__*.json')) if args.side_name in f.name]; arena = False
    else:
        files = [str(f) for f in sorted(Path(args.arena).glob('*.json.gz'))]; arena = True
    with Pool(14) as pool:
        res = pool.map(run, [(f, args.side_name, arena) for f in files])
    rows = [r for _, rs in res for r in rs]
    bad = [(n, r['mv']) for n, rs in res for r in rs if not r['ok']]
    print(f"{len(res)} games, {len(rows)} decisions: relaxed tracker contains the true board in {np.mean([r['ok'] for r in rows]):.2%}"
          f" (exact tracker {np.mean([r['exact_in'] for r in rows]):.1%}); unexplained captures {sum(rs[-1]['unexplained'] for _, rs in res if rs)}")
    if bad:
        print('   first failures:', bad[:8])
    print('   squares the opponent pieces could be on: relaxed vs exact-tracker union vs true piece count (median)')
    for lo, hi in ((1, 10), (11, 20), (21, 30), (31, 40), (41, 60), (61, 999)):
        R = [r for r in rows if lo <= r['mv'] <= hi]
        if R:
            Rin = [r for r in R if r['exact_in']]
            print(f"   moves {lo:2d}-{hi if hi < 999 else '':3}  relaxed {np.median([r['relax'] for r in R]):4.0f}  exact {np.median([r['exact_union'] for r in Rin]) if Rin else float('nan'):4.0f}"
                  f"  true pieces {np.median([r['n_opp'] for r in R]):3.0f}   mean squares per piece (relaxed) {np.median([r['tok'] for r in R]):5.1f}   n={len(R)}")


if __name__ == '__main__':
    main()
