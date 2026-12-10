#!/usr/bin/env python3
"""Is gtcfr still solver-limited? Real decisions, the bot's settings (Stockfish leaves, 256 boards,
Obscuro schedule). After the normal move, the tree is frozen and CFR runs `--extra` more seconds:
  pick change      CVaR pick before vs after the extra CFR (same tree)
  value change     |CVaR before - after| of each candidate move (win-prob points)
  Nash gap         per candidate move: our best response vs their strategy minus our strategy vs
                   their best response, on the grown tree (Obscuro reports ~half a pawn, about
                   0.04 in our win-prob units at an even position)
Not solver-limited if the pick rarely changes and values move far less than the gaps between moves.

    .venv/bin/python gt/solver_check.py --extra 18 --jobs 2
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

CAND = 'lean_q20_r512_g6_L2'
EXTRA = 18.0


def run(path):
    import chess
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import make_weighter
    from gt.relax_tracker import RelaxStream
    import gt.lean as L
    from gt.gtcfr import sf_start
    assert sf_start()
    g = json.loads(Path(path).read_text()); side = g['white_name'] == CAND
    key = 'white' if side else 'black'; fr = g['frames']
    tr = CppTracker(side, cap=100_000, seed=0, time_budget=1.5); rt = RelaxStream(side)
    W = make_weighter(str(ROOT / 'belief/B_capmark_int8.onnx'), side); W.topk, W.topk_random = True, 128
    out, prev = [], False
    for p in range(len(fr) - 1):
        obs = fr[p][key]; W.observe(obs); tr.set_prior(W.log_marginals(), 0.25); tr.update(obs); rt.update(obs)
        if (p % 2 == 0) != side:
            continue
        mv = chess.Move.from_uci(fr[p + 1]['move']); n = p // 2 + 1
        if 8 <= n <= 45 and n % 6 == 0:
            legal = [m if isinstance(m, chess.Move) else chess.Move.from_uci(str(m)) for m in tr.legal_moves()]
            if len(legal) > 1:
                roots, ws, _ = L.make_roots(tr, W, rt, side, obs, 512, 0.5, 0.25, np.random.default_rng(p),
                                            check_mult=8.0 if prev else 3.0)
                best, table, st = L.choose_gtcfr(roots, ws, side, legal, set(), 6.0, 2, 0.25, 1, top=8, n_boards=256,
                                                 diverse=True, rng=None, q=0.2, leaf='sf',
                                                 sched=dict(threads=True, final_frac=0.25, last_iterate=True,
                                                            diag_extra=EXTRA))
                r, cand, w = L.LAST_GTCFR
                w = np.asarray(w, float)

                def rank(V):
                    t = {}
                    for j, m in enumerate(cand):
                        ok = ~np.isnan(V[:, j])
                        if ok.any():
                            t[m.uci()] = (L.cvar(V[ok, j], w[ok], 0.2), float(V[ok, j] @ w[ok] / w[ok].sum()))
                    return t
                tb, ta = rank(r['board_before']), rank(r['board'])
                pb = max(tb, key=lambda u: (tb[u][0], tb[u][1], u)); pa = max(ta, key=lambda u: (ta[u][0], ta[u][1], u))
                srt = sorted(tb.values(), key=lambda x: -x[0])
                row = {'game': Path(path).name, 'mv': n, 'pick_before': pb, 'pick_after': pa,
                       'dv': [abs(tb[u][0] - ta[u][0]) for u in tb if u in ta],
                       'margin': srt[0][0] - srt[1][0] if len(srt) > 1 else None,
                       'gap_before': [float(x) for x in r['gap_before']], 'gap_after': [float(x) for x in r['gap_after']],
                       'gap_pick': float(r['gap_before'][[m.uci() for m in cand].index(pb)]),
                       'iters': st['iters'], 'nodes': st['nodes']}
                out.append(row)
                print(json.dumps(row), flush=True)
        prev = L.visible_check(obs, side)
        tr.record_move(mv); rt.record_move(mv); W.record_move(mv.uci())
    return out


def main():
    global EXTRA
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--extra', type=float, default=18.0); ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--games', type=int, default=8)
    args = ap.parse_args()
    EXTRA = args.extra
    files = sorted(str(f) for f in (ROOT / 'reports/games6_gtcfr').glob('*__*__*.json') if CAND in f.name)[::3][:args.games]
    with Pool(args.jobs) as pool:
        res = [r for rows in pool.map(run, files) for r in rows]
    json.dump(res, open(ROOT / 'reports/solver_check.json', 'w'))
    print(f'\n{len(res)} decisions; nodes med {np.median([r["nodes"] for r in res]):.0f}, CFR iterations med {np.median([r["iters"] for r in res]):.0f}, extra CFR {EXTRA:.0f} s')
    print(f'pick changed after the extra CFR: {np.mean([r["pick_before"] != r["pick_after"] for r in res]):.0%}')
    dv = np.concatenate([r['dv'] for r in res])
    print(f'CVaR change per candidate move: median {np.median(dv):.3f}, p90 {np.percentile(dv, 90):.3f} (win-prob points)')
    mg = [r['margin'] for r in res if r['margin'] is not None]
    print(f'margin between best and second move: median {np.median(mg):.3f}')
    gb = np.concatenate([r['gap_before'] for r in res]); ga = np.concatenate([r['gap_after'] for r in res])
    print(f'Nash gap per candidate move: before median {np.median(gb):.3f} p90 {np.percentile(gb, 90):.3f}; '
          f'after the extra CFR median {np.median(ga):.3f} p90 {np.percentile(ga, 90):.3f}; at the chosen move median '
          f'{np.median([r["gap_pick"] for r in res]):.3f}')


if __name__ == '__main__':
    main()
