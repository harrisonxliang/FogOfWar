"""Is the stage 1 equilibrium choice a converged result or a CFR+ artifact?

On positions where gt and pimc disagree (sweep_gt.jsonl), rebuild the same roots
and shortlist and re-solve with 400 and 4000 CFR+ iterations. Report per candidate
the exploitability gap (upper minus guaranteed value) against the margin between
the best and second-best candidate, how often the choice changes at 4000
iterations, and whether the gap grows with tree size (infosets).
Expectation if converged: gaps << margins and the choice is stable.

    cd reports/v18 && ../../.venv/bin/python converge_check.py 14 [max_positions]
"""
import gzip
import json
import sys
import zlib

R = '/home/mrpotato/classes/6.7980/FogOfWar'
sys.path.insert(0, R); sys.path.insert(0, R + '/reports/v18')
import chess
import numpy as np
from sweep_gt import CAP, T, GAMES, N_ROOTS


def run_game(args):
    path, targets = args
    from tracker.cpp_tracker import CppTracker
    from bot.configs import for_method
    from bot.beliefs import make_weighter
    from bot.breadth import mixture_boards
    from referee import FowBoard
    from gt.solver import decide
    cfg = for_method('A', eval_mode='stockfish', belief_onnx=CAP)
    d = json.load(gzip.open(path)); me = d['white'] == T; fr = d['frames']; key = 'white' if me else 'black'
    tr = CppTracker(me, cap=100_000, seed=0, time_budget=1.5)
    W = make_weighter(CAP, me); W.topk = cfg.belief_topk > 0; W.topk_random = int(cfg.belief_topk_random)
    out = []
    for p in range(len(fr) - 1):
        obs = fr[p][key]; tr.update(obs); W.observe(obs)
        if (p + 1) % 2 != (1 if me else 0):
            continue
        played = fr[p + 1]['move']
        if p + 1 in targets:
            row = targets[p + 1]
            seed = zlib.crc32(f"{d['id']}{p}".encode())
            allw = tr.worlds(); worlds, lw = allw, None
            if len(allw) > 1:
                worlds, lw, _ = W.score_worlds(allw, np.random.default_rng(seed), max_scored=1536)
            draws = mixture_boards(worlds, lw, allw, N_ROOTS, 0.5, np.random.default_rng(seed + 1)) if len(allw) > 1 else [allw[0]]
            cnt = {}
            for b in draws:
                cnt.setdefault(b.board_fen(), [b, 0])[1] += 1
            roots, ws = [], []
            for b, c in cnt.values():
                x = FowBoard(b.fen()); x.turn = me
                roots.append(x); ws.append(c)
            short = [chess.Move.from_uci(u) for u in row['shortlist']]
            res = {'game': d['id'], 'ply': p + 1, 'orig_gt': row['gt'], 'pimc': row['pimc']}
            for it in (400, 4000):
                r = decide(roots, ws, me, None, iters=it, short=short)
                res[f'gt_{it}'] = r['move']; res[f'vals_{it}'] = r['vals']
            out.append(res)
        tr.record_move(chess.Move.from_uci(played)); W.record_move(played)
    return out


if __name__ == '__main__':
    from multiprocessing import Pool
    rows = [json.loads(l) for l in open('sweep_gt.jsonl')]
    dis = [r for r in rows if r['gt'] != r['pimc']]
    dis = sorted(dis, key=lambda r: zlib.crc32(f"{r['game']}{r['ply']}".encode()))[:int(sys.argv[2]) if len(sys.argv) > 2 else 60]
    jobs = {}
    for r in dis:
        jobs.setdefault(r['game'], {})[r['ply']] = r
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 14) as pool:
        res = [x for ch in pool.map(run_game, [(f'{GAMES}/{g}.json.gz', t) for g, t in sorted(jobs.items())], chunksize=1) for x in ch]
    json.dump(res, open('converge_check.json', 'w'))
    print(f'{len(res)} positions where gt and pimc disagreed')
    print(f"  re-solve at 400 iterations reproduces the original gt choice: {np.mean([r['gt_400'] == r['orig_gt'] for r in res]):.0%}")
    print(f"  choice changes from 400 to 4000 iterations: {np.mean([r['gt_400'] != r['gt_4000'] for r in res]):.0%}; "
          f"4000-iteration choice equals the pimc choice: {np.mean([r['gt_4000'] == r['pimc'] for r in res]):.0%}")
    for it in (400, 4000):
        gaps, margins, ninf = [], [], []
        for r in res:
            v = r[f'vals_{it}']
            g = sorted(x[0] for x in v.values())[::-1]
            margins.append(g[0] - g[1] if len(g) > 1 else np.nan)
            gaps += [x[3] for x in v.values()]; ninf += [x[2] for x in v.values()]
        gaps, ninf = np.array(gaps), np.array(ninf)
        print(f'  {it:5d} iterations: exploitability gap median {np.median(gaps):.4f}, 90th pct {np.percentile(gaps, 90):.4f}; '
              f'top-2 margin median {np.nanmedian(margins):.4f}; corr(gap, infosets) {np.corrcoef(gaps, ninf)[0, 1]:+.2f}')
