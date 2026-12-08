"""Do more / more varied boards fix the deep search's confident mistakes?

For the real mistakes in why_risk.json (v15 chose an avoidable losing move,
Stockfish true-board regret >= 100cp, a safe move was in the deciding comparison):
rebuild the bot's view, then deep-search the chosen move and the best safe move with
v14's Stockfish searcher (deep-stage depth 5) over
  belief200: 200 boards drawn by belief weight (number alone)
  mix200:    100 by belief weight + 100 uniform from the full consistent set (number + variety)
and compare mean(chosen) - mean(safe) (values clipped to +-3000) with the gap the
8-board search produced.

    cd reports/v15 && ../../.venv/bin/python deep_check.py 2
"""
import gzip
import json
import sys
import zlib

R = '/home/mrpotato/classes/6.7980/FogOfWar'
sys.path.insert(0, R)
sys.path.insert(0, R + '/reports/v15')
import chess
import numpy as np

DEPTH = 5


def cases():
    z = np.load(R + '/data/rank_v14.npz')
    nm = z['n_moves']; off = np.concatenate([[0], np.cumsum(nm)])
    idx = {(str(g), int(p)): i for i, (g, p) in enumerate(zip(z['game'], z['ply']))}
    sf = [z['sf'][off[i]:off[i + 1]] for i in range(len(nm))]
    mv = [list(z['moves'][off[i]:off[i + 1]]) for i in range(len(nm))]
    out = []
    for r in json.load(open('why_risk.json')):
        if not r['avoidable'] or 'final' not in r:
            continue
        i = idx[(r['game'], r['ply'])]
        if sf[i].max() - sf[i][mv[i].index(r['chosen'])] < 100:
            continue
        F = r['final']; c = F['moves'].index(r['chosen'])
        safe = [j for j, u in enumerate(F['moves']) if r['net'].get(u, -99) > -2]
        if not safe:
            continue
        s = max(safe, key=lambda j: F['scores'][j])
        out.append({'game': r['game'], 'ply': r['ply'], 'chosen': r['chosen'], 'safe': F['moves'][s],
                    'gap8': F['scores'][c] - F['scores'][s]})
    return out


def run_game(args):
    path, items = args
    from sweep_v15 import CAP, SF, T
    from tracker.cpp_tracker import CppTracker
    from bot.configs import for_method
    from bot.beliefs import make_weighter
    from bot.entry import set_endgame_terms, set_piece_exposure, set_kernel_toggles
    from bot.breadth import mixture_boards
    from bot.cpp_search import get_searcher
    from bot.sf_search import get_sf_searcher
    cfg = for_method('A', eval_mode='stockfish', sf_path=SF, belief_onnx=CAP)
    set_endgame_terms(cfg.endgame_terms > 0); set_piece_exposure(cfg.piece_exposure); set_kernel_toggles(cfg)
    sf = get_sf_searcher(SF, fallback=get_searcher(), threads=1, nodes_table=cfg.sf_nodes,
                         depth_cap=cfg.sf_depth_cap, fog=cfg.sf_fog, target_ms=cfg.sf_target_ms)
    by_ply = {it['ply']: it for it in items}
    d = json.load(gzip.open(path)); me = d['white'] == T; fr = d['frames']; key = 'white' if me else 'black'
    tr = CppTracker(me, cap=100_000, seed=0, time_budget=1.5)
    W = make_weighter(CAP, me); W.topk = cfg.belief_topk > 0; W.topk_random = int(cfg.belief_topk_random)
    out = []
    for p in range(len(fr) - 1):
        obs = fr[p][key]; tr.update(obs); W.observe(obs)
        if (p + 1) % 2 != (1 if me else 0):
            continue
        if p + 1 in by_ply:
            it = by_ply[p + 1]
            seed = zlib.crc32(f"{d['id']}{p}".encode()); rng = np.random.default_rng(seed)
            allw = tr.worlds(); worlds, lw = allw, None
            if len(allw) > 1:
                worlds, lw, _ = W.score_worlds(allw, np.random.default_rng(seed), max_scored=1536)
            res = dict(it, S=len(allw))
            for name, mix in (('belief200', 0.0), ('mix200', 0.5)):
                boards = mixture_boards(worlds, lw, allw, 200, mix, rng)
                vals = {}
                for u in (it['chosen'], it['safe']):
                    m = chess.Move.from_uci(u); v = []
                    for b in boards:
                        x = b.copy(stack=False); x.turn = me
                        if not x.is_pseudo_legal(m):
                            continue
                        x.push(m)
                        sf.new_turn()
                        v.append(float(np.clip(sf(x, me, DEPTH), -3000, 3000)))
                    vals[u] = v
                c, s = np.array(vals[it['chosen']]), np.array(vals[it['safe']])
                res[name] = {'gap': float(c.mean() - s.mean()), 'chosen_mean': float(c.mean()), 'safe_mean': float(s.mean()),
                             'chosen_std': float(c.std()), 'chosen_bad': float(np.mean(c < s.mean() - 200)),
                             'distinct': len({b.board_fen() for b in boards})}
            out.append(res)
        tr.record_move(chess.Move.from_uci(fr[p + 1]['move'])); W.record_move(fr[p + 1]['move'])
    return out


if __name__ == '__main__':
    from multiprocessing import Pool
    from sweep_v15 import GAMES
    C = cases()
    jobs = {}
    for c in C:
        jobs.setdefault(c['game'], []).append(c)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        res = [x for chunk in pool.map(run_game, [(f'{GAMES}/{g}.json.gz', it) for g, it in sorted(jobs.items())], chunksize=1) for x in chunk]
    json.dump(res, open('deep_check.json', 'w'))
    print(f'{len(res)} real mistakes (8-board search preferred the losing move by median {np.median([r["gap8"] for r in res]):.0f}cp)\n')
    for name in ('belief200', 'mix200'):
        g = np.array([r[name]['gap'] for r in res])
        print(f'{name:9s} distinct boards median {np.median([r[name]["distinct"] for r in res]):.0f}/200: '
              f'losing-move advantage median {np.median(g):+.0f}cp; flipped (safe move now better) {np.mean(g < 0):.0%}; '
              f'advantage shrank by >= 50% {np.mean(g < 0.5 * np.array([r["gap8"] for r in res])):.0%}; '
              f'share of boards where the losing move is clearly bad: median {np.median([r[name]["chosen_bad"] for r in res]):.0%}')
    print('\nper case (8-board gap -> belief200 / mix200):')
    for r in res:
        print(f"   {r['game']} ply {r['ply']:3d} {r['chosen']} vs {r['safe']}: {r['gap8']:+6.0f} -> {r['belief200']['gap']:+6.0f} / {r['mix200']['gap']:+6.0f}   "
              f"(S={r['S']}, distinct belief {r['belief200']['distinct']}, mix {r['mix200']['distinct']})")
