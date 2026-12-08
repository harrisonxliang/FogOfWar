"""Do rare forced-win boards make the losing move look good? (30 confirmed mistakes)

Same belief boards as true_board_check.py (200 belief-weighted draws, deduplicated,
weighted by count). Per move and board: the bot's own Stockfish wrapper value at
depth 5 (uncapped, as the planner uses it) and plain Stockfish at 16k nodes.
'Forced win' = wrapper value >= 50,000 (mate, opponent without legal chess moves in
check, or king capture). Losing-minus-safe gap under: the bot's uncapped mean; capped
at +-3000; forced-win boards excluded; plain Stockfish.

    cd reports/v17 && ../../.venv/bin/python forced_win_check.py 6
"""
import gzip, json, sys, zlib
R = '/home/mrpotato/classes/6.7980/FogOfWar'
sys.path.insert(0, R); sys.path.insert(0, R + '/reports/v15'); sys.path.insert(0, R + '/reports/v17')
import chess
import numpy as np
import true_board_check as T


def run_game(args):
    path, items = args
    from sweep_v15 import CAP, SF, T as TEAM
    from tracker.cpp_tracker import CppTracker
    from bot.configs import for_method
    from bot.beliefs import make_weighter
    from bot.breadth import mixture_boards
    from bot.cpp_search import get_searcher
    from bot.sf_search import get_sf_searcher
    from bot.entry import set_endgame_terms, set_piece_exposure, set_kernel_toggles
    cfg = for_method('A', eval_mode='stockfish', sf_path=SF, belief_onnx=CAP)
    set_endgame_terms(cfg.endgame_terms > 0); set_piece_exposure(cfg.piece_exposure); set_kernel_toggles(cfg)
    sf = get_sf_searcher(SF, fallback=get_searcher(), threads=1, nodes_table=cfg.sf_nodes,
                         depth_cap=cfg.sf_depth_cap, fog=cfg.sf_fog, target_ms=cfg.sf_target_ms)
    by_ply = {it['ply']: it for it in items}
    d = json.load(gzip.open(path)); me = d['white'] == TEAM; fr = d['frames']; key = 'white' if me else 'black'
    tr = CppTracker(me, cap=100_000, seed=0, time_budget=1.5)
    W = make_weighter(CAP, me); W.topk = cfg.belief_topk > 0; W.topk_random = int(cfg.belief_topk_random)
    out = []
    if True:
        for p in range(len(fr) - 1):
            obs = fr[p][key]; tr.update(obs); W.observe(obs)
            if (p + 1) % 2 != (1 if me else 0):
                continue
            if p + 1 in by_ply:
                it = by_ply[p + 1]
                seed = zlib.crc32(f"{d['id']}{p}x".encode()); rng = np.random.default_rng(seed)
                allw = tr.worlds(); worlds, lw = allw, None
                if len(allw) > 1:
                    worlds, lw, _ = W.score_worlds(allw, np.random.default_rng(seed), max_scored=1536)
                cnt = {}
                for b in mixture_boards(worlds, lw, allw, 200, 0.0, rng):
                    cnt.setdefault(b.board_fen(), [b, 0])[1] += 1
                sf.new_turn()
                res = dict(it)
                for u, tag in ((it['chosen'], 'L'), (it['safe'], 'S')):
                    mv = chess.Move.from_uci(u); rows = []
                    for b, c in cnt.values():
                        y = b.copy(stack=False); y.turn = me
                        if not y.is_pseudo_legal(mv):
                            continue
                        y.push(mv)
                        wv = float(sf(y, me, 5))
                        pv = T.plain_sf(y, me, 16000)
                        rows.append((c, wv, pv))
                    res[tag] = rows
                out.append(res)
            tr.record_move(chess.Move.from_uci(fr[p + 1]['move'])); W.record_move(fr[p + 1]['move'])
    return out


def stats(rows):
    c = np.array([r[0] for r in rows], float); w = np.array([r[1] for r in rows]); p = np.array([np.nan if r[2] is None else r[2] for r in rows])
    big = w >= 50_000; c = c / c.sum()
    keep = ~big
    return {'uncapped': float(c @ w), 'capped': float(c @ np.clip(w, -3000, 3000)),
            'excl': float((c[keep] @ w[keep]) / c[keep].sum()) if keep.any() else np.nan,
            'plain': float(np.nansum(c * p) / c[~np.isnan(p)].sum()) if (~np.isnan(p)).any() else np.nan,
            'big': float(c[big].sum())}


if __name__ == '__main__':
    from multiprocessing import Pool
    from sweep_v15 import GAMES
    items = json.load(open(R + '/reports/v15/deep_check.json'))
    jobs = {}
    for it in items:
        jobs.setdefault(it['game'], []).append({'game': it['game'], 'ply': it['ply'], 'chosen': it['chosen'], 'safe': it['safe']})
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as pool:
        res = [x for ch in pool.map(run_game, [(f'{GAMES}/{g}.json.gz', it) for g, it in sorted(jobs.items())], chunksize=1) for x in ch]
    json.dump(res, open('forced_win_check.json', 'w'))
    S = [(stats(r['L']), stats(r['S'])) for r in res if r['L'] and r['S']]
    print(f'{len(S)} mistakes')
    bl = np.array([a['big'] for a, _ in S]); bs = np.array([b['big'] for _, b in S])
    print(f'share of belief boards scored as a FORCED WIN (>= 50,000): losing move median {np.median(bl):.1%}, mean {bl.mean():.1%}, '
          f'any in {np.mean(bl > 0):.0%} of cases;  safe move median {np.median(bs):.1%}, mean {bs.mean():.1%}, any in {np.mean(bs > 0):.0%}')
    p8 = 1 - (1 - bl) ** 8
    print(f'chance an 8-board sample contains >= 1 forced-win board for the losing move: median {np.median(p8):.0%}')
    print('losing minus safe gap (cp), median [share > -50]:')
    for k, lab in (('uncapped', "bot's wrapper, uncapped (what the planner averages)"), ('capped', "bot's wrapper, capped at +-3000"),
                   ('excl', "bot's wrapper, forced-win boards excluded"), ('plain', 'plain Stockfish 16k')):
        g = np.array([a[k] - b[k] for a, b in S]); g = g[np.isfinite(g)]
        print(f'   {lab:52s} {np.median(g):+8.0f}   [{np.mean(g > -50):.0%}]')
