"""Two pre-build checks (measurements only), same positions and candidate moves for
every scoring method; each method's pick is graded by Stockfish on the true board.

Positions
  mistakes: the 30 real mistakes of reports/v15/deep_check.json (chosen losing move
            vs best safe move)
  good:     100 positions from reports/v17/sweep_v17.jsonl where the v17 arm's
            verification ran and its v14-stage incumbent was good (Stockfish regret
            < 50cp, not an avoidable loss); candidates = that run's finalists
Boards: 200 belief-weighted draws (deduplicated, weighted by count); 8-board baseline
= the first 8 draws (as v14 samples).

Methods
  M0  8 boards, Stockfish depth 5, mean                (approximates v14's sample)
  M1  200 boards, capture check only (quiescence net)
  M2  200 boards, Stockfish depth 3 (v14 round depth, 4000 nodes)
  M3  200 boards, Stockfish depth 5 (v14 deep-stage depth, 16000 nodes)
  M4  failure-weighted (Check 1): q = share of the 200 boards where the move loses
      >= 2 pawns (capture check), calibrated by the measured predicted->actual map for
      v14's picks; score = (1-q) mean depth-5 value on <= 8 'ok' boards
      + q mean depth-5 value on <= 8 'fail' boards (heaviest by draw count)
  M4r same with uncalibrated q

    cd reports/v17 && ../../.venv/bin/python checks.py 6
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

z = np.load(R + '/data/rank_v14.npz')
nm = z['n_moves']; off = np.concatenate([[0], np.cumsum(nm)])
IDX = {(str(g), int(p)): i for i, (g, p) in enumerate(zip(z['game'], z['ply']))}
MV = [list(z['moves'][off[i]:off[i + 1]]) for i in range(len(nm))]
SF = [z['sf'][off[i]:off[i + 1]] for i in range(len(nm))]
NET = [np.asarray(r['true']) for r in json.load(open(R + '/data/danger_test.json'))]
# predicted (belief exposure) -> actual loss rate for v14's chosen moves (value/belief_exposure.py)
CAL_EDGES = [0.0, 0.02, 0.10, 0.30, 0.50, 1.01]
CAL_RATE = [0.08, 0.18, 0.35, 0.48, 0.77]


def calibrate(q):
    for lo, hi, r in zip(CAL_EDGES[:-1], CAL_EDGES[1:], CAL_RATE):
        if lo <= q < hi:
            return max(q, r) if q > 0 else r * 0.5   # never below the raw estimate
    return q


def regret(key, u):
    i = IDX[key]
    return float(min(3000, max(0, SF[i].max() - SF[i][MV[i].index(u)])))


def avoidable(key, u):
    i = IDX[key]
    return bool(NET[i][MV[i].index(u)] <= -2 and NET[i].max() > -2)


def positions():
    out = []
    for r in json.load(open(R + '/reports/v15/deep_check.json')):
        out.append({'group': 'mistakes', 'game': r['game'], 'ply': r['ply'], 'cands': [r['chosen'], r['safe']], 'ref': r['chosen']})
    rows = [json.loads(l) for l in open(R + '/reports/v17/sweep_v17.jsonl')]
    rng = np.random.default_rng(0)
    pool = []
    for r in rows:
        v = r.get('v17_verify')
        if not v or r['S'] <= 1:
            continue
        k = (r['game'], r['ply']); inc = v['finalists'][0]
        if all(u in MV[IDX[k]] for u in v['finalists']) and regret(k, inc) < 50 and not avoidable(k, inc):
            pool.append({'group': 'good', 'game': r['game'], 'ply': r['ply'], 'cands': v['finalists'], 'ref': inc})
    out += [pool[int(i)] for i in rng.choice(len(pool), min(100, len(pool)), replace=False)]
    return out


def run_game(args):
    path, items = args
    from sweep_v15 import CAP, SF as SFBIN, T
    from tracker.cpp_tracker import CppTracker
    from bot.configs import for_method
    from bot.beliefs import make_weighter
    from bot.entry import set_endgame_terms, set_piece_exposure, set_kernel_toggles
    from bot.breadth import mixture_boards
    from bot.cpp_search import get_searcher
    from bot.sf_search import get_sf_searcher
    from value.loss_anatomy import net_of
    cfg = for_method('A', eval_mode='stockfish', sf_path=SFBIN, belief_onnx=CAP)
    set_endgame_terms(cfg.endgame_terms > 0); set_piece_exposure(cfg.piece_exposure); set_kernel_toggles(cfg)
    sf = get_sf_searcher(SFBIN, fallback=get_searcher(), threads=1, nodes_table=cfg.sf_nodes,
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
            seed = zlib.crc32(f"{d['id']}{p}x".encode()); rng = np.random.default_rng(seed)
            allw = tr.worlds(); worlds, lw = allw, None
            if len(allw) > 1:
                worlds, lw, _ = W.score_worlds(allw, np.random.default_rng(seed), max_scored=1536)
            draws = mixture_boards(worlds, lw, allw, 200, 0.0, rng)       # belief-weighted, with replacement
            keyed = {}
            for b in draws:
                k = b.board_fen()
                if k not in keyed:
                    keyed[k] = [b, 0]
                keyed[k][1] += 1
            uniq = sorted(keyed.values(), key=lambda t: -t[1])
            boards = [b for b, _ in uniq]; wts = np.array([c for _, c in uniq], float)
            first8 = {}
            for b in draws[:8]:
                first8[b.board_fen()] = first8.get(b.board_fen(), 0) + 1
            sf.new_turn()
            res = dict(it, S=len(allw), distinct=len(boards), m={})
            for u in it['cands']:
                mv = chess.Move.from_uci(u)
                qn, d3, d5, legal = [], [], [], []
                for b in boards:
                    x = b.copy(stack=False); x.turn = me
                    if not x.is_pseudo_legal(mv):
                        legal.append(False); qn.append(np.nan); d3.append(np.nan); d5.append(np.nan); continue
                    legal.append(True)
                    qn.append(net_of(x, mv, me)[0])
                    y = x.copy(stack=False); y.push(mv)
                    d3.append(float(np.clip(sf(y, me, 3), -3000, 3000)))
                    d5.append(float(np.clip(sf(y, me, 5), -3000, 3000)))
                qn, d3, d5, legal = map(np.array, (qn, d3, d5, legal))
                w = wts * legal
                mean = lambda v, ww: float(np.nansum(v * ww) / ww.sum()) if ww.sum() > 0 else float('nan')
                w8 = np.array([first8.get(b.board_fen(), 0) for b in boards], float) * legal
                fail = legal & (qn <= -2)
                q = float(w[fail].sum() / w.sum()) if w.sum() > 0 else 0.0
                ok_idx = [j for j in range(len(boards)) if legal[j] and not fail[j]][:8]
                fail_idx = [j for j in range(len(boards)) if fail[j]][:8]
                v_ok = mean(d5[ok_idx], wts[ok_idx]) if ok_idx else float('nan')
                v_fail = mean(d5[fail_idx], wts[fail_idx]) if fail_idx else float('nan')

                def fw(qq):
                    if not fail_idx:
                        return v_ok
                    if not ok_idx:
                        return v_fail
                    return (1 - qq) * v_ok + qq * v_fail
                res['m'][u] = {'M0': mean(d5, w8), 'M1': mean(qn, w), 'M2': mean(d3, w), 'M3': mean(d5, w),
                               'M4': fw(calibrate(q)), 'M4r': fw(q), 'q': q}
            out.append(res)
        tr.record_move(chess.Move.from_uci(fr[p + 1]['move'])); W.record_move(fr[p + 1]['move'])
    return out


def summarise(res):
    methods = (('M0', '8 boards, depth 5 (like v14)'), ('M1', '200 boards, capture check only'),
               ('M2', '200 boards, depth 3'), ('M3', '200 boards, depth 5'),
               ('M4', 'failure-weighted, calibrated q'), ('M4r', 'failure-weighted, raw q'))
    for grp, lab in (('mistakes', 'keeps the losing move'), ('good', 'switches away from the good move')):
        S = [r for r in res if r['group'] == grp]
        print(f'\n== {grp} (n={len(S)}): share where the method {lab}; Stockfish regret of its pick; avoidable-loss picks')
        for m, name in methods:
            picks = []
            for r in S:
                sc = {u: r['m'][u][m] for u in r['cands'] if np.isfinite(r['m'][u][m])}
                if not sc:
                    picks.append(r['ref']); continue
                picks.append(max(sc, key=sc.get))
            k = [(r['game'], r['ply']) for r in S]
            ref = np.mean([p == r['ref'] for p, r in zip(picks, S)])
            share = ref if grp == 'mistakes' else 1 - ref
            print(f'   {m:4s} {name:34s} {share:6.0%}   regret {np.mean([regret(kk, p) for kk, p in zip(k, picks)]):5.0f}cp   '
                  f'avoidable {np.mean([avoidable(kk, p) for kk, p in zip(k, picks)]):5.0%}')
    S = [r for r in res if r['group'] == 'mistakes']
    print(f"\nmistakes: q (share of boards where the move loses >= 2) chosen losing move median "
          f"{np.median([r['m'][r['cands'][0]]['q'] for r in S]):.0%} vs safe move {np.median([r['m'][r['cands'][1]]['q'] for r in S]):.0%}")
    for m in ('M1', 'M2', 'M3'):
        g = [r['m'][r['cands'][0]][m] - r['m'][r['cands'][1]][m] for r in S]
        print(f'   {m} losing-minus-safe gap: median {np.nanmedian(g):+.0f}')


if __name__ == '__main__':
    from multiprocessing import Pool
    from sweep_v15 import GAMES
    if len(sys.argv) > 2 and sys.argv[2] == '--summary':
        summarise(json.load(open('checks.json'))); sys.exit()
    P = positions()
    jobs = {}
    for it in P:
        jobs.setdefault(it['game'], []).append(it)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as pool:
        res = [x for chunk in pool.map(run_game, [(f'{GAMES}/{g}.json.gz', it) for g, it in sorted(jobs.items())], chunksize=1) for x in chunk]
    json.dump(res, open('checks.json', 'w'))
    summarise(res)
