"""Why doesn't v15's risk term stop avoidable losses? Instrumented re-run.

Positions: where the v15_r1 or v14 arm of sweep_v15.jsonl chose an avoidable losing
move (true-board net <= -2 while some move had net > -2). v15_r1 is re-run there with
boardeval choose() and bot.breadth.BreadthPass wrapped to capture:
  - v15's downside estimate (cp) for every allowed move (its risk penalty, weight 1)
  - the deciding choose() call: candidates, per-world value matrix (penalties already
    subtracted), aggregate scores
Then per case: did a truly safe move reach the deciding call; v15's risk estimate for
the chosen move (detection) vs the score gap it would have had to overturn (swamping);
spread of the chosen move's values across worlds.

    cd reports/v15 && ../../.venv/bin/python why_risk.py 7
"""
import dataclasses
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
NET = [np.asarray(r['true']) for r in json.load(open(R + '/data/danger_test.json'))]


def avoidable(key, u):
    i = IDX[key]
    if u not in MV[i]:
        return False
    return bool(NET[i][MV[i].index(u)] <= -2 and NET[i].max() > -2)


def run_game(args):
    path, plies = args
    import bot.breadth as BR
    import bot.planner as PL
    from sweep_v15 import CAP, SF, T
    from tracker.cpp_tracker import CppTracker
    from bot.configs import for_method
    from bot.beliefs import make_weighter
    from bot.entry import add_plausibility, set_endgame_terms, set_piece_exposure, set_kernel_toggles
    from bot.opening_prior import add_opening_prior
    from bot.capture_risk import capture_risk_penalties
    from referee import FowBoard
    cap = {}
    orig_choose, orig_bp = PL.choose, BR.BreadthPass

    def choose(moves, values, **kw):
        mv, dg = orig_choose(moves, values, **kw)
        v = np.asarray(values, float)
        w = kw.get('weights')
        w = np.ones(v.shape[1]) if w is None or np.ndim(w) == 0 else np.asarray(w, float)
        cap.setdefault('calls', []).append((list(moves), v, w, mv, dg))
        return mv, dg

    class BP(orig_bp):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            cap.setdefault('bp', self)

    PL.choose, BR.BreadthPass = choose, BP
    cfg = for_method('A', eval_mode='stockfish', sf_path=SF, belief_onnx=CAP)
    set_endgame_terms(cfg.endgame_terms > 0); set_piece_exposure(cfg.piece_exposure); set_kernel_toggles(cfg)
    c15 = dataclasses.replace(cfg, v15=1.0, v15_risk=1.0)
    d = json.load(gzip.open(path)); me = d['white'] == T; fr = d['frames']; key = 'white' if me else 'black'; ci = 0 if me else 1
    tr = CppTracker(me, cap=100_000, seed=0, time_budget=1.5)
    W = make_weighter(CAP, me); W.topk = cfg.belief_topk > 0; W.topk_random = int(cfg.belief_topk_random)
    fb = FowBoard(); out = []
    for p in range(len(fr) - 1):
        if p > 0:
            fb.push(chess.Move.from_uci(fr[p]['move']))
        obs = fr[p][key]; tr.update(obs); W.observe(obs)
        if (p + 1) % 2 != (1 if me else 0):
            continue
        played = fr[p + 1]['move']
        if p + 1 in plies:
            legal = tr.legal_moves(); seed = zlib.crc32(f"{d['id']}{p}".encode())
            spent = fr[p]['clocks'][ci] - fr[p + 1]['clocks'][ci] + 2.0; bud = max(0.3, spent / 2.5)
            worlds = tr.worlds(); allw = worlds; lw = None
            if len(worlds) > 1:
                worlds, lw, _ = W.score_worlds(worlds, np.random.default_rng(seed), max_scored=1536)
            if lw is not None and cfg.plaus_temp > 0: lw = add_plausibility(lw, worlds, me, cfg)
            if cfg.opening_prior > 0 and len(worlds) > 1:
                lw = add_opening_prior(lw if lw is not None else np.zeros(len(worlds)), worlds, p, cfg.opening_alpha)
            crisk = capture_risk_penalties(obs, me, legal, worlds, cfg.capture_risk) if cfg.capture_risk > 0 else {}
            cap.clear()
            ch, dg = PL.plan_move(worlds, legal, me, c15, bud, np.random.default_rng(seed),
                                  danger_index=0 if tr.danger() else None, log_weights=lw,
                                  extra_penalties=dict(crisk), ply=p, all_worlds=allw)
            k = (d['id'], p + 1); i = IDX[k]
            net = {u: float(NET[i][j]) for j, u in enumerate(MV[i])}
            bp = cap.get('bp')
            down = {mv.uci(): float(x) for mv, x in zip(bp.moves, bp.down)} if bp is not None else {}
            # deciding call: the last choose() whose result is the final move
            dec = next((c for c in reversed(cap.get('calls', [])) if c[3] == ch), None)
            row = {'game': d['id'], 'ply': p + 1, 'chosen': ch, 'avoidable': avoidable(k, ch), 'net': net, 'down': down,
                   'crisk': {mv.uci(): float(v) for mv, v in crisk.items()}}
            if dec is not None:
                moves, vals, wts, _, cd = dec
                row['final'] = {'moves': moves, 'scores': [float(x) for x in cd['scores']],
                                'mean': [float(x) for x in (vals @ (wts / wts.sum()))],
                                'std': [float(x) for x in np.sqrt(((vals - (vals @ (wts / wts.sum()))[:, None]) ** 2) @ (wts / wts.sum()))],
                                'min': [float(x) for x in vals.min(1)], 'max': [float(x) for x in vals.max(1)],
                                'big': [float(np.mean(np.abs(v) >= 2000)) for v in vals], 'n_worlds': int(vals.shape[1])}
            out.append(row)
        tr.record_move(chess.Move.from_uci(played)); W.record_move(played)
    PL.choose, BR.BreadthPass = orig_choose, orig_bp
    return out


def summarise(rows):
    A = [r for r in rows if r['avoidable'] and 'final' in r]
    print(f'{len(rows)} positions re-run; v15 (risk 1) chose an avoidable losing move in {sum(r["avoidable"] for r in rows)}; analysed {len(A)}\n')
    in_final, gaps, pd, det, std_c, big_c, rel = 0, [], [], [], [], [], []
    for r in A:
        F = r['final']; c = F['moves'].index(r['chosen'])
        safe = [j for j, u in enumerate(F['moves']) if r['net'].get(u, -99) > -2]
        det.append(r['down'].get(r['chosen'], np.nan))
        std_c.append(F['std'][c]); big_c.append(F['big'][c])
        if safe:
            in_final += 1
            s = max(safe, key=lambda j: F['scores'][j])
            gaps.append(F['scores'][c] - F['scores'][s])
            pd.append(r['down'].get(r['chosen'], 0) - r['down'].get(F['moves'][s], 0))
    n = len(A)
    det = np.array(det)
    print(f'1. a truly safe move reached the deciding comparison in {in_final}/{n} cases ({in_final / max(1, n):.0%})')
    print(f'   deciding comparison: median {np.median([len(r["final"]["moves"]) for r in A]):.0f} candidates over '
          f'{np.median([r["final"]["n_worlds"] for r in A]):.0f} boards')
    print(f'2. v15 risk estimate (downside, cp) for the chosen losing move: median {np.nanmedian(det):.0f}; '
          f'< 25cp (v15 thought it safe) in {np.mean(det < 25):.0%}, >= 100cp in {np.mean(det >= 100):.0%}')
    if gaps:
        gaps, pd = np.array(gaps), np.array(pd)
        print(f'3. when a safe move was there: chosen beat the best safe move by median {np.median(gaps):.0f} cp '
              f'(aggregate score, risk already included); extra risk penalty the chosen move carried: median {np.median(pd):.0f} cp')
        print(f'   penalty would need to be x{np.median(gaps / np.maximum(pd, 1) + 1):.1f} (median) to flip the choice; '
              f'gap < 100cp in {np.mean(gaps < 100):.0%}, > 500cp in {np.mean(gaps > 500):.0%}')
    print(f'4. chosen move\'s value spread across boards: median std {np.median(std_c):.0f} cp; '
          f'boards with |value| >= 2000cp (mate/king scores): median {np.median(big_c):.0%}, any in {np.mean(np.array(big_c) > 0):.0%} of cases')
    print('\nexamples:')
    for r in A[:8]:
        F = r['final']; c = F['moves'].index(r['chosen'])
        safe = [j for j, u in enumerate(F['moves']) if r['net'].get(u, -99) > -2]
        s = max(safe, key=lambda j: F['scores'][j]) if safe else None
        print(f"   {r['game']} ply {r['ply']}: chose {r['chosen']} (true net {r['net'][r['chosen']]:+.0f}, risk {r['down'].get(r['chosen'], 0):.0f}cp, "
              f"score {F['scores'][c]:.0f}, mean {F['mean'][c]:.0f}, std {F['std'][c]:.0f}, min {F['min'][c]:.0f}, max {F['max'][c]:.0f}) "
              + (f"vs safe {F['moves'][s]} (net {r['net'][F['moves'][s]]:+.0f}, risk {r['down'].get(F['moves'][s], 0):.0f}cp, score {F['scores'][s]:.0f})"
                 if s is not None else f"no safe move among {F['moves']}"))


if __name__ == '__main__':
    from multiprocessing import Pool
    from sweep_v15 import GAMES
    if len(sys.argv) > 2 and sys.argv[2] == '--summary':
        summarise(json.load(open('why_risk.json'))); sys.exit()
    rows = [json.loads(l) for l in open('sweep_v15.jsonl')]
    want = {}
    for r in rows:
        k = (r['game'], r['ply'])
        if k in IDX and (avoidable(k, r['v15_r1']) or avoidable(k, r['v14'])):
            want.setdefault(r['game'], set()).add(r['ply'])
    jobs = [(f'{GAMES}/{g}.json.gz', ps) for g, ps in sorted(want.items())]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 7) as pool:
        out = [x for chunk in pool.map(run_game, jobs, chunksize=1) for x in chunk]
    json.dump(out, open('why_risk.json', 'w'))
    summarise(out)
