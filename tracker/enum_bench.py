#!/usr/bin/env python3
"""Enumeration benchmark on real arena replays (P2, Dec 8).

Replays OUR side of downloaded arena games through the LIVE v17 tracker
pipeline (bot/entry.py order: weighter.observe -> set_prior when |S| >= 5000 ->
tracker.update with the park tier) and records, at every one of our decisions:

  S        live set size
  truth    is the true board in S (exact membership over ft_dump)
  upd_ms   wall time of the tracker updates since our last decision
  top      (with --score) is the truth among the top `score_cap` worlds by the
           capmark score — the set the planner actually samples from when
           |S| > score_cap (belief_topk 1.0)

Compare tracker builds with FOW_DLL=<path> (cpp_tracker.load honours it) or the
knobs below. Timings are wall-clock: compare variants under the same load.

    FOW_DLL=tracker/cpp/fowtrack_base.dll python tracker/enum_bench.py \
        --index ../FogOfWar/local_games/arena_ours/index.json --out base.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess
import numpy as np

MODEL = 'belief/B_capmark_int8.onnx'
PRIOR_MIN_S = 5000


def true_row(board):
    from tracker.cpp_tracker import NO_EP
    return np.array([board.pawns, board.knights, board.bishops, board.rooks, board.queens,
                     board.kings, board.occupied_co[chess.WHITE], board.castling_rights,
                     NO_EP if board.ep_square is None else board.ep_square, int(board.turn)],
                    dtype=np.uint64)


def dump(tracker):
    import ctypes
    n = tracker.size()
    buf = (ctypes.c_ulonglong * (11 * n))()
    tracker.lib.ft_dump(tracker.handle, buf, n)
    f = np.frombuffer(buf, dtype=np.uint64).reshape(n, 11)
    return f[:, [0, 1, 2, 3, 4, 5, 6, 8, 9, 10]]


def run_game(job):
    path, side, meta, a = job
    from referee import FowBoard
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import CapmarkWeighter
    import ctypes
    replay = json.loads(Path(path).read_text())
    frames = replay['frames']
    name = 'white' if side else 'black'
    tracker = CppTracker(side, cap=a['cap'], time_budget=a['budget'], park=a['park'])
    for k, v in a.get('extra', {}).items():   # optional C++ knobs: ft_<name>(handle, value)
        fn = getattr(tracker.lib, k)
        fn.argtypes = [ctypes.c_void_p, ctypes.c_double if isinstance(v, float) else ctypes.c_longlong]
        fn(tracker.handle, v)
    if a.get('cut'):
        m_, T_, f_, l_ = a['cut']
        tracker.lib.ft_set_cut.argtypes = [ctypes.c_void_p, ctypes.c_longlong, ctypes.c_double, ctypes.c_double, ctypes.c_double]
        tracker.lib.ft_set_cut(tracker.handle, int(m_), float(T_), float(f_), float(l_))
    weighter = CapmarkWeighter(MODEL, side)
    true = FowBoard()
    import ctypes
    rows, upd, events, was_in = [], 0.0, [], True
    st = (ctypes.c_longlong * 3)()
    for i in range(len(frames) - 1):
        obs = frames[i][name]
        weighter.observe(obs)
        if a['prior'] and tracker.size() >= a['prior_min']:
            tracker.set_prior(weighter.log_marginals(), keep_top=a['keep_top'])
        tracker.lib.ft_stats(tracker.handle, st); before = (st[0], st[1])
        n0 = tracker.size()
        t0 = time.perf_counter()
        tracker.update(obs)
        upd += time.perf_counter() - t0
        tracker.lib.ft_stats(tracker.handle, st)
        move = chess.Move.from_uci(frames[i + 1]['move'])
        f = dump(tracker)
        hit = np.nonzero((f == true_row(true)).all(axis=1))[0]
        now_in = bool(len(hit))
        if now_in != was_in:
            events.append({'ply': i, 'kind': 'lost' if was_in else 'back', 'S0': n0, 'S': int(len(f)),
                           'capped': st[0] > before[0], 'truncated': st[1] > before[1],
                           'emptied': tracker.stats.get('emptied', 0)})
        was_in = now_in
        if true.turn == side:
            row = {'ply': i, 'S': int(len(f)), 'truth': bool(len(hit)), 'upd_ms': upd * 1000}
            if a['score'] and len(hit) and len(f) > a['score_cap']:
                row['top'] = truth_in_top(weighter, tracker, side, int(hit[0]), a['score_cap'])
            rows.append(row)
            upd = 0.0
            weighter.record_move(move.uci())
            tracker.record_move(move)
        true.push(move)
    return {'game': Path(path).stem, 'side': 'w' if side else 'b', 'version': meta.get('our_version'),
            'result': meta.get('result'), 'rows': rows, 'events': events,
            'park': list(tracker.park_stats())}


def truth_in_top(weighter, tracker, side, ti, k):
    import ctypes
    n = tracker.size()
    buf = (ctypes.c_ulonglong * (11 * n))()
    tracker.lib.ft_dump(tracker.handle, buf, n)
    fields = np.frombuffer(buf, dtype=np.uint64).reshape(n, 11)
    lp = weighter.log_marginals()            # (64, 7)
    view = weighter.tracker.features()
    unseen = np.array([i for i, ch in enumerate(view.obs) if ch == '?'], dtype=np.int64)
    if len(unseen) == 0:
        return True
    occ = fields[:, 7] if side else fields[:, 6]  # THEIR occupancy (fields 6 = black? see dump order)
    cls = np.zeros((n, len(unseen)), dtype=np.int64)
    for j, sq in enumerate(unseen):
        b = np.uint64(1) << np.uint64(sq)
        mine = (occ & b) != 0
        for t in range(6):
            cls[:, j] += np.where(mine & ((fields[:, t] & b) != 0), t + 1, 0)
    s = lp[unseen[None, :], cls].sum(axis=1)
    return bool((s > s[ti]).sum() < k)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--versions', type=int, nargs='*', default=None)
    p.add_argument('--games', type=int, default=10_000)
    p.add_argument('--only', type=Path, default=None, help='json list of [id, side] to run')
    p.add_argument('--cap', type=int, default=100_000)
    p.add_argument('--budget', type=float, default=1.5)
    p.add_argument('--park', type=int, default=100_000)
    p.add_argument('--keep-top', type=float, default=0.85)
    p.add_argument('--prior-min', type=int, default=PRIOR_MIN_S)
    p.add_argument('--no-prior', action='store_true')
    p.add_argument('--score', action='store_true')
    p.add_argument('--score-cap', type=int, default=1536)
    p.add_argument('--extra', type=str, default='{}', help='json {ft_fn: value} C++ knobs')
    p.add_argument('--cut', type=str, default='', help='mode,T,floor,lambda for ft_set_cut')
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    a = {'cap': args.cap, 'budget': args.budget, 'park': args.park, 'keep_top': args.keep_top,
         'prior_min': args.prior_min, 'prior': not args.no_prior, 'score': args.score,
         'score_cap': args.score_cap, 'extra': json.loads(args.extra),
         'cut': [float(x) for x in args.cut.split(',')] if args.cut else None}
    index = json.loads(args.index.read_text())
    only = {tuple(x) for x in json.loads(args.only.read_text())} if args.only else None
    jobs = []
    for m in index:
        if args.versions and m['our_version'] not in args.versions:
            continue
        side = m['our_side'] == 'white'
        if only is not None and (m['id'], 'w' if side else 'b') not in only:
            continue
        jobs.append((str(args.index.parent / f"{m['id']}.json"), side, m, a))
    jobs = jobs[:args.games]
    t0 = time.time()
    out = []
    with mp.Pool(args.jobs) as pool:
        for r in pool.imap_unordered(run_game, jobs):
            out.append(r)
            print(f"{len(out)}/{len(jobs)} {r['game']} {r['side']} absent "
                  f"{sum(not x['truth'] for x in r['rows'])}/{len(r['rows'])} "
                  f"maxS {max((x['S'] for x in r['rows']), default=0)} {time.time() - t0:.0f}s", flush=True)
    args.out.write_text(json.dumps({'args': a, 'dll': os.environ.get('FOW_DLL', ''), 'games': out}))
    summarize(out)


def summarize(out):
    rows = [x for g in out for x in g['rows']]
    cap_rows = [x for x in rows if x['S'] >= 20_000]
    ms = np.array([x['upd_ms'] for x in rows])
    print(f"games {len(out)}  decisions {len(rows)}  truth absent {np.mean([not x['truth'] for x in rows]):.2%}"
          f"  (|S|>=20k: {np.mean([not x['truth'] for x in cap_rows]) if cap_rows else float('nan'):.2%} of {len(cap_rows)})"
          f"  games with any absence {np.mean([any(not x['truth'] for x in g['rows']) for g in out]):.1%}")
    print(f"update ms per decision: mean {ms.mean():.0f}  p90 {np.percentile(ms, 90):.0f}  max {ms.max():.0f}")
    top = [x['top'] for x in rows if 'top' in x]
    if top:
        print(f"truth in top-score set when |S| > score_cap and truth in S: {np.mean(top):.1%} of {len(top)}")


if __name__ == '__main__':
    main()
