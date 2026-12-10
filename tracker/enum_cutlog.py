#!/usr/bin/env python3
"""Cut log for offline cut-rule tuning (P2, Dec 8). Replays capped arena games
with the live v17 policy deciding survivors and, at every prior cut where the
true board is among the children, saves: N children, cap, the truth's (prior,
path weight) and a uniform sample of 20k children's (prior, weight).
    FOW_DLL=tracker/cpp/fowtrack_cutlog.dll python tracker/enum_cutlog.py --mode 1 --out data/enum/cutlog1.npz
"""
import argparse, ctypes as C, json, sys
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
D = Path('../FogOfWar/local_games/arena_ours')


def one(job):
    gid, sd, mode, tau = job
    import chess
    from tracker.cpp_tracker import CppTracker, fields_from_board
    from bot.beliefs import CapmarkWeighter
    from referee import FowBoard
    side = sd == 'w'; name = 'white' if side else 'black'
    frames = json.loads((D / f'{gid}.json').read_text())['frames']
    t = CppTracker(side, cap=100_000, time_budget=1.5, park=100_000)
    L = t.lib
    L.ft_set_probe.argtypes = [C.c_void_p, C.POINTER(C.c_ulonglong)]
    L.ft_probe.argtypes = [C.c_void_p, C.POINTER(C.c_double)]
    L.ft_probe_sample.restype = C.c_longlong
    L.ft_probe_sample.argtypes = [C.c_void_p, C.POINTER(C.c_float), C.c_longlong]
    L.ft_set_weight_mode.argtypes = [C.c_void_p, C.c_longlong]; L.ft_set_weight_mode(t.handle, mode)
    L.ft_set_weight_tau.argtypes = [C.c_void_p, C.c_double]; L.ft_set_weight_tau(t.handle, tau)
    w = CapmarkWeighter('belief/B_capmark_int8.onnx', side)
    true = FowBoard(); cuts = []
    buf = (C.c_float * 40002)()
    for i in range(len(frames) - 1):
        obs = frames[i][name]; w.observe(obs)
        if t.size() >= 5000: t.set_prior(w.log_marginals(), keep_top=0.85)
        L.ft_set_probe(t.handle, fields_from_board(true))
        t.update(obs)
        pr = (C.c_double * 8)(); L.ft_probe(t.handle, pr)
        if pr[0] > 0 and pr[1] > 0:
            k = L.ft_probe_sample(t.handle, buf, 40002)
            a = np.frombuffer(buf, dtype=np.float32, count=k).reshape(-1, 2).copy()
            cuts.append({'game': gid, 'side': sd, 'ply': i, 'n': int(pr[0]), 'cut': int(pr[3]),
                         'truth': a[0], 'sample': a[1:], 'rank_prior': int(pr[2])})
        mv = chess.Move.from_uci(frames[i + 1]['move'])
        if true.turn == side:
            w.record_move(mv.uci()); t.record_move(mv)
        true.push(mv)
    return cuts


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', type=int, default=1); ap.add_argument('--tau', type=float, default=100.0)
    ap.add_argument('--games', type=int, default=121); ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    games = json.load(open('data/enum/capgames.json'))[:a.games]
    with Pool(a.jobs) as p:
        res = [c for r in p.imap_unordered(one, [(g, s, a.mode, a.tau) for g, s in games]) for c in r]
    np.savez_compressed(a.out, meta=json.dumps([{k: v for k, v in c.items() if k not in ('truth', 'sample')} for c in res]),
                        truth=np.stack([c['truth'] for c in res]),
                        sample=np.stack([np.resize(c['sample'], (20000, 2)) for c in res]))
    print(f'{len(res)} cuts saved to {a.out}')
