#!/usr/bin/env python3
"""Per-update trace of one arena game: expansion time, |S|, truth in S.
    python tracker/enum_trace.py GAME.json w|b [--bnb 0|1|2] [--cap N] [--budget S]"""
import argparse, ctypes as C, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import chess
from tracker.cpp_tracker import CppTracker
from bot.beliefs import CapmarkWeighter
from tracker.enum_bench import true_row, dump
from referee import FowBoard

ap = argparse.ArgumentParser()
ap.add_argument('game'); ap.add_argument('side')
ap.add_argument('--bnb', type=int, default=0); ap.add_argument('--cap', type=int, default=100_000)
ap.add_argument('--budget', type=float, default=1.5); ap.add_argument('--merge', type=int, default=0)
ap.add_argument('--quiet', action='store_true')
a = ap.parse_args()
side = a.side == 'w'
frames = json.load(open(a.game))['frames']; name = 'white' if side else 'black'
t = CppTracker(side, cap=a.cap, time_budget=a.budget, park=100_000)
L = t.lib
L.ft_prof.argtypes = [C.c_void_p, C.POINTER(C.c_double)]
L.ft_bnb_stats.argtypes = [C.c_void_p, C.POINTER(C.c_longlong)]
L.ft_set_bnb.argtypes = [C.c_void_p, C.c_longlong]; L.ft_set_bnb(t.handle, a.bnb)
L.ft_set_park_merge.argtypes = [C.c_void_p, C.c_longlong]; L.ft_set_park_merge(t.handle, a.merge)
def prof():
    b = (C.c_double * 8)(); L.ft_prof(t.handle, b); return list(b)
w = CapmarkWeighter('belief/B_capmark_int8.onnx', side)
true = FowBoard(); absent = tot = 0; tsum = esum = 0.0
for i in range(len(frames) - 1):
    obs = frames[i][name]; w.observe(obs)
    if t.size() >= 5000: t.set_prior(w.log_marginals(), keep_top=0.85)
    p0 = prof(); n0 = t.size(); t0 = time.perf_counter(); t.update(obs); dt = time.perf_counter() - t0; p1 = prof()
    ex = (p1[7] - p0[7]) if a.bnb else (p1[1] - p0[1])  # bnb: live expand only; plain: includes parked
    tsum += dt; esum += ex
    f = dump(t); inS = bool((f == true_row(true)).all(axis=1).any())
    if not a.quiet and (dt > 0.15 or not inS):
        print(f'ply {i:3} {n0:6} -> {t.size():6}  upd {dt*1000:5.0f} ms  expand {ex*1000:5.0f} ms  truth {inS}')
    mv = chess.Move.from_uci(frames[i + 1]['move'])
    if true.turn == side:
        absent += not inS; tot += 1
        w.record_move(mv.uci()); t.record_move(mv)
    true.push(mv)
b = (C.c_longlong * 3)(); L.ft_bnb_stats(t.handle, b)
bp = (C.c_double * 6)(); L.ft_bnb_prof.argtypes = [C.c_void_p, C.POINTER(C.c_double)]; L.ft_bnb_prof(t.handle, bp)
print('bnb phases s (cands, head, uniform), builds (head, uniform), events:', [round(x, 2) for x in bp])
print(f'absent {absent}/{tot}  update s {tsum:.1f}  expand s {esum:.1f}  bnb cands/built/score_bad {list(b)}  park {t.park_stats()}')
