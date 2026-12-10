#!/usr/bin/env python3
"""Branch-and-bound expansion (ft_set_bnb) soundness on capped arena games:
every update, (1) the delta-scored prior equals prior_score and the hidden-move
shortcut never admits an inconsistent child (bnb=2 audit counter == 0), and
(2) sampled worlds reproduce the observation under the referee's rule.

    python tracker/test_enum_bnb.py --index ../FogOfWar/local_games/arena_ours/index.json --games 12
"""
import argparse, ctypes as C, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import chess
from referee import observation
from tracker.cpp_tracker import CppTracker
from bot.beliefs import CapmarkWeighter

ap = argparse.ArgumentParser()
ap.add_argument('--index', required=True); ap.add_argument('--games', type=int, default=12)
ap.add_argument('--cap', type=int, default=100_000)
a = ap.parse_args()
ix = [m for m in json.loads(Path(a.index).read_text())][:a.games]
checked = 0
for m in ix:
    side = m['our_side'] == 'white'; name = 'white' if side else 'black'
    frames = json.loads((Path(a.index).parent / f"{m['id']}.json").read_text())['frames']
    t = CppTracker(side, cap=a.cap, time_budget=1.5, park=100_000)
    t.lib.ft_set_bnb.argtypes = [C.c_void_p, C.c_longlong]; t.lib.ft_set_bnb(t.handle, 2)
    t.lib.ft_bnb_stats.argtypes = [C.c_void_p, C.POINTER(C.c_longlong)]
    w = CapmarkWeighter('belief/B_capmark_int8.onnx', side)
    turn = True
    for i in range(len(frames) - 1):
        obs = frames[i][name]; w.observe(obs)
        if t.size() >= 5000: t.set_prior(w.log_marginals(), keep_top=0.85)
        t.update(obs)
        ws = t.worlds()
        if len(ws) and t.stats.get('fallback', 0) == 0:
            for j in random.Random(i).sample(range(len(ws)), min(20, len(ws))):
                assert observation(ws[j], side) == obs, f"{m['id']} ply {i}: unsound world {ws[j].fen()}"
            checked += 1
        mv = chess.Move.from_uci(frames[i + 1]['move'])
        if turn == side:
            w.record_move(mv.uci()); t.record_move(mv)
        turn = not turn
    b = (C.c_longlong * 3)(); t.lib.ft_bnb_stats(t.handle, b)
    assert b[2] == 0, f"{m['id']}: score/shortcut audit failures {b[2]}"
print(f'ok: bnb sound on {checked} updates of {len(ix)} games (scores exact, shortcut never wrong)')
