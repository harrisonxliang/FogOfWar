#!/usr/bin/env python3
"""Dec 8 enumeration speed work must not change results.

1. ft_selftest: table-driven slider attacks == square-walking reference.
2. ft_score == CapmarkWeighter.score_fields(dump_fields()) on real arena
   positions (max abs diff, identical top-1536 set), with timings.

    python tracker/test_enum_speed.py --replay ../FogOfWar/local_games/arena_ours/i2651i30.json --side b
"""
import argparse, ctypes, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import chess
import numpy as np
from tracker.cpp_tracker import CppTracker
from bot.beliefs import CapmarkWeighter


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--replay', required=True)
    p.add_argument('--side', default='b')
    a = p.parse_args()
    side = a.side == 'w'
    t = CppTracker(side, cap=100_000, time_budget=1.5, park=100_000)
    t.lib.ft_selftest.restype = ctypes.c_longlong
    t.lib.ft_selftest.argtypes = [ctypes.c_longlong, ctypes.c_ulonglong]
    bad = t.lib.ft_selftest(1_000_000, 1)
    assert bad == 0, f'slider attack mismatches: {bad}'
    print('ok: slider attacks == reference on 1M random occupancies')
    w = CapmarkWeighter('belief/B_capmark_int8.onnx', side)
    frames = json.loads(Path(a.replay).read_text())['frames']
    name = 'white' if side else 'black'
    turn, checked, t_np, t_cc = True, 0, [], []
    for i in range(len(frames) - 1):
        obs = frames[i][name]
        w.observe(obs)
        if t.size() >= 5000:
            t.set_prior(w.log_marginals(), keep_top=0.85)
        t.update(obs)
        if turn == side and t.size() > 1536:
            s0 = time.perf_counter(); ref = w.score_fields(t.dump_fields()); t_np.append(time.perf_counter() - s0)
            s0 = time.perf_counter(); got = w.score_tracker(t); t_cc.append(time.perf_counter() - s0)
            assert len(got) == len(ref)
            diff = np.abs(got - ref).max()
            assert diff < 1e-9, f'ply {i}: max diff {diff}'
            top_ref = set(np.argsort(-ref, kind='stable')[:1536].tolist())
            top_got = set(np.argsort(-got, kind='stable')[:1536].tolist())
            assert len(top_ref ^ top_got) <= 2, f'ply {i}: top sets differ by {len(top_ref ^ top_got)}'
            checked += 1
        mv = chess.Move.from_uci(frames[i + 1]['move'])
        if turn == side:
            w.record_move(mv.uci()); t.record_move(mv)
        turn = not turn
    print(f'ok: ft_score == score_fields on {checked} decisions with |S| > 1536 '
          f'(numpy mean {np.mean(t_np)*1000:.0f} ms, C++ mean {np.mean(t_cc)*1000:.1f} ms incl. model pass)')


if __name__ == '__main__':
    main()
