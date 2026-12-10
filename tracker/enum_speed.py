"""Uncapped, untimed tracker throughput on arena games (compare builds with FOW_DLL)."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import chess
from tracker.cpp_tracker import CppTracker
ix = json.loads(Path(sys.argv[1]).read_text())[:int(sys.argv[2])]
stop = 400_000
tot, worlds = 0.0, 0
for m in ix:
    side = m['our_side'] == 'white'; name = 'white' if side else 'black'
    frames = json.loads((Path(sys.argv[1]).parent / f"{m['id']}.json").read_text())['frames']
    t = CppTracker(side, cap=0, time_budget=0.0); turn = True
    for i in range(len(frames) - 1):
        t0 = time.perf_counter(); t.update(frames[i][name]); tot += time.perf_counter() - t0
        worlds += t.size()
        if t.size() > stop: break
        mv = chess.Move.from_uci(frames[i + 1]['move'])
        if turn == side: t.record_move(mv)
        turn = not turn
print(f'{tot:.2f} s total, {worlds / tot / 1e6:.2f} M output worlds/s')
