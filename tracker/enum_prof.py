"""Per-update profile of the C++ tracker on one arena game (needs ft_prof)."""
import ctypes, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import chess
from tracker.cpp_tracker import CppTracker
from bot.beliefs import CapmarkWeighter
path, side = sys.argv[1], sys.argv[2] == 'w'
budget = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
frames = json.loads(Path(path).read_text())['frames']
name = 'white' if side else 'black'
t = CppTracker(side, cap=100_000, time_budget=budget, park=100_000)
t.lib.ft_prof.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
w = CapmarkWeighter('belief/B_capmark_int8.onnx', side)
prev = [0.0] * 8
turn = True
for i in range(len(frames) - 1):
    obs = frames[i][name]
    w.observe(obs)
    if t.size() >= 5000:
        t.set_prior(w.log_marginals(), keep_top=0.85)
    n0 = t.size()
    t0 = time.perf_counter(); t.update(obs); dt = time.perf_counter() - t0
    buf = (ctypes.c_double * 8)(); t.lib.ft_prof(t.handle, buf); cur = list(buf)
    d = [a - b for a, b in zip(cur, prev)]; prev = cur
    if d[0] > 0 and dt > 0.1:
        print(f"ply {i:3} in {n0:6} -> out {t.size():6}  upd {dt*1000:6.0f}ms  gen {d[1]*1000:6.0f}ms  cut {d[2]*1000:5.0f}ms  "
              f"children {d[3]:9.0f}  parents {d[5]:.0f}/{d[6]:.0f}  park {t.park_stats()[4]}")
    mv = chess.Move.from_uci(frames[i + 1]['move'])
    if turn == side:
        w.record_move(mv.uci()); t.record_move(mv)
    turn = not turn
