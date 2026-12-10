"""Are our board weights calibrated? On real decisions of a logged bot, for every (enemy piece type,
hidden square) the weight share of our root boards that put that piece there is a forecast;
the true board says whether it came true. Grouped by forecast, a calibrated weighting comes
true as often as forecast. Split by whether that piece was SEEN on that square in our last 5
observations. Usage: calib_check.py <games dir> <candidate>"""
import json, glob, sys
from pathlib import Path
from multiprocessing import Pool
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
SYM = 'PNBRQK'


def run(args):
    path, cand = args
    import chess
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import make_weighter
    from gt.relax_tracker import RelaxStream
    import gt.lean as L
    g = json.loads(Path(path).read_text()); side = g['white_name'] == cand
    key = 'white' if side else 'black'; fr = g['frames']
    enemy = (lambda c: c.islower()) if side else (lambda c: c.isupper())
    tr = CppTracker(side, cap=100_000, seed=0, time_budget=1.5); rt = RelaxStream(side)
    W = make_weighter(str(ROOT / 'belief/B_capmark_int8.onnx'), side); W.topk, W.topk_random = True, 128
    real = chess.Board(); prev = False; hist = []; out = []
    for p in range(len(fr) - 1):
        obs = fr[p][key]; W.observe(obs); tr.set_prior(W.log_marginals(), 0.25); tr.update(obs); rt.update(obs)
        mv = chess.Move.from_uci(fr[p + 1]['move'])
        if (p % 2 == 0) == side:
            hist.append(obs); n = p // 2 + 1
            if 5 <= n <= 60 and n % 2 == 1 and tr.size() > 1:
                roots, ws, _ = L.make_roots(tr, W, rt, side, obs, 512, 0.5, 0.25, np.random.default_rng(p), check_mult=8.0 if prev else 3.0)
                w = np.asarray(ws, float); w /= w.sum()
                F = np.zeros((6, 64))
                for r, wi in zip(roots, w):
                    for s, pc in r.piece_map().items():
                        if pc.color != side: F[pc.piece_type - 1, s] += wi
                for s in range(64):
                    if obs[s] != '?': continue
                    pc = real.piece_at(s)
                    for t in range(5):               # kings excluded
                        sym = SYM[t] if not side else SYM[t].lower()
                        seen = any(h[s] == sym for h in hist[-6:-1])
                        hit = pc is not None and pc.color != side and pc.piece_type == t + 1
                        if F[t, s] > 0 or hit:
                            out.append((float(F[t, s]), int(hit), int(seen), t))
        if (p % 2 == 0) == side:
            prev = L.visible_check(obs, side)
            tr.record_move(mv); rt.record_move(mv); W.record_move(mv.uci())
        real.push(mv)
    return out


if __name__ == '__main__':
    d, cand = Path(sys.argv[1]), sys.argv[2]
    files = sorted(str(f) for f in d.glob('*__*__*.json') if cand in f.name)
    with Pool(4) as pool:
        x = np.array([r for rr in pool.map(run, [(f, cand) for f in files]) for r in rr], float)
    np.save(ROOT / 'reports/calib_check.npy', x)
    print(f"{len(files)} games, {len(x)} (piece, hidden square) forecasts")
    bins = [0, 0.01, 0.05, 0.15, 0.35, 0.65, 0.9, 1.01]
    for lab, m in (('all', np.ones(len(x), bool)), ('piece SEEN there in last 5 obs', x[:, 2] == 1), ('not seen there recently', x[:, 2] == 0)):
        print(f"== {lab}")
        for lo, hi in zip(bins[:-1], bins[1:]):
            b = m & (x[:, 0] >= lo) & (x[:, 0] < hi)
            if b.sum(): print(f"   forecast {lo:4.2f}-{min(hi, 1):4.2f}: mean forecast {x[b, 0].mean():6.1%}   came true {x[b, 1].mean():6.1%}   (n={b.sum()}, true cases {int(x[b, 1].sum())})")
        h = m & (x[:, 1] == 1)
        print(f"   weight on the TRUE square of each hidden piece: median {np.median(x[h, 0]):.1%}, share under 5%: {np.mean(x[h, 0] < 0.05):.0%}  (n={h.sum()})")
