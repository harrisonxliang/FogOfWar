"""How good are the moves the gtcfr tree gets to choose from? On real decisions of a logged bot,
compare shortlists by how close their best move is to the engine-best move on the TRUE board
(Stockfish depth 14, full information; centipawn loss capped at 300):
  safety8: current rule, top 8 by the one-pass capture-only CVaR (lean.choose)
  union:   top 4 by mean Stockfish win prob (depth 4 MultiPV) over 16 boards drawn by weight + top 4 safety
  sf8:     top 8 by that Stockfish mean
Usage: shortlist_check.py <games dir> <candidate name>"""
import json, math, subprocess, sys
from pathlib import Path
from multiprocessing import Pool
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np


class SF:
    def __init__(self, path=None):
        self.p = subprocess.Popen([str(path or ROOT / 'third_party/stockfish/linux/stockfish')], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        self.send('uci'); self.send('setoption name MultiPV value 256'); self.send('setoption name Hash value 32')
        self.send('setoption name Threads value 1'); self.send('isready'); self.wait('readyok')

    def send(self, c): self.p.stdin.write(c + '\n'); self.p.stdin.flush()

    def wait(self, tok):
        while not self.p.stdout.readline().startswith(tok): pass

    def scores(self, fen, depth):
        self.send('position fen ' + fen); self.send(f'go depth {depth}')
        sc, tag = {}, f' depth {depth} '
        while True:
            l = self.p.stdout.readline()
            if l.startswith('bestmove'): return sc
            if tag in l and ' multipv ' in l and ' pv ' in l and 'bound' not in l:
                t = l.split(); u = t[t.index('pv') + 1]
                sc[u] = int(t[t.index('cp') + 1]) if 'cp' in t else (10000 if int(t[t.index('mate') + 1]) > 0 else -10000)


def ok_fen(b, side):
    import chess
    x = chess.Board(b.fen()); x.turn = side
    k = x.king(not side)
    return x.fen() if k is not None and x.king(side) is not None and not x.is_attacked_by(side, k) and x.is_valid() else None


def run(args):
    path, cand = args
    import chess
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import make_weighter
    from gt.relax_tracker import RelaxStream
    import gt.lean as L
    sf = SF()
    g = json.loads(Path(path).read_text()); side = g['white_name'] == cand
    key = 'white' if side else 'black'; fr = g['frames']
    tr = CppTracker(side, cap=100_000, seed=0, time_budget=1.5); rt = RelaxStream(side)
    W = make_weighter(str(ROOT / 'belief/B_capmark_int8.onnx'), side); W.topk, W.topk_random = True, 128
    real = chess.Board(); out, prev = [], False
    for p in range(len(fr) - 1):
        obs = fr[p][key]; W.observe(obs); tr.set_prior(W.log_marginals(), 0.25); tr.update(obs); rt.update(obs)
        mv = chess.Move.from_uci(fr[p + 1]['move'])
        if (p % 2 == 0) == side:
            n = p // 2 + 1
            if 4 <= n <= 40 and n % 3 == 1:
                legal = [m if isinstance(m, chess.Move) else chess.Move.from_uci(str(m)) for m in tr.legal_moves()]
                rf = ok_fen(real, side)
                if len(legal) > 8 and rf:
                    roots, ws, _ = L.make_roots(tr, W, rt, side, obs, 512, 0.5, 0.25, np.random.default_rng(p), check_mult=8.0 if prev else 3.0)
                    _, first = L.choose(roots, ws, side, legal, 0.2, set())
                    safety = sorted(first, key=lambda u: (first[u][0], first[u][1], u), reverse=True)
                    wa = np.asarray(ws, float); rng = np.random.default_rng(p)
                    tot, cnt = {}, {}
                    for i in rng.choice(len(roots), size=16, p=wa / wa.sum()):
                        f = ok_fen(roots[int(i)], side)
                        if not f: continue
                        for u, cp in sf.scores(f, 4).items():
                            tot[u] = tot.get(u, 0.0) + 1 / (1 + math.exp(-max(-3000, min(3000, cp)) / 300)); cnt[u] = cnt.get(u, 0) + 1
                    ucis = {m.uci() for m in legal}
                    sfm = sorted((u for u in tot if u in ucis), key=lambda u: tot[u] / cnt[u], reverse=True)
                    ref = sf.scores(rf, 14)
                    if ref and sfm:
                        best = max(ref.values())
                        def loss(lst):
                            v = [ref[u] for u in lst if u in ref]
                            return min(300, best - max(v)) if v else 300
                        union = list(dict.fromkeys(sfm[:4] + safety[:4]))
                        for u in sfm[4:] + safety[4:]:
                            if len(union) >= 8: break
                            if u not in union: union.append(u)
                        row = {'n': n, 'played_loss': min(300, best - ref.get(mv.uci(), best - 300)),
                               'safety8': loss(safety[:8]), 'union': loss(union), 'sf8': loss(sfm[:8]),
                               'n_legal': len(legal)}
                        out.append(row); print(json.dumps(row), flush=True)
        if (p % 2 == 0) == side:
            prev = L.visible_check(obs, side)
            tr.record_move(mv); rt.record_move(mv); W.record_move(mv.uci())
        real.push(mv)
    sf.send('quit')
    return out


if __name__ == '__main__':
    d, cand = Path(sys.argv[1]), sys.argv[2]
    files = sorted(str(f) for f in d.glob('*__*__*.json') if cand in f.name)[:12]
    with Pool(3) as pool:
        res = [r for rr in pool.map(run, [(f, cand) for f in files]) for r in rr]
    json.dump(res, open(ROOT / 'reports/shortlist_check.json', 'w'))
    print(len(res), 'decisions from', len(files), 'games')
    for k in ('safety8', 'union', 'sf8', 'played_loss'):
        x = np.array([r[k] for r in res], float)
        print(f"  {k:12s} best move in list: {np.mean(x == 0):4.0%}   centipawns lost by the list's best move: mean {x.mean():5.1f}  "
              f"median {np.median(x):4.0f}   share > 50: {np.mean(x > 50):4.0%}")
