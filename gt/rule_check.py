"""Which move-choice rule over the tree's per-move (CVaR, mean) picks better moves? Re-ranks the
logged candidate tables of real decisions under each rule and judges every pick by full-board
Stockfish (depth 12, MultiPV) on the TRUE position: centipawns below the best candidate (capped
at 300) and the catastrophe rate (>= 200 below). Rules: blend a*mean + (1-a)*CVaR for several a,
and 'margin' (CVaR, but the mean decides among moves within 0.01 of the best CVaR).
Usage: rule_check.py dir:candidate [dir:candidate ...]"""
import json, glob, sys
from pathlib import Path
from multiprocessing import Pool
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
RULES = {'cvar (now)': 0.0, 'blend .25': 0.25, 'blend .5': 0.5, 'blend .75': 0.75, 'mean': 1.0, 'margin .01': 'm'}


def pick(t, rule):
    if rule == 'm':
        b = max(v[0] for v in t.values())
        near = [u for u in t if t[u][0] >= b - 0.01]
        return max(near, key=lambda u: (t[u][1], t[u][0], u))
    return max(t, key=lambda u: (rule * t[u][1] + (1 - rule) * t[u][0], t[u][0], u))


def run(args):
    path, cand = args
    import chess
    from gt.shortlist_check import SF, ok_fen
    g = json.loads(Path(path).read_text()); side = g['white_name'] == cand
    log = Path(path).parent / 'logs' / (Path(path).stem + ('-white.log' if side else '-black.log'))
    if not log.exists():
        return []
    rows = []
    for line in open(log):
        if '[lean-json]' in line:
            try: rows.append(json.loads(line.split('[lean-json] ', 1)[1]))
            except Exception: rows.append(None)
    sf = SF(); out = []
    b = chess.Board(); k = 0
    for p in range(len(g['frames']) - 1):
        mv = g['frames'][p + 1]['move']
        if (p % 2 == 0) == side:
            d = rows[k] if k < len(rows) else None; k += 1
            if d and d.get('gtcfr') and d['move'] == mv and len(d['table']) >= 2:
                f = ok_fen(b, side)
                if f:
                    sc = sf.scores(f, 12)
                    t = {u: v for u, v in d['table'].items() if u in sc}
                    if len(t) >= 2:
                        best = max(sc[u] for u in t)
                        out.append({'n': p // 2 + 1, **{r: min(300, best - sc[pick(t, a)]) for r, a in RULES.items()}})
        b.push(chess.Move.from_uci(mv))
    sf.send('quit')
    return out


if __name__ == '__main__':
    groups = {}
    for spec in sys.argv[1:]:
        d, cand = spec.split(':')
        files = sorted(f for f in glob.glob(str(ROOT / 'reports' / d / '*__*__*.json')) if cand + '__' in Path(f).name or Path(f).name.endswith('__' + cand + '__' + Path(f).stem.split('__')[-1] + '.json'))
        files = [f for f in files if cand in Path(f).name]
        with Pool(4) as pool:
            groups[d] = [r for rr in pool.map(run, [(f, cand) for f in files]) for r in rr]
    json.dump(groups, open(ROOT / 'reports/rule_check.json', 'w'))
    for d, res in groups.items():
        print(f"== {d}: {len(res)} decisions")
        for r in RULES:
            x = np.array([row[r] for row in res], float)
            print(f"   {r:11s} cp below best candidate: mean {x.mean():5.1f}   catastrophes (>=200): {np.mean(x >= 200):5.2%}   changed vs now: {np.mean([row[r] != row['cvar (now)'] for row in res]):4.0%}")
