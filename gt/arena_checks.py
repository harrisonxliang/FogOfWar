import gzip, json, sys, random
from multiprocessing import Pool
from pathlib import Path
ROOT = Path('/home/mrpotato/classes/6.7980/FogOfWar'); sys.path.insert(0, str(ROOT))
def run(path):
    import chess
    from referee import FowBoard, observation
    from gt.check_calibration import opp_checks
    g = json.load(gzip.open(path)); fr = g['frames']; tb = FowBoard(); out = []
    prev_chk = {True: False, False: False}
    for p in range(1, len(fr)):
        mv = chess.Move.from_uci(fr[p]['move']); mover = tb.turn
        n, chk, hid = opp_checks(tb, mover, lambda x: observation(x, not mover))
        if hid:
            out.append((g['white'] if mover else g['black'], mv in hid, len(hid) / n, prev_chk[mover]))
        prev_chk[mover] = mv in chk
        tb.push(mv)
    return out
files = sorted(str(f) for d in ('data/raw_recent/games', 'data/raw_dec7/games') for f in (ROOT / d).glob('*.json.gz'))
random.seed(0); files = random.sample(files, 1500)
with Pool(14) as pool:
    R = [r for rs in pool.map(run, files, chunksize=8) for r in rs]
import numpy as np, collections
from value.diag_teams import GROUPS
top = set(next(iter(GROUPS.values())))
for lab, sel in (('all arena players', lambda r: True), ('top teams', lambda r: r[0] in top), ("our arena bot", lambda r: r[0] == "baby there's no plane")):
    S = [r for r in R if sel(r)]
    if S:
        print(f"{lab:18s} hidden check available {len(S):6d}x; played {np.mean([r[1] for r in S]):.1%} (uniform {np.mean([r[2] for r in S]):.1%}); right after own check {np.mean([r[1] for r in S if r[3]]) if any(r[3] for r in S) else float('nan'):.1%} of {sum(r[3] for r in S)}")
by = collections.defaultdict(list)
for r in R: by[r[0]].append(r[1])
rates = sorted((np.mean(v), k, len(v)) for k, v in by.items() if len(v) >= 100)
print('per player (>=100 chances): min/median/max rate', f'{rates[0][0]:.1%} / {rates[len(rates)//2][0]:.1%} / {rates[-1][0]:.1%}', 'players', len(rates))
