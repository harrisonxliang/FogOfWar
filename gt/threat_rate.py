"""How often do arena players' HIDDEN moves create threats, compared with a random hidden move?
For every non-capturing move whose destination the other side cannot see (the mover's piece
lands on a '?' square of the viewer's observation), on the true board: does it give check,
newly attack one of the viewer's pieces (knight or better, or undefended), or neither? The same
features over all the mover's legal hidden moves give the 'uniform over replies' rate.
Usage: threat_rate.py [n_games]"""
import gzip, json, random, sys
from pathlib import Path
from multiprocessing import Pool
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import chess
import numpy as np
from referee import FowBoard, observation

VAL = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 100}


def attacked(b, by, of):
    """Squares of `of`'s pieces attacked by side `by` (king excluded), and whether `of`'s king is."""
    out, chk = set(), False
    for s, pc in b.piece_map().items():
        if pc.color != of:
            continue
        if b.is_attacked_by(by, s):
            if pc.piece_type == chess.KING:
                chk = True
            else:
                out.add(s)
    return out, chk


def feats(before, after, mover):
    v = not mover
    a0, _ = attacked(before, mover, v)
    a1, chk = attacked(after, mover, v)
    new = a1 - a0
    real = any(VAL[after.piece_at(s).piece_type] >= 3 or not after.is_attacked_by(v, s) for s in new)
    return chk, real


def run(path):
    g = json.load(gzip.open(path)); fr = g['frames']
    b = FowBoard(); rows = []
    for p in range(len(fr) - 1):
        mv = chess.Move.from_uci(fr[p + 1]['move']); mover = b.turn
        if b.king(chess.WHITE) is None or b.king(chess.BLACK) is None:
            break
        vkey = 'black' if mover else 'white'
        if 6 <= p and not b.piece_at(mv.to_square) and fr[p + 1][vkey][mv.to_square] == '?':
            a = b.copy(stack=False); a.push(mv)
            real = feats(b, a, mover)
            uni = []
            for m in b.generate_pseudo_legal_moves():
                if b.piece_at(m.to_square):
                    continue
                c = b.copy(stack=False); c.push(m)
                if observation(c, not mover)[m.to_square] != '?':
                    continue
                uni.append(feats(b, c, mover))
            if uni:
                u = np.array(uni, float)
                rows.append((real[0], real[1], u[:, 0].mean(), u[:, 1].mean(), p))
        b.push(mv)
    return rows


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    files = sorted((ROOT / 'data/raw_dec7/games').glob('*.json.gz'))
    random.seed(0); files = random.sample(files, min(n, len(files)))
    with Pool(4) as pool:
        rows = [r for rr in pool.map(run, files) for r in rr]
    x = np.array(rows, float)
    print(f"{len(files)} arena games, {len(x)} hidden non-capturing moves")
    for lo, hi in ((6, 30), (30, 60), (60, 400)):
        m = (x[:, 4] >= lo) & (x[:, 4] < hi)
        print(f"  plies {lo}-{hi}: gives check: real {x[m, 0].mean():.1%} vs random hidden move {x[m, 2].mean():.1%}   "
              f"new attack on a piece (N+ or undefended): real {x[m, 1].mean():.1%} vs random {x[m, 3].mean():.1%}   (n={m.sum()})")
    print(f"  all: check {x[:, 0].mean():.1%} vs {x[:, 2].mean():.1%} (x{x[:, 0].mean() / x[:, 2].mean():.1f});  "
          f"new attack {x[:, 1].mean():.1%} vs {x[:, 3].mean():.1%} (x{x[:, 1].mean() / x[:, 3].mean():.1f})")
