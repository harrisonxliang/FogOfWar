#!/usr/bin/env python3
"""Stress test: is the relaxed tracker sound on many arena games, from BOTH sides?
(No exact tracker: soundness only.)  .venv/bin/python gt/relax_stress.py [n_games]"""
import gzip, json, sys
from multiprocessing import Pool
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def run(path):
    import chess
    from referee import FowBoard
    from gt.relax_tracker import RelaxTracker
    g = json.load(gzip.open(path)); fr = g['frames']; out = []
    for side in (True, False):
        key = 'white' if side else 'black'
        rt = RelaxTracker(side); rt.observe(fr[0][key]); tb = FowBoard(); last = None; first_fail = None; n = 0
        try:
            for p in range(1, len(fr)):
                mv = chess.Move.from_uci(fr[p]['move']); us = tb.turn == side; prev = fr[p - 1][key]
                if us:
                    to = mv.to_square
                    if prev[to] not in '?-' and prev[to].isupper() != side:
                        rt.we_captured(to, prev[to].lower())
                    elif tb.piece_at(mv.from_square).piece_type == 1 and (mv.from_square & 7) != (to & 7) and prev[to] == '-':
                        rt.we_captured(to - 8 if side else to + 8, 'p')
                    last = mv
                tb.push(mv); obs = fr[p][key]
                if not us:
                    op = {s for s, c in enumerate(prev) if c not in '?-' and c.isupper() == side}
                    on = {s for s, c in enumerate(obs) if c not in '?-' and c.isupper() == side}
                    gone = op - on
                    if gone:
                        x = gone.pop(); ep = None
                        if last is not None and x == last.to_square and prev[x].lower() == 'p' and abs(last.to_square - last.from_square) == 16:
                            ep = x - 8 if side else x + 8
                        rt.opponent_moved(captured_at=x, ep_land=ep)
                    else:
                        rt.opponent_moved()
                rt.observe(obs)
                if tb.turn == side:
                    n += 1
                    if first_fail is None and not rt.contains(tb):
                        first_fail = (p, mv.uci())
        except Exception as e:  # noqa: BLE001
            first_fail = ('error', repr(e)[:80])
        out.append((Path(path).name, key, n, first_fail))
    return out


if __name__ == '__main__':
    files = sorted(str(f) for d in ('data/raw_recent/games', 'data/raw_dec7/games') for f in (ROOT / d).glob('*.json.gz'))
    files = files[:int(sys.argv[1])] if len(sys.argv) > 1 else files
    with Pool(14) as pool:
        res = [r for rs in pool.map(run, files, chunksize=4) for r in rs]
    fails = [r for r in res if r[3] is not None]
    print(f'{len(files)} games, {len(res)} sides, {sum(r[2] for r in res)} decisions: sides with a soundness failure {len(fails)}')
    for r in fails[:12]:
        print('  ', r)
