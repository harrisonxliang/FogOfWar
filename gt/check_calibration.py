#!/usr/bin/env python3
"""Does the lean bot underrate unseen checks? Calibration over ALL its decisions.

(1) At each candidate decision where no VISIBLE opponent piece checks our king:
    predicted P(in check) from the bot's own boards vs how often it really was.
      belief   belief-weighted share over the scored slice of the exact set
      uniform  share over a uniform sample of the exact set
      bot      0.5 belief + 0.5 uniform (what its root mixture averages to)
(2) At each opponent move: was a check available; was one played; uniform share of
    checking moves among legal moves; the same restricted to checks we could not see.

PRE-STATED: the mechanism is real if actual hidden checks are >= 2x the bot's
prediction overall; if roughly calibrated, the king losses were bad luck.

    OMP_NUM_THREADS=1 .venv/bin/python gt/check_calibration.py reports/games1 --candidate lean_q20_r512
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402


def in_check(b, side):
    k = b.king(side)
    return k is not None and b.is_attacked_by(not side, k)


def opp_checks(b, mover, obs_side_fn):
    """Checking moves available to `mover` on true board b: (n_legal, n_check, n_hidden_check, list)."""
    import chess
    n, chk, hid = 0, set(), set()
    for m in b.pseudo_legal_moves:
        n += 1
        x = b.copy(stack=False); x.push(m)
        k = x.king(not mover)
        if k is None:
            continue
        att = x.attackers(mover, k)
        if att:
            chk.add(m)
            view = obs_side_fn(x)
            if any(view[s] == '?' for s in att):
                hid.add(m)
    return n, chk, hid


def run(args):
    path, cand = args
    import chess
    from referee import FowBoard, observation
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import make_weighter
    g = json.loads(Path(path).read_text())
    side = g['white_name'] == cand; key = 'white' if side else 'black'; fr = g['frames']
    tr = CppTracker(side, cap=100_000, seed=0, time_budget=1.5)
    W = make_weighter(str(ROOT / 'belief/B_capmark_int8.onnx'), side); W.topk, W.topk_random = True, 128
    rng = np.random.default_rng(0)
    tb = FowBoard(); dec, opp = [], []
    prev_check = False
    for p in range(len(fr) - 1):
        if p > 0:
            tb.push(chess.Move.from_uci(fr[p]['move']))
        obs = fr[p][key]; tr.update(obs); W.observe(obs)
        mv = chess.Move.from_uci(fr[p + 1]['move'])
        if tb.turn != side:                                  # opponent to move
            n, chk, hid = opp_checks(tb, not side, lambda x: observation(x, side))
            opp.append({'n': n, 'chk': len(chk), 'hid': len(hid), 'played_chk': mv in chk, 'played_hid': mv in hid,
                        'after_check': prev_check})
            continue
        k = tb.king(side)
        att = list(tb.attackers(not side, k)) if k is not None else []
        seen_chk = bool(att) and all(obs[s] != '?' for s in att)
        hidden_chk = bool(att) and not seen_chk
        prev_check = bool(att)
        if not seen_chk:
            allw = tr.worlds()
            idx = rng.choice(len(allw), min(len(allw), 3000), replace=False) if len(allw) > 3000 else range(len(allw))
            def chk_of(bd):
                x = FowBoard(bd.fen()); x.turn = side
                return in_check(x, side)
            p_uni = float(np.mean([chk_of(allw[int(i)]) for i in idx]))
            p_bel = p_uni
            if len(allw) > 1:
                try:
                    ws, lw, _ = W.score_worlds(allw, rng, max_scored=1536)
                    if lw is not None:
                        w = np.exp(np.asarray(lw) - np.max(lw)); w /= w.sum()
                        p_bel = float(sum(wi for wi, bd in zip(w, ws) if chk_of(bd)))
                except Exception:   # noqa: BLE001
                    pass
            dec.append({'mv': p // 2 + 1, 'actual': hidden_chk, 'p_uni': p_uni, 'p_bel': p_bel,
                        'p_bot': 0.5 * p_uni + 0.5 * p_bel, 'S': len(allw),
                        'opp_last_was_check_possible': opp[-1]['hid'] > 0 if opp else False})
        tr.record_move(mv); W.record_move(mv.uci())
    return Path(path).name, dec, opp


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dir'); ap.add_argument('--candidate', required=True)
    a = ap.parse_args()
    files = [str(f) for f in sorted(Path(a.dir).glob('*__*__*.json')) if a.candidate in f.name]
    with Pool(10) as pool:
        res = pool.map(run, [(f, a.candidate) for f in files])
    D = [d for _, ds, _ in res for d in ds]; O = [o for _, _, os_ in res for o in os_]
    json.dump({'decisions': D, 'opp': O}, open(Path(a.dir) / 'check_calibration.json', 'w'))
    act = np.array([d['actual'] for d in D], float)
    print(f'(1) {len(res)} games, {len(D)} decisions with no visible check; actually in a hidden check: {int(act.sum())} ({act.mean():.2%})')
    for k in ('p_bot', 'p_bel', 'p_uni'):
        print(f"    predicted by {k[2:]:8s}: total {sum(d[k] for d in D):6.1f} expected vs {int(act.sum())} actual  (ratio {act.sum() / max(1e-9, sum(d[k] for d in D)):.1f}x)")
    print('    by the bot\'s predicted probability:')
    pb = np.array([d['p_bot'] for d in D])
    for lo, hi in ((0, .01), (.01, .03), (.03, .1), (.1, .3), (.3, 1.01)):
        m = (pb >= lo) & (pb < hi)
        if m.any():
            print(f'      p in [{lo:.2f},{hi:.2f})  n={m.sum():4d}  predicted {pb[m].mean():6.1%}  actual {act[m].mean():6.1%}')
    m = np.array([d['opp_last_was_check_possible'] for d in D])
    print(f'    when the opponent had a hidden check available on its last move: n={m.sum()}, predicted {pb[m].mean():.1%}, actual {act[m].mean():.1%}')
    print(f'    otherwise: n={(~m).sum()}, predicted {pb[~m].mean():.1%}, actual {act[~m].mean():.1%}')
    print(f'(2) opponent moves: {len(O)}')
    for lab, kk, pk in (('any check', 'chk', 'played_chk'), ('hidden check', 'hid', 'played_hid')):
        A = [o for o in O if o[kk] > 0]
        print(f"    {lab:12s} available in {len(A)} moves; played in {sum(o[pk] for o in A)} ({np.mean([o[pk] for o in A]):.1%}); "
              f"share if moves were uniform {np.mean([o[kk] / o['n'] for o in A]):.1%}")
        B = [o for o in A if o['after_check']]
        if B:
            print(f"      ...right after the opponent's previous move was a check: played {np.mean([o[pk] for o in B]):.1%} of {len(B)}")


if __name__ == '__main__':
    main()
