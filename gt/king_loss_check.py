#!/usr/bin/env python3
"""Why did the candidate lose its king? At its last move (and the one before) in
each game lost by king capture: rebuild its tracker from its own observations and ask
  - is the true board in the tracker's consistent set at all?
  - its belief rank among the scored boards
  - which move the lean rule picks from (a) a fresh 512-board sample as in play and
    (b) EVERY consistent board (up to 20k; weights half belief, half uniform), and
    the true-board outcome of each pick (net, pawns; -15 = king lost)

    .venv/bin/python gt/king_loss_check.py reports/games1 --candidate lean_q20_r512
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


def job(args):
    path, cand, q = args
    import chess
    from referee import FowBoard
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import make_weighter
    from bot.breadth import mixture_boards
    from value.loss_anatomy import net_of
    from gt.lean import choose
    g = json.loads(Path(path).read_text())
    side = g['white_name'] == cand
    key = 'white' if side else 'black'
    fr = g['frames']
    own_plies = [p for p in range(len(fr) - 1) if (p % 2 == 0) == side]
    targets = set(own_plies[-2:])
    tr = CppTracker(side, cap=100_000, seed=0, time_budget=1.5)
    W = make_weighter(str(ROOT / 'belief/B_capmark_int8.onnx'), side)
    W.topk, W.topk_random = True, 128
    tb = FowBoard(); out = []
    rng = np.random.default_rng(1)
    for p in range(len(fr) - 1):
        if p > 0:
            tb.push(chess.Move.from_uci(fr[p]['move']))
        obs = fr[p][key]
        tr.update(obs); W.observe(obs)
        if tb.turn != side:
            continue
        mv = chess.Move.from_uci(fr[p + 1]['move'])
        if p in targets:
            allw = tr.worlds()
            true_fen = tb.board_fen()
            in_set = any(w.board_fen() == true_fen for w in allw)
            worlds, lw, _ = W.score_worlds(allw, np.random.default_rng(p), max_scored=1536) if len(allw) > 1 else (allw, None, {})
            rank = None
            if lw is not None:
                order = np.argsort(-np.asarray(lw))
                pos = [i for i, w in enumerate(worlds) if w.board_fen() == true_fen]
                rank = int(np.where(order == pos[0])[0][0]) + 1 if pos else None
            legal = [m if isinstance(m, chess.Move) else chess.Move.from_uci(str(m)) for m in tr.legal_moves()]
            def roots_from(boards, weights):
                rs = []
                for b in boards:
                    x = FowBoard(b.fen()); x.turn = side; rs.append(x)
                return rs, weights
            draws = mixture_boards(worlds, lw, allw, 512, 0.5, rng) if len(allw) > 1 else [allw[0]]
            cnt = {}
            for b in draws:
                cnt.setdefault(b.board_fen(), [b, 0])[1] += 1
            rs, ws = roots_from([v[0] for v in cnt.values()], [v[1] for v in cnt.values()])
            pick_s, tab_s = choose(rs, ws, side, legal, q, set())
            sample_has_true = true_fen in cnt
            # every consistent board: half belief (on the scored subset), half uniform
            full = allw[:20000]
            wu = np.full(len(full), 0.5 / len(full))
            wb = np.zeros(len(full))
            if lw is not None:
                idx = {w.board_fen(): i for i, w in enumerate(full)}
                pb = np.exp(np.asarray(lw) - np.max(lw)); pb /= pb.sum()
                for w, pr in zip(worlds, pb):
                    i = idx.get(w.board_fen())
                    if i is not None:
                        wb[i] += 0.5 * pr
            else:
                wb[:] = 0.5 / len(full)
            rs, _ = roots_from(full, None)
            pick_f, tab_f = choose(rs, wu + wb, side, legal, q, set())
            nets = {m.uci(): net_of(tb, m, side)[0] for m in legal}
            out.append({'game': Path(path).name, 'mv_no': p // 2 + 1, 'played': mv.uci(), 'net_played': nets.get(mv.uci()),
                        'S': len(allw), 'true_in_set': in_set, 'belief_rank': rank, 'n_scored': len(worlds),
                        'sample_has_true': sample_has_true,
                        'pick_sample': pick_s.uci() if pick_s else None, 'net_sample': nets.get(pick_s.uci()) if pick_s else None,
                        'pick_full': pick_f.uci() if pick_f else None, 'net_full': nets.get(pick_f.uci()) if pick_f else None,
                        'best_net': max(nets.values())})
        tr.record_move(mv); W.record_move(mv.uci())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dir')
    ap.add_argument('--candidate', required=True)
    ap.add_argument('--risk', type=float, default=0.2)
    args = ap.parse_args()
    G = json.load(open(Path(args.dir) / 'analysis.json'))
    files = [str(Path(args.dir) / g['file']) for g in G if g['score'] == 0 and 'King' in g['reason']]
    with Pool(min(14, len(files))) as pool:
        res = [r for rs in pool.map(job, [(f, args.candidate, args.risk) for f in files]) for r in rs]
    json.dump(res, open(Path(args.dir) / 'king_loss_check.json', 'w'))
    print(f"{'game':40s} {'move':>4s} {'played':>6s} {'net':>4s} | {'states':>6s} {'true in set':>11s} {'belief rank':>11s} {'in sample':>9s} | "
          f"{'sample pick':>11s} {'net':>4s} | {'all-boards pick':>15s} {'net':>4s} | {'best':>4s}")
    for r in res:
        rk = f"{r['belief_rank']}/{r['n_scored']}" if r['belief_rank'] else '-'
        print(f"{r['game'][:40]:40s} {r['mv_no']:4d} {r['played']:>6s} {r['net_played']:+4.0f} | {r['S']:6d} {str(r['true_in_set']):>11s} {rk:>11s} "
              f"{str(r['sample_has_true']):>9s} | {r['pick_sample']:>11s} {r['net_sample']:+4.0f} | {r['pick_full']:>15s} {r['net_full']:+4.0f} | {r['best_net']:+4.0f}")


if __name__ == '__main__':
    main()
