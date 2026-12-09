#!/usr/bin/env python3
"""Is the belief model any good, and does board weighting limit the lean bot?

Decisions: as gt/staged_test.py (targets before inescapable checks + every 6th other
decision vs real bots, games1-3). Per decision, with the real board known:
 (1) ranking: is the real board in the exact tracker's set; its percentile under the
     belief scores (0 = top, 0.5 = chance); is it among the 256 boards drawn with
     belief-only / uniform-only / mixed weighting
 (2) the one-pass decision under five board schemes (same check weighting and relaxed
     boards where the bot uses them):
       belief   all 256 drawn by belief weight      uniform  all 256 uniform over the set
       mix      half and half (the bot today)       oracle   mix + the real board at the
                                                             weight of a typical drawn board
       perfect  the real board only (perfect information; not achievable)
     scored on the real board: forced king loss allowed, avoidable material loss,
     regret vs a depth-5 search of the real board.

    OMP_NUM_THREADS=1 .venv/bin/python gt/belief_check.py
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

CAND = 'lean_q20_r512'
SCHEMES = ('belief', 'uniform', 'mix', 'oracle', 'perfect')


def run(args):
    path, every = args
    import chess
    from referee import FowBoard
    from tracker.cpp_tracker import CppTracker, fields_from_board
    from bot.beliefs import make_weighter
    from gt.relax_tracker import RelaxStream
    from gt.lean import make_roots, choose, visible_check, PRUNE
    from gt.quiet_check_check import king_hit, safe_moves, allows_inescapable
    from gt.rsearch import root_search, set_prune
    from gt.solver import wp, KING
    from value.loss_anatomy import net_of
    set_prune(**PRUNE)
    g = json.loads(Path(path).read_text()); side = g['white_name'] == CAND
    key = 'white' if side else 'black'; fr = g['frames']
    tb = FowBoard(); boards = [tb.copy(stack=False)]
    for p in range(1, len(fr)):
        tb.push(chess.Move.from_uci(fr[p]['move'])); boards.append(tb.copy(stack=False))
    own = [p for p in range(len(fr) - 1) if boards[p].turn == side]
    target = None
    if g['result'] == ('0-1' if side else '1-0') and 'King' in g['reason'] and len(own) >= 2:
        bL = boards[own[-1]]
        if bL.king(side) is not None and king_hit(bL, side) and not safe_moves(bL, side):
            target = own[-2]
    tr = CppTracker(side, cap=100_000, seed=0, time_budget=1.5); rt = RelaxStream(side)
    W = make_weighter(str(ROOT / 'belief/B_capmark_int8.onnx'), side); W.topk, W.topk_random = True, 128
    out = []; prev_vis = False
    for p in range(len(fr) - 1):
        obs = fr[p][key]; tr.update(obs); rt.update(obs); W.observe(obs)
        if boards[p].turn != side:
            continue
        b = boards[p]; mv = chess.Move.from_uci(fr[p + 1]['move'])
        mult = 8.0 if prev_vis else 3.0
        if p == target or (p // 2) % every == 0:
            legal = [m if isinstance(m, chess.Move) else chess.Move.from_uci(str(m)) for m in tr.legal_moves()]
            truth_fen = b.board_fen()
            row = {'game': Path(path).name, 'mv': p // 2 + 1, 'target': p == target, 'S': tr.size(), 'exact': tr.exact}
            # (1) ranking
            F = tr.dump_fields(); tf = np.array(list(fields_from_board(b)), dtype=np.uint64)
            hit = np.where((F[:, :8] == tf[:8]).all(axis=1))[0]
            row['in_set'] = bool(len(hit))
            if len(hit) and len(F) > 1:
                try:
                    sc = W.score_fields(F)
                    row['pct'] = float((sc > sc[hit[0]]).mean())
                except Exception:   # noqa: BLE001
                    row['pct'] = None
            roots_by = {}
            for name, uni in (('belief', 0.0), ('uniform', 1.0), ('mix', 0.5)):
                r, w, _ = make_roots(tr, W, rt, side, obs, 256, uni, 0.25, np.random.default_rng(7 + p), check_mult=mult)
                roots_by[name] = (r, w)
                row[f'drawn_{name}'] = any(x.board_fen() == truth_fen for x in r)
            r, w = roots_by['mix']
            x = FowBoard(b.fen()); x.turn = side
            if row['drawn_mix']:
                roots_by['oracle'] = (r, w)
            else:
                roots_by['oracle'] = (r + [x], list(w) + [float(np.mean(w))])
            roots_by['perfect'] = ([x], [1.0])
            # (2) decisions
            tl = [m for m in legal if b.is_pseudo_legal(m)]
            v, _, _, _ = root_search(b, not side, tl, 5)
            tv = {m.uci(): (0.0 if q >= KING else 1.0 if q <= -KING else float(wp(-q))) for m, q in zip(tl, v)}
            nets = {m.uci(): net_of(b, m, side)[0] for m in tl}
            best_net, best_v = max(nets.values()), max(tv.values())
            for name in SCHEMES:
                rr, ww = roots_by[name]
                m, _ = choose(rr, ww, side, legal, 0.2, set())
                u = m.uci() if m is not None else legal[0].uci()
                row[name] = {'king': allows_inescapable(b, m or legal[0], side), 'avoidable': nets.get(u, -15) <= -2 < best_net,
                             'regret': best_v - tv.get(u, 0.0)}
            out.append(row)
        prev_vis = visible_check(obs, side)
        tr.record_move(mv); rt.record_move(mv); W.record_move(mv.uci())
    return out


def main():
    files = [str(f) for d in ('games1', 'games2', 'games3') for f in sorted((ROOT / 'reports' / d).glob('*__*__*.json'))
             if CAND in f.name and 'random' not in f.name and 'baseline' not in f.name]
    with Pool(12) as pool:
        R = [r for rs in pool.map(run, [(f, 6) for f in files]) for r in rs]
    json.dump(R, open(ROOT / 'reports/search_tune/belief_check.json', 'w'))
    multi = [r for r in R if r['S'] > 1]
    print(f'{len(R)} decisions; real board in the tracker set {np.mean([r["in_set"] for r in R]):.1%}')
    P = np.array([r['pct'] for r in multi if r.get('pct') is not None])
    print(f'(1) real board percentile under belief (0 = top, 0.5 = chance), {len(P)} decisions with >1 board: '
          f'median {np.median(P):.3f}, mean {P.mean():.3f}; in top 1% {np.mean(P <= 0.01):.1%}, top 10% {np.mean(P <= 0.1):.1%}, '
          f'bottom half {np.mean(P > 0.5):.1%}')
    big = [r for r in multi if r['S'] > 256]
    print(f'    real board among the 256 drawn (decisions with > 256 boards, n={len(big)}): ' +
          ', '.join(f"{n} {np.mean([r[f'drawn_{n}'] for r in big]):.1%}" for n in ('belief', 'uniform', 'mix')))
    for lab, S in (('targets', [r for r in R if r['target']]), ('ordinary', [r for r in R if not r['target']])):
        print(f'(2) {lab}: {len(S)}')
        for n in SCHEMES:
            reg = np.array([r[n]['regret'] for r in S])
            print(f"   {n:8s} forced king loss {sum(r[n]['king'] for r in S):4d}   avoidable {sum(r[n]['avoidable'] for r in S):4d}   "
                  f"regret mean {reg.mean():.4f}   > 0.1: {np.mean(reg > 0.1):5.1%}")
    O = [r for r in R if not r['target']]
    rng = np.random.default_rng(0)
    for a, b2 in (('belief', 'uniform'), ('mix', 'belief'), ('oracle', 'mix'), ('perfect', 'mix')):
        d = np.array([r[a]['regret'] - r[b2]['regret'] for r in O])
        bs = [rng.choice(d, len(d)).mean() for _ in range(3000)]
        print(f'    regret {a} - {b2}: {d.mean():+.4f}  95% CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]')


if __name__ == '__main__':
    main()
