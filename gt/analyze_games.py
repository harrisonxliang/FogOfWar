#!/usr/bin/env python3
"""What goes wrong and well in the candidate's games: its own view (bot log) against
the true board (game record).

For every candidate move: true-board net of every legal move (material captured minus
the opponent's best capture gain, C++ FoW quiescence, pawns) and, from the bot's log,
the share of ITS boards on which each move lost >= 2 pawns ("danger").

Mistakes, and why:
  avoidable loss (played move nets <= -2 while a legal move nets > -2), by what the
  bot knew about the played move:
     DIDN'T KNOW     danger < 5%: its boards did not contain the threat
     SAW IT, GAMBLED danger 5-50%: the threat was on some boards and it accepted it
     SAW IT, LIKELY  danger >= 50%
  ...and whether, on its own boards, a clearly safer move existed (min danger < 5%)
  missed gain (a move nets >= +2, ours nets 2+ less, ours not a loss), by whether the
  bot thought the gaining move was dangerous (danger >= 5%) or simply preferred another
  move by its evaluation
  later losses: material lost within the next 4 plies after a move whose true-board
  net was fine (> -2): beyond the 2-ply horizon (quiet threats, forks, follow-ups)
Per game: result, ending, material curve, the decisive swing and its category.

    .venv/bin/python gt/analyze_games.py reports/games1 --candidate lean_q20_r512
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

VAL = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}


def material(b, side):
    return sum((VAL[p.piece_type] if p.color == side else -VAL[p.piece_type]) for p in b.piece_map().values())


def analyse(args):
    path, cand = args
    import chess
    from referee import FowBoard
    from value.loss_anatomy import net_of, gain_for
    g = json.loads(Path(path).read_text())
    side = g['white_name'] == cand
    opp = g['black_name'] if side else g['white_name']
    log = Path(path).parent / 'logs' / f"{Path(path).stem}-{'white' if side else 'black'}.log"
    views = []
    for l in (open(log) if log.exists() else []):
        if '[lean-json] ' in l:
            try:
                views.append(json.loads(l.split('[lean-json] ', 1)[1]))
            except json.JSONDecodeError:        # a log line cut by interleaved writes
                pass
    fr = g['frames']
    tb = FowBoard(); boards = [tb.copy(stack=False)]
    for p in range(1, len(fr)):
        tb.push(chess.Move.from_uci(fr[p]['move'])); boards.append(tb.copy(stack=False))
    mats = [material(b, side) for b in boards]
    rows, k = [], 0
    for p in range(len(fr) - 1):
        b = boards[p]
        if b.turn != side:
            continue
        mv = chess.Move.from_uci(fr[p + 1]['move'])
        view = views[k] if k < len(views) else None
        k += 1
        if view is not None and view['move'] != mv.uci():
            view = None                                   # misaligned log: ignore the bot view
        legal = list(b.pseudo_legal_moves)
        nets = {m.uci(): net_of(b, m, side)[0] for m in legal}
        own, best = nets.get(mv.uci(), 0.0), max(nets.values())
        x = b.copy(stack=False); x.turn = not side; x.ep_square = None
        threat = gain_for(x, not side)
        later = mats[min(p + 5, len(mats) - 1)] - mats[p]
        tab = view['table'] if view else {}
        d_own = tab.get(mv.uci(), [None, None, None])[2]
        d_min = min((v[2] for v in tab.values()), default=None)
        r = {'ply': p + 1, 'mv_no': p // 2 + 1, 'move': mv.uci(), 'fen': b.fen(), 'own': own, 'best': best,
             'best_move': max(nets, key=nets.get), 'threat': threat, 'later': later, 'S': view['S'] if view else None,
             'd_own': d_own, 'd_min': d_min}
        if own <= -2 and best > -2:
            r['kind'] = 'avoidable'
            r['why'] = ('no log' if d_own is None else "didn't know" if d_own < 0.05 else
                        'saw it, gambled' if d_own < 0.5 else 'saw it, likely')
            r['safer_on_its_boards'] = d_min is not None and d_min < 0.05
            r['sub'] = 'walked into' if threat < 2 else 'failed to react'
        elif own <= -2:
            r['kind'] = 'unavoidable'
        elif best >= 2 and own <= best - 2:
            r['kind'] = 'missed gain'
            gm = r['best_move']
            dg = tab.get(gm, [None, None, None])[2]
            r['why'] = 'no log' if dg is None else ('thought it was a trap' if dg >= 0.05 else 'preferred another move')
            r['gain_cvar'], r['own_cvar'] = tab.get(gm, [None])[0], tab.get(mv.uci(), [None])[0]
        elif later <= -2:
            r['kind'] = 'later loss'
        else:
            r['kind'] = 'ok'
        rows.append(r)
    score = {'1-0': 1.0, '0-1': 0.0, '1/2-1/2': 0.5}[g['result']]
    if not side:
        score = 1 - score
    return {'file': Path(path).name, 'opp': opp, 'colour': 'white' if side else 'black', 'score': score,
            'reason': g['reason'], 'plies': len(fr) - 1, 'mats': mats, 'rows': rows,
            'secs': [v['secs'] for v in views]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dir')
    ap.add_argument('--candidate', required=True)
    ap.add_argument('--jobs', type=int, default=14)
    ap.add_argument('--examples', type=int, default=12)
    args = ap.parse_args()
    files = sorted(str(f) for f in Path(args.dir).glob('*__*__*.json'))
    with Pool(args.jobs) as pool:
        G = pool.map(analyse, [(f, args.candidate) for f in files])
    json.dump(G, open(Path(args.dir) / 'analysis.json', 'w'), default=float)

    print(f'== {len(G)} games of {args.candidate}')
    by_opp = defaultdict(list)
    for g in G:
        by_opp[g['opp']].append(g)
    for o, gs in sorted(by_opp.items()):
        ends = Counter(('W' if g['score'] == 1 else 'L' if g['score'] == 0 else 'D') + ': ' + g['reason'] for g in gs)
        print(f"  vs {o:10s} {sum(g['score'] for g in gs):4.1f}/{len(gs):<3d} median {np.median([g['plies'] for g in gs]):.0f} plies   "
              + ', '.join(f'{k} {v}' for k, v in ends.most_common()))
    rows = [r for g in G for r in g['rows']]
    n = len(rows)
    kinds = Counter(r['kind'] for r in rows)
    print(f'\n== {n} decisions: ' + ', '.join(f'{k} {v} ({v / n:.1%})' for k, v in kinds.most_common()))
    av = [r for r in rows if r['kind'] == 'avoidable']
    if av:
        print(f'\n== avoidable losses ({len(av)}): why, by what the bot knew about the move it played')
        for why, c in Counter(r['why'] for r in av).most_common():
            sub = [r for r in av if r['why'] == why]
            print(f"   {why:16s} {c:3d}   walked into {sum(r['sub'] == 'walked into' for r in sub):3d} / failed to react "
                  f"{sum(r['sub'] == 'failed to react' for r in sub):3d}   a move safe on its own boards existed: "
                  f"{sum(r['safer_on_its_boards'] for r in sub)}   material lost (true net) {-sum(r['own'] for r in sub):.0f}")
    mg = [r for r in rows if r['kind'] == 'missed gain']
    if mg:
        print(f"\n== missed gains ({len(mg)}): " + ', '.join(f'{k} {v}' for k, v in Counter(r['why'] for r in mg).most_common())
              + f"   (material left on the table {sum(r['best'] - r['own'] for r in mg):.0f})")
    ll = [r for r in rows if r['kind'] == 'later loss']
    if ll:
        print(f"\n== later losses ({len(ll)}): material lost within 4 plies after a move that was fine at 2 plies; "
              f"total {-sum(r['later'] for r in ll):.0f} (overlapping windows)")
    # decisive swing per lost game
    print('\n== lost and drawn games: the decisive moment (largest material drop over the next 4 plies after our move)')
    for g in G:
        if g['score'] == 1:
            continue
        rs = g['rows']
        worst = min(rs, key=lambda r: r['later']) if rs else None
        if worst is None:
            continue
        print(f"   {g['file'][:44]:44s} {g['colour']:5s} {g['reason'][:22]:22s} move {worst['mv_no']:3d} {worst['move']} "
              f"swing {worst['later']:+.0f}  [{worst['kind']}{', ' + worst.get('why', '') if worst.get('why') else ''}]  "
              f"material at end {g['mats'][-1]:+d}")
    # king losses
    kl = [g for g in G if g['score'] == 0 and 'King' in g['reason']]
    if kl:
        print(f'\n== king captured in {len(kl)} games: our last move, its danger on our boards')
        for g in kl:
            r = g['rows'][-1] if g['rows'] else None
            if r:
                print(f"   {g['file'][:44]:44s} move {r['mv_no']:3d} {r['move']}  danger on its boards "
                      f"{r['d_own'] if r['d_own'] is not None else float('nan'):.0%}  safest option {r['d_min'] if r['d_min'] is not None else float('nan'):.0%}  states {r['S']}")
    print('\n== examples of avoidable losses (most material first)')
    for r in sorted(av, key=lambda r: r['own'])[:args.examples]:
        print(f"   move {r['mv_no']:3d} {r['move']} net {r['own']:+.0f} (best {r['best_move']} {r['best']:+.0f}); {r['why']}, "
              f"{r['sub']}; danger on its boards {r['d_own'] if r['d_own'] is not None else float('nan'):.0%} (safest {r['d_min'] if r['d_min'] is not None else float('nan'):.0%}); states {r['S']}  {r['fen']}")
    secs = [s for g in G for s in g['secs']]
    if secs:
        print(f'\n   seconds per move: median {np.median(secs):.2f}, 95th pct {np.percentile(secs, 95):.2f}, max {max(secs):.1f}')


if __name__ == '__main__':
    main()
