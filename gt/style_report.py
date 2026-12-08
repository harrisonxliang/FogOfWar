#!/usr/bin/env python3
"""Play-style report: how each bot's games are won and lost.

From full game records (gt/tournament.py output) and, as a reference, top teams'
arena games (opponents rated 1400-1750). Everything is measured on the true board
from the mover's side; 'net' of a move = material it captures minus the opponent's
best capture gain afterwards (C++ FoW quiescence), in pawns.

Per bot, over its decisions from move 11:
  avoidable loss    its move nets <= -2 while some legal move nets > -2
     walked into      ... and nothing was en prise before the move (we made the problem)
     failed to react  ... the opponent already threatened >= 2 and we did not fix it
  unavoidable loss  every legal move nets <= -2
  missed gain       some move nets >= +2 and ours nets at least 2 less (not a loss)
  tension           share of legal moves that net <= -2 (how loaded positions are)
  hidden attackers  share of our pieces lost (>= minor) to a capturer we could not see
                    when we made our previous move
plus results by ending, game length, material at moves 20/30/40, seconds per move.

    .venv/bin/python gt/style_report.py reports/rr1 [--reference]
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

VAL = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}


def side_stats(frames, side, result, reason, increment=2.0):
    import chess
    from referee import FowBoard
    from value.loss_anatomy import net_of, gain_for
    key = 'white' if side else 'black'
    tb = FowBoard()
    boards = [tb.copy(stack=False)]
    for p in range(1, len(frames)):
        tb.push(chess.Move.from_uci(frames[p]['move']))
        boards.append(tb.copy(stack=False))
    dec = []
    lost_hidden = lost_total = 0
    secs = []
    for p in range(len(frames) - 1):
        b = boards[p]
        mv = chess.Move.from_uci(frames[p + 1]['move'])
        if b.turn == side:
            c0, c1 = frames[p].get('clocks'), frames[p + 1].get('clocks')
            if c0 and c1:
                ci = 0 if side else 1
                secs.append(c0[ci] - c1[ci] + increment)
            mv_no = p // 2 + 1
            if mv_no >= 11:
                legal = list(b.pseudo_legal_moves)
                nets = {m: net_of(b, m, side)[0] for m in legal}
                if mv in nets:
                    x = b.copy(stack=False); x.turn = not side; x.ep_square = None
                    threat = gain_for(x, not side)
                    best, own = max(nets.values()), nets[mv]
                    avoid = own <= -2 and best > -2
                    dec.append({'mv': mv_no, 'avoid': avoid, 'walked': avoid and threat < 2,
                                'react': avoid and threat >= 2, 'unavoid': own <= -2 and best <= -2,
                                'missed': (not own <= -2) and best >= 2 and own <= best - 2,
                                'tension': float(np.mean([v <= -2 for v in nets.values()]))})
        else:
            victim = b.piece_at(mv.to_square)
            if victim is not None and victim.color == side and victim.piece_type in (2, 3, 4, 5):
                lost_total += 1
                if p >= 1:
                    seen = frames[p - 1][key]      # our view when we made our previous move
                    if seen[mv.from_square] == '?':
                        lost_hidden += 1
    def mat(i):
        if i >= len(boards):
            i = len(boards) - 1
        s = 0
        for pc in boards[i].piece_map().values():
            s += VAL[pc.piece_type] if pc.color == side else -VAL[pc.piece_type]
        return s
    score = {'1-0': 1.0, '0-1': 0.0, '1/2-1/2': 0.5}.get(result)
    if score is not None and not side:
        score = 1 - score
    return {'dec': dec, 'lost_hidden': lost_hidden, 'lost_total': lost_total, 'secs': secs,
            'plies': len(frames) - 1, 'score': score, 'reason': reason,
            'mat': [mat(39), mat(59), mat(79)]}


def tournament_job(path):
    g = json.loads(Path(path).read_text())
    out = []
    for side, name in ((True, g['white_name']), (False, g['black_name'])):
        if name in ('random', 'baseline'):
            continue
        out.append((name, side_stats(g['frames'], side, g['result'], g['reason'],
                                     g.get('timeControl', {}).get('incrementSeconds', 2.0))))
    return out


def arena_job(args):
    path, team = args
    d = json.load(gzip.open(path))
    side = d['white'] == team
    return [('TOP TEAMS (arena)', side_stats(d['frames'], side, d.get('result'), d.get('reason', '')))]


def summarise(name, S):
    dec = [x for s in S for x in s['dec']]
    rate = lambda k, lo=11, hi=999: np.mean([x[k] for x in dec if lo <= x['mv'] <= hi]) if dec else float('nan')
    sc = [s['score'] for s in S if s['score'] is not None]
    lh, lt = sum(s['lost_hidden'] for s in S), sum(s['lost_total'] for s in S)
    ends = defaultdict(int)
    for s in S:
        res = 'win' if s['score'] == 1 else 'loss' if s['score'] == 0 else 'draw'
        ends[f"{res}: {s['reason']}"] += 1
    return {
        'bot': name, 'games': len(S), 'score': np.mean(sc) if sc else float('nan'),
        'avoid': rate('avoid'), 'walked': rate('walked'), 'react': rate('react'),
        'avoid_11_20': rate('avoid', 11, 20), 'avoid_21_40': rate('avoid', 21, 40), 'avoid_41': rate('avoid', 41),
        'unavoid': rate('unavoid'), 'missed': rate('missed'), 'tension': rate('tension'),
        'hidden': lh / lt if lt else float('nan'), 'lost_per_game': lt / max(len(S), 1),
        'plies': np.median([s['plies'] for s in S]),
        'mat20': np.mean([s['mat'][0] for s in S]), 'mat30': np.mean([s['mat'][1] for s in S]),
        'mat40': np.mean([s['mat'][2] for s in S]),
        'secs': np.mean([t for s in S for t in s['secs']]) if any(s['secs'] for s in S) else float('nan'),
        'ends': dict(sorted(ends.items(), key=lambda x: -x[1])),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dir')
    ap.add_argument('--reference', action='store_true', help='add top teams\' arena games as a reference row')
    ap.add_argument('--jobs', type=int, default=14)
    args = ap.parse_args()
    files = sorted(str(f) for f in Path(args.dir).glob('*__*__*.json'))
    by = defaultdict(list)
    with Pool(args.jobs) as pool:
        for rows in pool.imap_unordered(tournament_job, files):
            for name, s in rows:
                by[name].append(s)
        if args.reference:
            from value.gap_breakdown import select_jobs
            from value.diag_teams import GROUPS
            top = set(next(iter(GROUPS.values())))
            jobs = [(f, t) for f, t, _ in select_jobs(30, 1400, 1750, '/nonexistent') if t in top]
            for rows in pool.imap_unordered(arena_job, jobs):
                for name, s in rows:
                    by[name].append(s)
    R = [summarise(n, S) for n, S in by.items()]
    R.sort(key=lambda r: -r['score'])
    json.dump(R, open(Path(args.dir) / 'style_report.json', 'w'), indent=1, default=float)
    pc = lambda v: f'{v:5.1%}' if v == v else '    -'
    print('per decision from move 11 (true board):')
    print(f"{'bot':18s} {'games':>5s} {'score':>6s} | {'avoid':>6s} {'walked':>6s} {'react':>6s} | {'11-20':>6s} {'21-40':>6s} {'41+':>6s} | "
          f"{'unavoid':>7s} {'missed':>6s} {'tension':>7s} | {'hidden':>6s} {'lost/g':>6s}")
    for r in R:
        print(f"{r['bot'][:18]:18s} {r['games']:5d} {pc(r['score'])} | {pc(r['avoid'])} {pc(r['walked'])} {pc(r['react'])} | "
              f"{pc(r['avoid_11_20'])} {pc(r['avoid_21_40'])} {pc(r['avoid_41'])} | {pc(r['unavoid']):>7s} {pc(r['missed'])} "
              f"{pc(r['tension']):>7s} | {pc(r['hidden'])} {r['lost_per_game']:6.1f}")
    print(f"\n{'bot':18s} {'plies':>6s} {'mat@20':>7s} {'mat@30':>7s} {'mat@40':>7s} {'s/move':>7s}   endings")
    for r in R:
        ends = ', '.join(f'{k} {v}' for k, v in list(r['ends'].items())[:5])
        print(f"{r['bot'][:18]:18s} {r['plies']:6.0f} {r['mat20']:+7.1f} {r['mat30']:+7.1f} {r['mat40']:+7.1f} {r['secs']:7.2f}   {ends}")


if __name__ == '__main__':
    main()
