"""Where does the gap to top teams live? Two diagnostics, from each team's own point of view.

At every decision point of the measured team (its turn to move), by move number:
  A. danger density (true board):
       hang_share    share of its legal moves that lose >= 2 pawns net
                     (captured - opponent's best capture gain, C++ FoW quiescence)
       hidden_att    its non-pawn pieces currently attacked by an enemy piece on a
                     square it cannot see
       fog_exposed   its non-pawn pieces that a knight or a queen-line from some unseen
                     square could attack (path clear on the true board)
  B. uncertainty: log10 of the C++ tracker's consistent-board count from the team's
     own observations (capped at 100k), and the share of enemy pieces it can see.

    .venv/bin/python -m value.diag_teams --per-team 40
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
US = "baby there's no plane"
GROUPS = {'top (2030-2210)': ['Greek Gift', 'Foggy Fischer', 'Farsight', 'duck', 'Next', 'Knight Vision'],
          'mid (1860-1920)': ['Strongly Invisible', 'Crimson Fog', 'sillygeese', 'Fogitos'],
          'low (1660-1780)': ['Instructors', 'Mist Opportunities', 'IAmAVirus'],
          'us (v14)': [US]}
VAL = {1: 1.0, 2: 3.0, 3: 3.0, 4: 5.0, 5: 9.0, 6: 15.0}


def phase(move_no):
    return '01-10' if move_no <= 10 else '11-20' if move_no <= 20 else '21-30' if move_no <= 30 else '31-40' if move_no <= 40 else '41+'


def game_job(args):
    path, team = args
    import chess
    from referee import FowBoard, fow_moves
    from tracker.cpp_tracker import CppTracker
    from bot.cpp_search import cpp_search, cpp_eval
    d = json.load(gzip.open(path))
    me = d['white'] == team
    key = 'white' if me else 'black'
    fr = d['frames']
    tr = CppTracker(me, cap=100_000, seed=0, time_budget=0.5)
    fb = FowBoard()
    rows = []
    for p in range(len(fr) - 1):
        if p > 0:
            fb.push(chess.Move.from_uci(fr[p]['move']))
        obs = fr[p][key]
        tr.update(obs)
        if (p + 1) % 2 == (1 if me else 0):           # our turn at frame p
            mv_no = p // 2 + 1
            # A. danger density on the true board
            legal = list(fow_moves(fb))
            hang = 0
            played = fr[p + 1]['move'] if p + 1 < len(fr) else None
            chosen_net, best_net = None, -99.0
            for m in legal:
                v = fb.piece_at(m.to_square)
                cap = VAL[v.piece_type] if v is not None and v.color != me else 0.0
                x = fb.copy(stack=False); x.push(m)
                q = cpp_search(x, not me, 0)
                gain = 15.0 if q >= 50_000 else max(0.0, (q - cpp_eval(x, not me, False)) / 100.0)
                hang += (cap - gain) <= -2
                best_net = max(best_net, cap - gain)
                if m.uci() == played:
                    chosen_net = cap - gain
            unseen = [s for s, c in enumerate(obs) if c == '?']
            hidden_att = fog_exp = 0
            for sq, pc in fb.piece_map().items():
                if pc.color != me or pc.piece_type in (chess.PAWN, chess.KING):
                    continue
                if any(obs[a] == '?' for a in fb.attackers(not me, sq)):
                    hidden_att += 1
                exposed = False
                for s in unseen:
                    if chess.square_distance(s, sq) <= 2 and (chess.BB_KNIGHT_ATTACKS[s] & chess.BB_SQUARES[sq]):
                        exposed = True; break
                    if fb.piece_at(s) is None or fb.piece_at(s).color != me:
                        ray = chess.SquareSet.ray(s, sq)
                        if ray and not (chess.SquareSet.between(s, sq) & fb.occupied):
                            exposed = True; break
                fog_exp += exposed
            n_enemy = sum(1 for pc in fb.piece_map().values() if pc.color != me)
            seen_enemy = sum(1 for c in obs if (c.islower() if me else c.isupper()) and c not in '?-')
            if chosen_net is None:
                chosen_net = best_net
            rows.append({'phase': phase(mv_no), 'chosen_hang': float(chosen_net <= -2),
                         'avoidable': float(chosen_net <= -2 and best_net > -2),
                         'hang_share': hang / max(1, len(legal)), 'hidden_att': hidden_att,
                         'fog_exposed': fog_exp, 'logS': float(np.log10(max(1, tr.size()))),
                         'seen_enemy': seen_enemy / max(1, n_enemy)})
            if p + 1 < len(fr):
                tr.record_move(chess.Move.from_uci(fr[p + 1]['move']))
    return team, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-team', type=int, default=40)
    ap.add_argument('--us-dir', default='/tmp/claude-1000/s/398233321973/scratchpad/v14')
    ap.add_argument('--jobs', type=int, default=14)
    ap.add_argument('--matched', action='store_true', help='opponents rated 1400-1750 for every group')
    args = ap.parse_args()
    root = ROOT / 'data/raw_recent'
    idx = [json.loads(l) for l in open(root / 'index.jsonl')]
    jobs, per = [], collections.Counter()
    names = {t for g in GROUPS.values() for t in g if t != US}
    for r in idx:
        for team in (r['white'], r['black']):
            if team in names and per[team] < args.per_team and (root / f"games/{r['id']}.json.gz").exists():
                jobs.append((str(root / f"games/{r['id']}.json.gz"), team)); per[team] += 1
    for f in sorted(Path(args.us_dir).glob('*.json.gz'))[:args.per_team]:
        jobs.append((str(f), US))
    if args.matched:
        from value.gap_breakdown import select_jobs
        jobs = [(f, t) for f, t, _ in select_jobs(args.per_team, 1400, 1750, args.us_dir)]
        per = collections.Counter(t for _, t in jobs)
    with Pool(args.jobs) as pool:
        res = pool.map(game_job, jobs, chunksize=1)
    team_group = {t: g for g, ts in GROUPS.items() for t in ts}
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for team, rows in res:
        for r in rows:
            for k in ('chosen_hang', 'avoidable', 'hang_share', 'hidden_att', 'fog_exposed', 'logS', 'seen_enemy'):
                agg[(team_group[team], r['phase'])][k].append(r[k])
    print(f'games per team: {dict(per)}; us {min(args.per_team, len(list(Path(args.us_dir).glob("*.json.gz"))))}\n')
    for title, k, fmt in (('C1. chosen move loses >= 2 pawns net on the true board', 'chosen_hang', '{:6.1%}'),
                          ('C2. ... while a move that does not existed (avoidable)', 'avoidable', '{:6.1%}'),
                          ('A1. share of legal moves that lose >= 2 pawns (true board)', 'hang_share', '{:6.1%}'),
                          ('A2. own pieces attacked from squares we cannot see', 'hidden_att', '{:6.2f}'),
                          ('A3. own pieces exposed to some unseen square (knight jump or open line)', 'fog_exposed', '{:6.2f}'),
                          ('B1. uncertainty: log10(# boards consistent with our observations), cap 5.0', 'logS', '{:6.2f}'),
                          ('B2. share of enemy pieces we can currently see', 'seen_enemy', '{:6.1%}')):
        print(title)
        print(f"   {'group':18s}" + ''.join(f'{ph:>9s}' for ph in ('01-10', '11-20', '21-30', '31-40', '41+')))
        for g in GROUPS:
            cells = []
            for ph in ('01-10', '11-20', '21-30', '31-40', '41+'):
                v = agg[(g, ph)][k]
                cells.append(f'{fmt.format(np.mean(v)):>9s}' if len(v) >= 20 else f'{"-":>9s}')
            print(f'   {g:18s}' + ''.join(cells))
        print()


if __name__ == '__main__':
    main()
