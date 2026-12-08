#!/usr/bin/env python3
"""Exposure of every piece to possible hidden attackers: lean bot vs v14 vs top teams.

After each of a side's moves, from its OWN observations via the relaxed tracker (which
never excludes the truth): which of its pieces could the opponent capture right away
from a square it cannot see? Blockers are its pieces and the opponent pieces it can
see; unknown squares are assumed empty.
  exposed value  sum of values of pieces with at least one possible hidden attacker
                 that is cheaper than the piece or that the piece is undefended against
  attackers      number of (hidden piece, square) possibilities attacking each piece
  king           possibilities attacking the king (separately)
Outcomes on the true board: material change over the next 6 plies <= -2; king
captured within the next 6 plies.

PRE-STATED CRITERIA: (1) top teams' exposure >= 30% lower than ours in moves 11-40
(value-weighted, and for the king); (2) exposure predicts the outcomes: AUC >= 0.6 for
material loss, >= 0.7 for king loss. If neither holds, exposure is not the lever.

    .venv/bin/python gt/exposure_check.py
"""
from __future__ import annotations

import gzip
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

VAL = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}
SYM = {'p': 1, 'n': 3, 'b': 3, 'r': 5, 'q': 9, 'k': 0}


def exposure(rt, known_after, side):
    """known_after: board with our pieces and the opponent pieces we see, after our move."""
    from gt.king_check import attacks
    import chess
    occ = set(known_after.piece_map())
    mine = {sq: pc for sq, pc in known_after.piece_map().items() if pc.color == side}
    out = {'value': 0.0, 'gross': 0.0, 'king': 0, 'attackers': 0}
    for sq, pc in mine.items():
        defended = bool(known_after.attackers(side, sq))
        n_att, cheap = 0, False
        for types, squares in rt.tokens:
            for s in squares:
                if s in mine:                     # we stand there: that piece was captured
                    continue
                for t in types:
                    if attacks(t, s, sq, occ, not side):
                        n_att += 1
                        if not defended or SYM[t] < VAL[pc.piece_type]:
                            cheap = True
                        break
        if pc.piece_type == chess.KING:
            out['king'] = n_att
        else:
            out['attackers'] += n_att
            if n_att:
                out['gross'] += VAL[pc.piece_type]
            if cheap:
                out['value'] += VAL[pc.piece_type]
    return out


def run(args):
    path, name, kind = args
    import chess
    from referee import FowBoard
    from gt.relax_tracker import RelaxStream
    g = json.load(gzip.open(path)) if kind == 'arena' else json.loads(Path(path).read_text())
    side = (g['white'] == name) if kind == 'arena' else (g['white_name'] == name)
    key = 'white' if side else 'black'
    fr = g['frames']
    rt = RelaxStream(side); tb = FowBoard(); boards = [tb.copy(stack=False)]
    for p in range(1, len(fr)):
        tb.push(chess.Move.from_uci(fr[p]['move'])); boards.append(tb.copy(stack=False))

    def mat(b):
        return sum((VAL[x.piece_type] if x.color == side else -VAL[x.piece_type]) for x in b.piece_map().values())

    king_lost_at = None
    if boards[-1].king(side) is None or (boards[-1].turn != side and boards[-1].is_attacked_by(not side, boards[-1].king(side))):
        king_lost_at = len(fr) - 1
    res = g.get('result'); reason = g.get('reason', '')
    lost = (res == ('0-1' if side else '1-0'))
    if lost and 'King' in reason:
        king_lost_at = len(fr) - 1
    rows = []
    rt.update(fr[0][key])
    for p in range(1, len(fr)):
        mv = chess.Move.from_uci(fr[p]['move'])
        ours = boards[p - 1].turn == side
        if ours:
            rt.record_move(mv)
        rt.update(fr[p][key])
        if ours and p + 1 < len(fr):
            obs = fr[p][key]                      # our view right after our move
            known = chess.Board(None)
            for sq, ch in enumerate(obs):
                if ch not in '?-':
                    known.set_piece_at(sq, chess.Piece.from_symbol(ch))
            known.turn = not side
            e = exposure(rt, known, side)
            later = mat(boards[min(p + 6, len(boards) - 1)]) - mat(boards[p])
            rows.append({'mv': (p - 1) // 2 + 1, **e, 'mat_loss': later <= -2,
                         'king_loss': king_lost_at is not None and king_lost_at - p <= 6})
    return name if kind != 'lean' else 'lean', rows


def auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return float('nan')
    pos, neg = s[y], s[~y]
    if len(pos) * len(neg) > 4e7:
        rng = np.random.default_rng(0); neg = rng.choice(neg, int(4e7 // len(pos)), replace=False)
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main():
    from value.gap_breakdown import select_jobs
    from value.diag_teams import GROUPS
    top = set(next(iter(GROUPS.values())))
    jobs = [(str(f), 'lean_q20_r512', 'lean') for f in sorted((ROOT / 'reports/games1').glob('*__*__*.json'))]
    jobs += [(str(f), "baby there's no plane", 'arena') for f in sorted(Path('/tmp/claude-1000/s/398233321973/scratchpad/v14').glob('*.json.gz'))]
    jobs += [(f, t, 'arena') for f, t, _ in select_jobs(30, 1400, 1750, '/nonexistent') if t in top]
    with Pool(14) as pool:
        res = pool.map(run, jobs, chunksize=2)
    G = {'lean bot': [], 'v14': [], 'top teams': []}
    for name, rows in res:
        G['lean bot' if name == 'lean' else 'v14' if name == "baby there's no plane" else 'top teams'] += rows
    json.dump({k: v for k, v in G.items()}, open(ROOT / 'reports/games1/exposure_check.json', 'w'))
    print('(1) exposure after own moves, moves 11-40 (mean)')
    print(f"   {'group':10s} {'n':>6s} {'exposed value':>13s} {'gross value':>11s} {'attackers':>9s} {'king attackers':>14s} {'king exposed':>12s}")
    base = None
    for g, R in G.items():
        R = [r for r in R if 11 <= r['mv'] <= 40]
        v = [np.mean([r[k] for r in R]) for k in ('value', 'gross', 'attackers', 'king')]
        ke = np.mean([r['king'] > 0 for r in R])
        print(f'   {g:10s} {len(R):6d} {v[0]:13.2f} {v[1]:11.2f} {v[2]:9.2f} {v[3]:14.2f} {ke:12.1%}')
    print('\n(2) does exposure predict what happens next? AUC (all moves)')
    for g, R in G.items():
        print(f"   {g:10s} material loss <= -2 in 6 plies: exposed value {auc([r['value'] for r in R], [r['mat_loss'] for r in R]):.3f}, "
              f"attackers {auc([r['attackers'] for r in R], [r['mat_loss'] for r in R]):.3f} (base rate {np.mean([r['mat_loss'] for r in R]):.1%})   |   "
              f"king lost in 6 plies: king attackers {auc([r['king'] for r in R], [r['king_loss'] for r in R]):.3f} (base rate {np.mean([r['king_loss'] for r in R]):.2%})")


if __name__ == '__main__':
    main()
