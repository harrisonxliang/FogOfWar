#!/usr/bin/env python3
"""Is worst-case king safety over the relaxed tracker usable, or paranoid?

A move is KING-UNSAFE if, after it, some opponent token could capture our king
immediately: some possible type on some possible square attacks the king's square,
with our pieces and the opponent pieces we can see as the only blockers (unknown
squares assumed empty: the worst case). Sound by construction: if the opponent can
really capture our king after the move, the move is flagged.

Reports, per decision: whether at least one legal move is king-safe; whether the move
actually played was flagged; for moves that really allowed king capture (true board):
flagged? safe alternative existed?

    .venv/bin/python gt/king_check.py --games reports/games1 --side-name lean_q20_r512
    .venv/bin/python gt/king_check.py --arena <dir> --side-name "baby there's no plane"
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

KNIGHT = ((1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1))
KINGD = ((1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1))


def attacks(t, s, k, occ, opp_white):
    """Does an opponent piece of type t on s attack square k (occ = blocking squares)?"""
    fs, rs, fk, rk = s & 7, s >> 3, k & 7, k >> 3
    df, dr = fk - fs, rk - rs
    if t == 'n':
        return (df, dr) in KNIGHT
    if t == 'k':
        return max(abs(df), abs(dr)) == 1
    if t == 'p':
        return abs(df) == 1 and dr == (1 if opp_white else -1)
    if t in 'brq':
        diag, orth = abs(df) == abs(dr) and df != 0, (df == 0) != (dr == 0)
        if not ((t in 'bq' and diag) or (t in 'rq' and orth)):
            return False
        sf, sr = (df > 0) - (df < 0), (dr > 0) - (dr < 0)
        f, r = fs + sf, rs + sr
        while (f, r) != (fk, rk):
            if (r * 8 + f) in occ:
                return False
            f += sf; r += sr
        return True
    return False


def unsafe_moves(rt, obs, side, legal):
    """Set of moves after which some token could capture our king (worst case)."""
    import chess
    known = chess.Board(None)
    for sq, ch in enumerate(obs):
        if ch not in '?-':
            known.set_piece_at(sq, chess.Piece.from_symbol(ch))
    known.turn = side
    out = set()
    for m in legal:
        b = known.copy(stack=False)
        try:
            b.push(m)
        except Exception:                       # noqa: BLE001  (move only legal on hidden squares)
            out.add(m); continue
        k = b.king(side)
        if k is None:
            out.add(m); continue
        occ = set(b.piece_map())
        mine = {sq for sq, pc in b.piece_map().items() if pc.color == side}
        hit = False
        for types, squares in rt.tokens:
            for s in squares:
                if s in mine:                     # we now stand there: that piece was captured
                    continue
                if any(attacks(t, s, k, occ, not side) for t in types):
                    hit = True; break
            if hit:
                break
        if hit:
            out.add(m)
    return out


def run(args):
    path, name, arena = args
    import chess
    from referee import FowBoard
    from gt.relax_tracker import RelaxStream
    g = json.load(gzip.open(path)) if arena else json.loads(Path(path).read_text())
    side = (g['white'] == name) if arena else (g['white_name'] == name)
    key = 'white' if side else 'black'
    fr = g['frames']
    rt = RelaxStream(side); tb = FowBoard(); rows = []
    rt.update(fr[0][key])
    for p in range(1, len(fr)):
        mv = chess.Move.from_uci(fr[p]['move'])
        if tb.turn == side:
            legal = list(tb.pseudo_legal_moves)
            bad = unsafe_moves(rt, fr[p - 1][key], side, legal)
            real = set()
            for m in legal:                       # true board: can the opponent take our king after m?
                x = tb.copy(stack=False); x.push(m)
                kk = x.king(side)
                if kk is None or x.is_attacked_by(not side, kk):
                    real.add(m)
            rows.append({'mv': (p - 1) // 2 + 1, 'n': len(legal), 'n_unsafe': len(bad), 'played_unsafe': mv in bad,
                         'played_real': mv in real, 'real_flagged': all(m in bad for m in real),
                         'safe_exists': len(bad) < len(legal), 'real_safe_exists': len(real) < len(legal)})
            rt.record_move(mv)
        tb.push(mv)
        rt.update(fr[p][key])
    return Path(path).name, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--games'); ap.add_argument('--arena'); ap.add_argument('--side-name', required=True)
    args = ap.parse_args()
    if args.games:
        files = [str(f) for f in sorted(Path(args.games).glob('*__*__*.json')) if args.side_name in f.name]; arena = False
    else:
        files = [str(f) for f in sorted(Path(args.arena).glob('*.json.gz'))]; arena = True
    with Pool(14) as pool:
        res = pool.map(run, [(f, args.side_name, arena) for f in files])
    rows = [r for _, rs in res for r in rs]
    print(f'{len(res)} games, {len(rows)} decisions')
    print(f"  soundness: every move that really allowed king capture was flagged in {np.mean([r['real_flagged'] for r in rows]):.2%} of decisions")
    for lo, hi in ((1, 10), (11, 20), (21, 30), (31, 40), (41, 999)):
        R = [r for r in rows if lo <= r['mv'] <= hi]
        if R:
            print(f"  moves {lo:2d}-{hi if hi < 999 else '':3}  a king-safe move exists {np.mean([r['safe_exists'] for r in R]):6.1%}   "
                  f"share of legal moves flagged {np.mean([r['n_unsafe'] / r['n'] for r in R]):6.1%}   played move flagged {np.mean([r['played_unsafe'] for r in R]):6.1%}   n={len(R)}")
    rk = [r for r in rows if r['played_real']]
    print(f"  moves actually played that allowed king capture: {len(rk)}; a king-safe move (by this check) existed in {sum(r['safe_exists'] for r in rk)}; "
          f"a really safe move existed in {sum(r['real_safe_exists'] for r in rk)}")


if __name__ == '__main__':
    main()
