#!/usr/bin/env python3
"""Correctness checks for ft_gtcfr.

1. Perfect information (sets keyed by the full board), one board, full-width 2 plies after
   the root move, exact kernel (no pruning): the value of every root move against their best
   response must equal the kernel's own minimax (ft_root_search depth 2 + leaf depth).
2. Same board, real information sets: values can only drop (we may not react to what we
   cannot see), never rise above the perfect-information values.
3. Many boards, growth on: runs, the root strategy is a distribution, q >= qbr.

    .venv/bin/python gt/gtcfr_test.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import chess  # noqa: E402

from referee import FowBoard  # noqa: E402
from gt.gtcfr import gtcfr  # noqa: E402
from gt.rsearch import root_search, FLAGS_EXACT  # noqa: E402
from gt.solver import wp, KING  # noqa: E402

FENS = [
    'r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 2 3',
    'r3k2r/ppp2ppp/2n1bn2/3qp3/3P4/2N1BN2/PPP2PPP/R2QK2R w KQkq - 0 9',
    '6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1',
    '4k3/8/8/3q4/8/8/3Q4/4K3 b - - 0 1',
]


def to_wp(v):
    return np.where(v >= KING, 1.0, np.where(v <= -KING, 0.0, wp(v)))


def main():
    worst = 0.0
    for fen in FENS:
        b = FowBoard(fen)
        me = b.turn
        moves = list(b.pseudo_legal_moves)
        for leaf_depth in (0, 1):
            ref, _, _, _ = root_search(b, me, moves, 2 + leaf_depth, flags=FLAGS_EXACT)
            ref = to_wp(ref)
            r = gtcfr([b], [1.0], me, moves, seconds=0.0, leaf_depth=leaf_depth, flags=0, full_plies=2,
                      perfect=True, min_iters=3000)
            got = np.array([r['qbr'][m.uci()] for m in moves])
            err = np.abs(got - ref).max()
            worst = max(worst, err)
            ri = gtcfr([b], [1.0], me, moves, seconds=0.0, leaf_depth=leaf_depth, flags=0, full_plies=2,
                       perfect=False, min_iters=3000)
            gi = np.array([ri['qbr'][m.uci()] for m in moves])
            rise = (gi - got).max()
            print(f'{fen[:40]:40s} d{leaf_depth}: moves {len(moves):2d}  max |perfect - minimax| {err:.2e}  '
                  f'infoset - perfect max {rise:+.2e} mean {np.mean(gi - got):+.4f}  '
                  f'sets {r["stats"]["sets"]}/{ri["stats"]["sets"]}')
            assert rise < 2e-3, 'information sets raised a value'
    print(f'worst minimax mismatch {worst:.2e}')
    assert worst < 2e-3

    # growth on a few boards
    b = FowBoard(FENS[1])
    boards = [b]
    for uci in ('a7a6', 'h7h6', 'b7b6'):
        x = FowBoard(FENS[1]); x.turn = chess.BLACK; x.push(chess.Move.from_uci(uci)); x.turn = chess.WHITE
        boards.append(x)
    moves = list(b.pseudo_legal_moves)
    r = gtcfr(boards, [1, 1, 1, 1], chess.WHITE, moves, seconds=1.0, leaf_depth=1)
    s = np.array(list(r['sigma'].values()))
    print('growth:', r['stats'], 'sigma sum', s.sum())
    assert abs(s.sum() - 1) < 1e-6
    assert all(r['q'][u] >= r['qbr'][u] - 1e-9 for u in r['q'])
    top = sorted(r['sigma'], key=lambda u: -r['sigma'][u])[:5]
    print('top by sigma:', [(u, round(r['sigma'][u], 3), round(r['q'][u], 3), round(r['qbr'][u], 3), round(r['leaf'][u], 3)) for u in top])
    print('ok')


if __name__ == '__main__':
    main()
