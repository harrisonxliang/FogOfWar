"""Objective (opponent-agnostic) labels for the value network (v2).

From the true board at each frame, with the C++ FoW quiescence search
(captures only, best play by both sides), for the side to move s:
  gain  = (qsearch(board, s) - static material eval(board, s)) / 100, clipped to [0, 15]
          pawns s can win right now with best capture play (king capture -> 15)
Per example (viewer v): obj = +gain if v is to move else -gain   (what v can win / v can lose)
                        kc_us / kc_them = v / the opponent can capture the king now
These say what COULD happen against best play, never what an arena player did.
In FoW any enemy piece that can capture ours also sees it, so "the opponent
can win X" is realistic for these direct captures, not paranoid.

    .venv/bin/python -m value.labels_obj   # data/shards/arena30k_capmark_aux/{split}_obj.npz
"""
from __future__ import annotations

import gzip
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KING_CP = 50_000.0


def game_gains(gid: str):
    import chess
    from referee import FowBoard
    from bot.cpp_search import cpp_search, cpp_eval
    d = json.load(gzip.open(ROOT / f'data/raw/games/{gid}.json.gz'))
    gains, kcs = [], []
    for t, f in enumerate(d['frames']):
        b = FowBoard(None)
        for sq, c in enumerate(f['board']):
            if c != '-':
                b.set_piece_at(sq, chess.Piece.from_symbol(c))
        s = (t % 2 == 0)                     # White to move after an even number of plies
        b.turn = s
        q = cpp_search(b, s, 0)
        kcs.append(q >= KING_CP)
        gains.append(15.0 if q >= KING_CP else float(np.clip((q - cpp_eval(b, s, False)) / 100.0, 0, 15)))
    return np.array(gains, np.float32), np.array(kcs, bool)


def main():
    from value.train import load_split
    shards = ROOT / 'data/shards/arena30k_capmark'
    games = json.load(open(shards / 'meta.json'))['games']
    with Pool(14) as pool:
        res = pool.map(game_gains, [x['id'] for x in games], chunksize=32)
    dst = ROOT / 'data/shards/arena30k_capmark_aux'
    for split in ('train', 'val', 'test'):
        data = load_split(shards, split)
        g, v, t = data['game'].astype(np.int64), data['viewer'], data['t'].astype(np.int64)
        obj = np.zeros(len(t), np.float32); kc_us = np.zeros(len(t), np.float32); kc_them = np.zeros(len(t), np.float32)
        for gi in np.unique(g):
            rows = np.flatnonzero(g == gi)
            gain, kc = res[gi]
            tt = np.minimum(t[rows], len(gain) - 1)
            viewer_to_move = (tt % 2 == 0) == (v[rows] == 0)
            obj[rows] = np.where(viewer_to_move, gain[tt], -gain[tt])
            kc_us[rows] = viewer_to_move & kc[tt]
            kc_them[rows] = ~viewer_to_move & kc[tt]
        np.savez_compressed(dst / f'{split}_obj.npz', obj=obj, kc_us=kc_us, kc_them=kc_them)
        print(split, f'obj mean {obj.mean():+.3f} sd {obj.std():.3f}  P(opp can win >=2) {np.mean(obj <= -2):.3f}  '
              f'P(we can win >=2) {np.mean(obj >= 2):.3f}  kc_us {kc_us.mean():.4f}  kc_them {kc_them.mean():.4f}', flush=True)


if __name__ == '__main__':
    main()
