"""Dense per-position targets for the value network (v1), from the true boards in each replay.

For an example (game, viewer, frame t), with mat_v(t) the viewer's material
minus the opponent's (pawns, true board) and T the last frame:
  d4, d8, d16   mat_v(min(t+k, T)) - mat_v(t): material change over the next 2, 4, 8 moves
  drop2         d4 <= -2: the viewer is net down a piece-ish within 2 moves
  king8         the game ends by capture of the viewer's king within 8 plies
These are labels about the future of the game, never about which move anyone played.

    .venv/bin/python -m value.labels   # writes data/shards/arena30k_capmark_aux/{split}.npz
"""
from __future__ import annotations

import gzip
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VAL = {c: v for c, v in zip('PNBRQKpnbrqk', [1, 3, 3, 5, 9, 0, -1, -3, -3, -5, -9, 0])}


def game_material(gid: str):
    d = json.load(gzip.open(ROOT / f'data/raw/games/{gid}.json.gz'))
    mat = np.array([sum(VAL.get(c, 0) for c in f['board']) for f in d['frames']], dtype=np.int16)
    king = 'King' in (d.get('reason') or '')
    return mat, d.get('result'), king


def build(shards: Path, split: str, games: list[dict], cache: dict) -> dict[str, np.ndarray]:
    from value.train import load_split
    data = load_split(shards, split)
    g, v, t = data['game'].astype(np.int64), data['viewer'], data['t'].astype(np.int64)
    n = len(t)
    out = {k: np.zeros(n, np.float32) for k in ('d4', 'd8', 'd16', 'drop2', 'king8')}
    for gi in np.unique(g):
        rows = np.flatnonzero(g == gi)
        mat, result, king = cache[games[gi]['id']]
        T = len(mat) - 1
        sign = np.where(v[rows] == 0, 1, -1)
        tt = np.minimum(t[rows], T)
        base = mat[tt] * sign
        for k, name in ((4, 'd4'), (8, 'd8'), (16, 'd16')):
            out[name][rows] = np.clip(mat[np.minimum(tt + k, T)] * sign - base, -15, 15)
        out['drop2'][rows] = out['d4'][rows] <= -2
        if king and result in ('1-0', '0-1'):
            loser_white = result == '0-1'
            lost = (v[rows] == 0) == loser_white
            out['king8'][rows] = lost & (T - tt <= 8)
    return out


def main():
    shards = ROOT / 'data/shards/arena30k_capmark'
    games = json.load(open(shards / 'meta.json'))['games']
    with Pool(14) as pool:
        mats = pool.map(game_material, [x['id'] for x in games], chunksize=64)
    cache = {x['id']: m for x, m in zip(games, mats)}
    dst = ROOT / 'data/shards/arena30k_capmark_aux'
    dst.mkdir(exist_ok=True)
    for split in ('train', 'val', 'test'):
        out = build(shards, split, games, cache)
        np.savez_compressed(dst / f'{split}.npz', **out)
        print(split, {k: (round(float(a.mean()), 3), round(float(a.std()), 3)) for k, a in out.items()}, flush=True)


if __name__ == '__main__':
    main()
