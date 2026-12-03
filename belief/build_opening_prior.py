#!/usr/bin/env python3
"""Build the opening position-frequency prior from the arena replay corpus.

P(full position | ply) ~ how often that exact position occurred at that ply in the
corpus. Held-out (36 games, plies 2-16, |S| 4-1536): capmark/3 alone +1.58 nats
over uniform on the true world, this prior alone +1.51, combined +1.94 (a=0.1);
the true position had been seen 62% of the time. Used by bot/opening_prior.py.

    .venv/Scripts/python belief/build_opening_prior.py local_games/arena_bulk \
        --out belief/opening_prior.npz --max-ply 16

Output: npz with sorted uint64 keys (blake2b-8 of "ply:board64") and uint32 counts.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import time

import numpy as np


def key_of(ply: int, board64: str) -> int:
    return int.from_bytes(hashlib.blake2b(f'{ply}:{board64}'.encode(), digest_size=8).digest(), 'little')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('corpus')
    ap.add_argument('--out', default='belief/opening_prior.npz')
    ap.add_argument('--max-ply', type=int, default=16)
    ap.add_argument('--min-count', type=int, default=1)
    args = ap.parse_args()
    t0 = time.time()
    counts = collections.Counter()
    games = 0
    for fn in os.listdir(args.corpus):
        if not fn.endswith('.json'):
            continue
        try:
            g = json.load(open(os.path.join(args.corpus, fn), encoding='utf-8'))
        except Exception:
            continue
        frames = g.get('frames') or []
        if len(frames) < 8:
            continue
        games += 1
        for i in range(1, min(args.max_ply + 1, len(frames))):
            counts[key_of(i, frames[i]['board'])] += 1
    items = sorted((k, c) for k, c in counts.items() if c >= args.min_count)
    keys = np.array([k for k, _ in items], dtype=np.uint64)
    vals = np.array([c for _, c in items], dtype=np.uint32)
    np.savez_compressed(args.out, keys=keys, counts=vals, max_ply=np.int32(args.max_ply),
                        games=np.int32(games))
    size = os.path.getsize(args.out) / 2**20
    print(f'{games} games -> {len(keys)} (ply, position) keys, {size:.1f} MiB, {time.time()-t0:.0f}s -> {args.out}')


if __name__ == '__main__':
    main()
