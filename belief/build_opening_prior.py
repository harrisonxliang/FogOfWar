#!/usr/bin/env python3
"""Build the opening position-frequency prior from the arena replay corpus.

P(full position | ply) ~ how often that exact position occurred at that ply in the
corpus. Held-out (36 games, plies 2-16, |S| 4-1536): capmark/3 alone +1.58 nats
over uniform on the true world, this prior alone +1.51, combined +1.94 (a=0.1);
the true position had been seen 62% of the time. Used by bot/opening_prior.py.

    .venv/Scripts/python belief/build_opening_prior.py local_games/arena_bulk \
        --out belief/opening_prior.npz --max-ply 16

Several corpora and recency weighting (CANDIDATES #9): the field's openings drift
week to week, so each game can be weighted 2^(-age_days / half_life) with age
measured from the newest game in the input. 0 (default) = unweighted, as above.

    .venv/Scripts/python belief/build_opening_prior.py --games local_games/arena_bulk \
        --games local_games/arena_dec8 --half-life-days 4 \
        --exclude-player 7dc3edba21131fbbf01ed960fc49e2aa --out belief/opening_prior_dec8.npz

Input layouts: flat {id}.json (local_games/arena_bulk) and/or games/{id}.json.gz
(belief/download.py). --exclude-player skips games by player name or playerId (our
own games, so the table stays held-out for our replays).

Output: npz with sorted uint64 keys (blake2b-8 of "ply:board64") and counts: uint32
occurrences when unweighted, float32 weight sums when weighted. The scale of a weighted
table matters to the bot (it adds log(count + opening_alpha)): --weight-norm newest
(default) gives the newest game weight 1.0, so old games count for less than today
and alpha smooths relatively more; --weight-norm mean rescales so the mean game
weight is 1.0, the same scale as an unweighted build of the same games.
--min-count always applies to the raw number of games the position occurred in.
"""
from __future__ import annotations

import argparse
import collections
import datetime as _dt
import gzip
import hashlib
import json
import os
import time

import numpy as np


def key_of(ply: int, board64: str) -> int:
    return int.from_bytes(hashlib.blake2b(f'{ply}:{board64}'.encode(), digest_size=8).digest(), 'little')


def iter_replay_files(roots):
    """Replay files under each root: {id}.json / {id}.json.gz in the root itself or in root/games."""
    for root in roots:
        for d in (root, os.path.join(root, 'games')):
            if not os.path.isdir(d):
                continue
            for fn in os.listdir(d):
                if fn.endswith('.json') or fn.endswith('.json.gz'):
                    yield os.path.join(d, fn)


def load_replay(path: str) -> dict:
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as fh:
        return json.load(fh)


def created_ts(g: dict) -> float | None:
    """createdAt ('2026-11-27T06:08:52.486209099+00:00', always UTC) -> epoch seconds."""
    s = g.get('createdAt') or ''
    try:
        return _dt.datetime.strptime(s[:19], '%Y-%m-%dT%H:%M:%S').replace(tzinfo=_dt.timezone.utc).timestamp()
    except ValueError:
        return None


def is_excluded(g: dict, excluded: set[str]) -> bool:
    return bool(excluded) and any(str(g.get(k)) in excluded
                                  for k in ('white', 'black', 'whitePlayerId', 'blackPlayerId'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('corpus', nargs='?', help='replay directory (same as --games)')
    ap.add_argument('--games', action='append', default=[], metavar='DIR', help='replay directory; repeatable')
    ap.add_argument('--out', default='belief/opening_prior.npz')
    ap.add_argument('--max-ply', type=int, default=16)
    ap.add_argument('--min-count', type=int, default=1, help='keep positions seen in at least this many games')
    ap.add_argument('--half-life-days', type=float, default=0.0,
                    help='weight each game 2^(-age_days / this); 0 = unweighted (default)')
    ap.add_argument('--weight-norm', choices=('newest', 'mean'), default='newest',
                    help="weighted builds: newest game = 1.0 (default) or mean game weight = 1.0")
    ap.add_argument('--exclude-player', action='append', default=[], metavar='NAME_OR_ID',
                    help='skip games with this player name or playerId; repeatable')
    args = ap.parse_args()
    roots = ([args.corpus] if args.corpus else []) + args.games
    if not roots:
        ap.error('give a replay directory (positional or --games)')
    excluded = set(args.exclude_player)
    t0 = time.time()
    per_game: list[tuple[float | None, list[int]]] = []
    skipped_excluded = skipped_undated = 0
    for path in iter_replay_files(roots):
        try:
            g = load_replay(path)
        except Exception:
            continue
        frames = g.get('frames') or []
        if len(frames) < 8:
            continue
        if is_excluded(g, excluded):
            skipped_excluded += 1
            continue
        ts = created_ts(g)
        if args.half_life_days > 0 and ts is None:
            skipped_undated += 1
            continue
        per_game.append((ts, [key_of(i, frames[i]['board']) for i in range(1, min(args.max_ply + 1, len(frames)))]))
    games = len(per_game)
    raw = collections.Counter()
    if args.half_life_days > 0:
        newest = max(ts for ts, _ in per_game)
        wsum: dict[int, float] = collections.defaultdict(float)
        weight_total = 0.0
        for ts, keys in per_game:
            w = 2.0 ** (-(newest - ts) / 86400.0 / args.half_life_days)
            weight_total += w
            for k in keys:
                raw[k] += 1
                wsum[k] += w
        if args.weight_norm == 'mean':
            scale = games / weight_total
            for k in wsum:
                wsum[k] *= scale
    else:
        for _, keys in per_game:
            raw.update(keys)
        wsum, weight_total = raw, float(games)
    items = sorted((k, wsum[k]) for k, c in raw.items() if c >= args.min_count)
    keys = np.array([k for k, _ in items], dtype=np.uint64)
    vals = np.array([v for _, v in items], dtype=np.uint32 if args.half_life_days <= 0 else np.float32)
    np.savez_compressed(args.out, keys=keys, counts=vals, max_ply=np.int32(args.max_ply),
                        games=np.int32(games), half_life_days=np.float32(args.half_life_days),
                        effective_games=np.float32(weight_total))
    size = os.path.getsize(args.out) / 2**20
    extra = f', {skipped_excluded} excluded' if excluded else ''
    extra += f', {skipped_undated} undated skipped' if skipped_undated else ''
    extra += (f', effective games {weight_total:.0f} (half-life {args.half_life_days:g} d, norm {args.weight_norm})'
              if args.half_life_days > 0 else '')
    print(f'{games} games{extra} -> {len(keys)} (ply, position) keys, {size:.1f} MiB, {time.time()-t0:.0f}s -> {args.out}')


if __name__ == '__main__':
    main()
