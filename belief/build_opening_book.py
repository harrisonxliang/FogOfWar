"""Build belief/opening_book.json: the observation-keyed opening book (CANDIDATES #7, lane C1).

Full rebuild from replays (local_games/arena_bulk, ~31k games, a few minutes):
    .venv\\Scripts\\python belief/build_opening_book.py --games local_games/arena_bulk \\
        --leaderboard <leaderboard json with players[].name/rating> --out belief/opening_book.json

Convert the lane's prototype table (same schema, no replay pass):
    .venv\\Scripts\\python belief/build_opening_book.py --from-prototype <book_v1.json> --out belief/opening_book.json

Pipeline (lane C's book_final.py, cleaned):
  1. Extract from every replay the first --max-ply decisions as (k, obs, move): k = frame index
     (1-based ply of the move), mover = white if k is odd, obs = frames[k-1][mover] (64 chars).
     Games with < 4 frames and games involving --exclude-player (our own bot) are skipped.
  2. Keep decisions whose mover has leaderboard rating >= --min-rating (1700) and whose opponent
     is rated; record (mover, residual) where residual = score - Elo expectation.
  3. Per node (k, obs): node_mean over all decisions; per move: n, players (>= 5 games each),
     balanced = mean of per-player means; candidates need players >= 3 and n >= 30;
     adj = node_mean + (balanced - node_mean) * n / (n + 100); best = max adj; edge = adj - node_mean.
  4. Ship nodes with edge >= --min-edge (0.02) and node n >= --min-node (100), keyed by
     str(int.from_bytes(blake2b(f'{k}:{obs}', digest_size=8), 'little')).
Output: {"meta": {built, source, filters, n_entries}, "entries": {hash: {k, move, edge, n, n_move, players}}}.
"""
from __future__ import annotations

import argparse
import collections
import datetime as _dt
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

K0 = 100.0


def key_hash(k: int, obs: str) -> int:
    return int.from_bytes(hashlib.blake2b(f'{k}:{obs}'.encode(), digest_size=8).digest(), 'little')


def extract_one(args):
    path, max_ply = args
    try:
        with open(path, encoding='utf-8') as fh:
            g = json.load(fh)
        frames = g.get('frames') or []
        if len(frames) < 4:
            return None
        recs = []
        for k in range(1, min(max_ply, len(frames) - 1) + 1):
            mv = frames[k].get('move')
            if not mv:
                break
            mover = 'white' if k % 2 == 1 else 'black'
            obs = frames[k - 1].get(mover)
            if not obs or len(obs) != 64:
                break
            recs.append((k, obs, mv))
        return (g.get('white'), g.get('black'), g.get('result'), recs)
    except Exception:
        return None


def elo_expect(rm: float, ro: float) -> float:
    return 1.0 / (1.0 + 10 ** ((ro - rm) / 400.0))


def score_for(result: str, white: bool) -> float:
    if result == '1/2-1/2':
        return 0.5
    return 1.0 if (result == '1-0') == white else 0.0


def build_table(games, ratings, min_rating, exclude):
    T = collections.defaultdict(lambda: collections.defaultdict(list))
    for w, b, result, recs in games:
        if exclude and exclude in (w, b):
            continue
        for k, obs, mv in recs:
            white = k % 2 == 1
            mover, opp = (w, b) if white else (b, w)
            rm, ro = ratings.get(mover), ratings.get(opp)
            if rm is None or ro is None or rm < min_rating:
                continue
            T[(k, obs)][mv].append((mover, score_for(result, white) - elo_expect(rm, ro)))
    return T


def move_stats(lst):
    byp = collections.defaultdict(list)
    for p, r in lst:
        byp[p].append(r)
    pl = {p: sum(v) / len(v) for p, v in byp.items() if len(v) >= 5}
    return dict(n=len(lst), players=len(pl), bal=(sum(pl.values()) / len(pl)) if pl else float('nan'))


def ship_entries(T, min_edge, min_node):
    ship = {}
    for (k, obs), d in T.items():
        tot = sum(len(v) for v in d.values())
        if tot < min_node:
            continue
        node_mean = sum(r for v in d.values() for _, r in v) / tot
        cands = []
        for mv, v in d.items():
            st = move_stats(v)
            if st['players'] >= 3 and st['n'] >= 30:
                adj = node_mean + (st['bal'] - node_mean) * st['n'] / (st['n'] + K0)
                cands.append((adj, mv, st))
        if not cands:
            continue
        adj, mv, st = max(cands, key=lambda x: x[0])
        edge = adj - node_mean
        if edge >= min_edge:
            ship[str(key_hash(k, obs))] = dict(k=k, move=mv, edge=round(edge, 4), n=tot, n_move=st['n'], players=st['players'])
    return ship


def write_book(entries, out, source, filters):
    entries = dict(sorted(entries.items(), key=lambda kv: (kv[1]['k'], -kv[1]['n'])))
    meta = dict(built=_dt.datetime.now(_dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                source=source, filters=filters, n_entries=len(entries))
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump({'meta': meta, 'entries': entries}, fh, indent=1)
    per_k = sorted(collections.Counter(e['k'] for e in entries.values()).items())
    print(f'wrote {out}: {len(entries)} entries; per k: {per_k}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--games', help='directory of replay JSON files')
    ap.add_argument('--leaderboard', help='leaderboard JSON (players[].name, players[].rating)')
    ap.add_argument('--from-prototype', help="convert the lane's flat {hash: entry} table instead of rebuilding")
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'opening_book.json'))
    ap.add_argument('--max-ply', type=int, default=10)
    ap.add_argument('--min-rating', type=float, default=1700)
    ap.add_argument('--min-node', type=int, default=100)
    ap.add_argument('--min-edge', type=float, default=0.02)
    ap.add_argument('--exclude-player', default="baby there's no plane", help='our own arena name (skip our games)')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args(argv)
    filters = dict(max_ply=a.max_ply, min_rating=a.min_rating, min_node=a.min_node, min_edge=a.min_edge,
                   min_move_n=30, min_players=3, min_games_per_player=5, shrink_k0=K0)
    if a.from_prototype:
        with open(a.from_prototype, encoding='utf-8') as fh:
            raw = json.load(fh)
        raw = raw.get('entries', raw)
        entries = {h: e for h, e in raw.items() if e['k'] <= a.max_ply and e['edge'] >= a.min_edge and e['n'] >= a.min_node}
        write_book(entries, a.out, f'prototype {os.path.basename(a.from_prototype)}', filters)
        return 0
    if not a.games or not a.leaderboard:
        ap.error('--games and --leaderboard are required unless --from-prototype is given')
    with open(a.leaderboard, encoding='utf-8') as fh:
        lb = json.load(fh)
    ratings = {p['name']: p['rating'] for p in lb['players'] if p.get('rating') is not None}
    files = [os.path.join(a.games, fn) for fn in os.listdir(a.games) if fn.endswith('.json')]
    print(f'{len(files)} replays, {len(ratings)} rated players', flush=True)
    games = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(extract_one, ((f, a.max_ply) for f in files), chunksize=64):
            if r:
                games.append(r)
    T = build_table(games, ratings, a.min_rating, a.exclude_player)
    print(f'{len(games)} games parsed; {len(T)} nodes', flush=True)
    entries = ship_entries(T, a.min_edge, a.min_node)
    write_book(entries, a.out, f'{os.path.basename(os.path.normpath(a.games))} ({len(games)} games), '
                               f'leaderboard {os.path.basename(a.leaderboard)}', filters)
    return 0


if __name__ == '__main__':
    sys.exit(main())
