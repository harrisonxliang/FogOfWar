#!/usr/bin/env python3
"""Select the STRONG-opponent subset of arena replays for belief training.

More data isn't the lever — the 31k scrape is already the whole arena. The
lever is QUALITY: a game between two 900-Elo bots teaches the belief model a
wrong prior (weak players put pieces in non-strategic places), and we lose to
STRONG opponents, so that is who the model should learn to predict.

This fetches current team Elos from /api/leaderboard and symlinks/copies the
replays where at least one side is >= --min-elo into an output dir, which you
then feed to belief/dataset.py --src. Non-invasive: touches no training code.

    .venv/Scripts/python belief/filter_strong.py \
        --src local_games/arena_bulk --out data/strong --min-elo 1600 \
        [--arena https://6s890.lids.mit.edu]

Reports the kept/dropped counts and the Elo distribution so you can pick the
threshold with eyes open.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent.parent


def fetch_elos(arena):
    url = f'{arena.rstrip("/")}/api/leaderboard'
    req = urllib.request.Request(url, headers={'User-Agent': 'fow-team/1.0'})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode('utf-8'))
    players = data.get('players', data)
    # name -> rating. Names are what index.jsonl stores (white/black).
    # Some players are unrated (rating null) — skip them.
    return {p['name']: float(p['rating']) for p in players
            if p.get('rating') is not None}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--src', type=Path, default=Path('local_games/arena_bulk'))
    ap.add_argument('--out', type=Path, default=Path('data/strong'))
    ap.add_argument('--arena', default='https://6s890.lids.mit.edu')
    ap.add_argument('--min-elo', type=float, default=1600.0,
                    help='keep a game if EITHER side is at least this strong')
    ap.add_argument('--both', action='store_true',
                    help='require BOTH sides strong (stricter, fewer games)')
    ap.add_argument('--copy', action='store_true',
                    help='copy files (default: hardlink to save disk)')
    args = ap.parse_args()

    src = ROOT / args.src
    index = src / 'index.jsonl'
    if not index.exists():
        raise SystemExit(f'no index.jsonl in {src}; re-run download_replays.py')
    elos = fetch_elos(args.arena)
    print(f'{len(elos)} teams rated; Elo range '
          f'{min(elos.values()):.0f}-{max(elos.values()):.0f}', flush=True)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    kept = dropped = missing = 0
    kept_elos = []
    for line in index.read_text(encoding='utf-8').splitlines():
        g = json.loads(line)
        gid = g.get('id')
        we = elos.get(g.get('white')), elos.get(g.get('black'))
        if we[0] is None or we[1] is None:
            missing += 1
            continue
        strong = (min(we) >= args.min_elo) if args.both else (max(we) >= args.min_elo)
        f = src / f'{gid}.json'
        if not f.exists():
            continue
        if strong:
            dest = out / f'{gid}.json'
            if not dest.exists():
                if args.copy:
                    shutil.copy2(f, dest)
                else:
                    try:
                        import os
                        os.link(f, dest)
                    except OSError:
                        shutil.copy2(f, dest)
            kept += 1
            kept_elos.append(max(we))
        else:
            dropped += 1
    # carry a filtered index too (dataset.py uses team names from replays, but
    # keep it for provenance)
    print(f'kept {kept}, dropped {dropped}, {missing} games with an unrated team',
          flush=True)
    if kept_elos:
        kept_elos.sort()
        q = lambda p: kept_elos[int(p * (len(kept_elos) - 1))]
        print(f'kept-game top-Elo: min {q(0):.0f}  median {q(0.5):.0f}  '
              f'max {q(1):.0f}', flush=True)
    print(f'-> feed belief/dataset.py --src {out}', flush=True)


if __name__ == '__main__':
    main()
