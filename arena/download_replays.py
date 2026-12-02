#!/usr/bin/env python3
"""Bulk-download public arena replays for belief-model training and X1.

    .venv/Scripts/python arena/download_replays.py --arena https://<arena-host> \
        [--out local_games/arena_bulk] [--max 40000] [--min-plies 8]

The arena base URL is the host part of the team's private link (the SPA's
"connect to an arena" value). ONLY public data is fetched (game list +
replay JSONs) — no token is sent, so nothing private can leak. DO NOT
commit the URL anywhere; pass it on the command line only.

Endpoints (reverse-engineered from the arena SPA bundle, Dec 2026):
    GET {base}/api/games?limit=50&sort=played&order=desc[&cursor=...]
    GET {base}/api/games/{id}/<replay-ish>   (exact path probed at runtime)

Output: one replay JSON per game at <out>/<id>.json plus <out>/index.jsonl
(one metadata line per game: id, teams, result, plies) — the metadata file
is what X1's held-out-team splits read.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPLAY_PATH_CANDIDATES = ('replay', '', 'positions', 'moves')


class Pacer:
    """AIMD politeness: creep faster while the server is happy, back off
    multiplicatively the moment it throttles. Finds the arena's real
    tolerance instead of guessing — parallel workers would just trip the
    server-side limiter harder."""

    def __init__(self, start=0.5, floor=0.2, ceiling=3.0):
        self.delay = start
        self.floor, self.ceiling = floor, ceiling

    def ok(self):
        self.delay = max(self.floor, self.delay * 0.97)
        time.sleep(self.delay)

    def throttled(self):
        self.delay = min(self.ceiling, self.delay * 1.6)


def fetch_json(url, pacer=None, timeout=30, attempts=6):
    """GET with exponential backoff honoring Retry-After — the arena rate
    limits (429) and sheds load (503); hammering it helps nobody."""
    last_error = None
    for attempt in range(attempts):
        request = urllib.request.Request(url, headers={'User-Agent': 'fow-team-bot/1.0'})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode('utf-8'))
        except urllib.error.HTTPError as error:
            last_error = error
            if error.code not in (429, 503) or attempt == attempts - 1:
                raise
            if pacer is not None:
                pacer.throttled()
            retry_after = error.headers.get('Retry-After')
            delay = float(retry_after) if retry_after and retry_after.isdigit() \
                else min(60.0, 2.0 ** attempt)
            time.sleep(delay)
        except (urllib.error.URLError, TimeoutError) as error:
            last_error = error
            time.sleep(min(60.0, 2.0 ** attempt))
    raise last_error


def probe_replay_path(base, game_id):
    """Find which per-game path returns a replay (object with frame list)."""
    for suffix in REPLAY_PATH_CANDIDATES:
        url = f'{base}/api/games/{game_id}' + (f'/{suffix}' if suffix else '')
        try:
            data = fetch_json(url)
        except Exception:
            continue
        payload = data.get('replay', data) if isinstance(data, dict) else data
        frames = payload.get('frames') if isinstance(payload, dict) else None
        if isinstance(frames, list) and frames and 'board' in frames[0]:
            return suffix, ('replay' in data if isinstance(data, dict) else False)
    return None, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arena', required=True, help='arena base URL (private link host)')
    parser.add_argument('--out', default='local_games/arena_bulk')
    parser.add_argument('--max', type=int, default=40_000)
    parser.add_argument('--min-plies', type=int, default=8)
    parser.add_argument('--sleep', type=float, default=0.5,
                        help='starting politeness delay (adaptive AIMD)')
    args = parser.parse_args()
    pacer = Pacer(start=args.sleep)

    base = args.arena.rstrip('/')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / 'index.jsonl'
    have = {p.stem for p in out.glob('*.json') if p.name != 'index.jsonl'}
    print(f'resuming with {len(have)} replays already on disk', flush=True)

    replay_suffix = None
    unwrap = False
    index = open(index_path, 'a', encoding='utf-8')
    downloaded = listed = 0
    cursor = None
    try:
        while listed < args.max:
            query = {'limit': '50', 'sort': 'played', 'order': 'desc'}
            if cursor:
                query['cursor'] = cursor
            url = f'{base}/api/games?' + urllib.parse.urlencode(query)
            page = fetch_json(url, pacer)
            games = page.get('games') or page.get('items') or page.get('data') or []
            if not games:
                print('no more games returned; done', flush=True)
                break
            for game in games:
                listed += 1
                game_id = game.get('id') or game.get('game') or game.get('hash')
                if not game_id:
                    continue
                plies = game.get('plies') or game.get('length') or 0
                index.write(json.dumps({'id': game_id, **{k: game.get(k) for k in
                            ('white', 'black', 'result', 'plies', 'playedAt',
                             'whiteVersion', 'blackVersion') if k in game}}) + '\n')
                if game_id in have or (plies and plies < args.min_plies):
                    continue
                if replay_suffix is None:
                    replay_suffix, unwrap = probe_replay_path(base, game_id)
                    if replay_suffix is None:
                        print('FATAL: no replay endpoint variant worked; '
                              'paste one game URL from the Games tab network '
                              'panel and update REPLAY_PATH_CANDIDATES',
                              file=sys.stderr)
                        return 1
                    print(f'replay endpoint: /api/games/<id>'
                          f'{"/" + replay_suffix if replay_suffix else ""}',
                          flush=True)
                url = f'{base}/api/games/{game_id}' + (
                    f'/{replay_suffix}' if replay_suffix else '')
                try:
                    data = fetch_json(url, pacer)
                except Exception as error:
                    print(f'  skip {game_id}: {error}', file=sys.stderr)
                    continue
                if unwrap and isinstance(data, dict) and 'replay' in data:
                    data = data['replay']
                (out / f'{game_id}.json').write_text(json.dumps(data),
                                                     encoding='utf-8')
                have.add(game_id)
                downloaded += 1
                if downloaded % 100 == 0:
                    print(f'{downloaded} downloaded / {listed} listed '
                          f'(pace {pacer.delay:.2f}s)', flush=True)
                pacer.ok()
            cursor = page.get('cursor') or page.get('nextCursor') or page.get('next')
            if not cursor:
                print('no pagination cursor; done', flush=True)
                break
    finally:
        index.close()
    print(f'DONE: {downloaded} new replays, {len(have)} total, '
          f'{listed} games listed -> {out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
