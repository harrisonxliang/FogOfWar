#!/usr/bin/env python3
"""Play one candidate bot against a list of opponents (both colours alternate) at the
arena clock and save full game records + bot logs for gt/analyze_games.py.

    .venv/bin/python gt/play_games.py --out reports/games1 --candidate lean_q20_r512 \
        --opponents v14:8 v11:6 v8:6 v14N:6 baseline:2 random:2 --jobs 7
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gt.tournament import play  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True)
    ap.add_argument('--candidate', required=True)
    ap.add_argument('--opponents', nargs='+', required=True, help='name:games')
    ap.add_argument('--base', type=float, default=180.0)
    ap.add_argument('--inc', type=float, default=2.0)
    ap.add_argument('--jobs', type=int, default=7)
    args = ap.parse_args()
    out = Path(args.out); (out / 'logs').mkdir(parents=True, exist_ok=True)
    jobs = []
    for spec in args.opponents:
        opp, _, n = spec.partition(':')
        for i in range(int(n or 2)):
            w, b = (args.candidate, opp) if i % 2 == 0 else (opp, args.candidate)
            if not (out / f'{w}__{b}__{i}.json').exists():
                jobs.append((w, b, i, args.base, args.inc, str(out)))
    jobs.sort(key=lambda j: (j[2], j[0], j[1]))
    print(f'{len(jobs)} games to play', flush=True)
    with Pool(args.jobs) as pool:
        for k, (w, b, res, why, plies, secs) in enumerate(pool.imap_unordered(play, jobs), 1):
            print(f'[{k}/{len(jobs)}] {w} vs {b}: {res} ({why}, {plies} plies, {secs:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
