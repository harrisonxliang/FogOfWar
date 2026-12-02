#!/usr/bin/env python3
"""Parameter sweep by GAME RESULT: play each config vs a fixed opponent over
both colors and rank by win rate. The only honest strength metric.

    .venv/Scripts/python bot/sweep.py --games 8 --belief belief/B_capmark_int8.onnx

Each config is a dict of PlannerConfig overrides passed to entry.py via --cfg.
Baseline (no overrides) is always included as the control. Results append to
sweep_results.jsonl so a kill/resume loses nothing.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bot.local_match import run_local_match  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def argv(overrides, belief):
    out = [PY, 'bot/entry.py', '--method', 'A', '--belief', belief]
    for k, v in overrides.items():
        out += ['--cfg', f'{k}={v}']
    return out


def match(white_argv, black_argv, games, base, inc):
    """Returns (white_wins, black_wins, draws) over `games` games."""
    ww = bw = dr = 0
    for g in range(games):
        r = run_local_match(white_argv, black_argv, base=base, increment=inc,
                            arena_timing=True)
        res = r['result']
        if res == '1-0':
            ww += 1
        elif res == '0-1':
            bw += 1
        else:
            dr += 1
    return ww, bw, dr


# Grid: the dials most likely to move strength, centered on current defaults.
# Kept small — each cell is 2*games full-length games.
GRID = {
    'risk_penalty': [20000.0, 35000.0],
    'lam': [0.2, 0.35],
    'tau': [150.0, 90.0],
}


def configs():
    yield {}  # control = current defaults
    keys = list(GRID)
    for combo in itertools.product(*GRID.values()):
        override = dict(zip(keys, combo))
        # skip the combo equal to defaults (that's the control)
        if override == {'risk_penalty': 20000.0, 'lam': 0.2, 'tau': 150.0}:
            continue
        yield override


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games', type=int, default=8, help='per color pair')
    parser.add_argument('--belief', default='belief/B_capmark_int8.onnx')
    parser.add_argument('--opponent', default=None,
                        help='opponent command; default = baseline.py')
    parser.add_argument('--base-time', type=float, default=180.0)
    parser.add_argument('--increment', type=float, default=2.0)
    parser.add_argument('--out', default='sweep_results.jsonl')
    args = parser.parse_args()

    # Default opponent = the CURRENT default config (self-play), so a
    # parameter change shows up as a win-rate edge over the status quo.
    # Baseline is too weak to discriminate between strong configs.
    opp = (argv({}, args.belief) if args.opponent is None
           else args.opponent.split())
    out = ROOT / args.out
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            done.add(json.loads(line)['key'])

    for override in configs():
        key = json.dumps(override, sort_keys=True)
        if key in done:
            print(f'skip (done): {key}', flush=True)
            continue
        ours = argv(override, args.belief)
        # Play both colors to cancel first-move advantage.
        w = match(ours, opp, args.games, args.base_time, args.increment)
        b = match(opp, ours, args.games, args.base_time, args.increment)
        wins = w[0] + b[1]       # our white wins + our black wins
        losses = w[1] + b[0]
        draws = w[2] + b[2]
        total = wins + losses + draws
        score = (wins + 0.5 * draws) / total if total else 0.0
        rec = {'key': key, 'override': override, 'wins': wins,
               'losses': losses, 'draws': draws, 'score': round(score, 3)}
        with open(out, 'a') as fh:
            fh.write(json.dumps(rec) + '\n')
        print(f'{score:.3f}  W{wins} L{losses} D{draws}  {override}', flush=True)

    # Rank.
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    rows.sort(key=lambda r: -r['score'])
    print('\n=== SWEEP RANKING (best first) ===', flush=True)
    for r in rows:
        print(f"{r['score']:.3f}  W{r['wins']} L{r['losses']} D{r['draws']}  "
              f"{r['override']}", flush=True)


if __name__ == '__main__':
    main()
