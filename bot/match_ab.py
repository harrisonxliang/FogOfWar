#!/usr/bin/env python3
"""Parallel A/B of two bot configurations by game result, both colours.

    .venv/bin/python bot/match_ab.py --games 100 --jobs 6 --a-cfg loose_frac=0.08
    .venv/bin/python bot/match_ab.py --games 100 --b-ref d75f2ba      # vs a frozen commit

A = this working tree with --a-cfg overrides. B = this working tree with
--b-cfg overrides, or (with --b-ref) a full checkout of that commit in a temp
git worktree with its own compiled tracker (a true frozen opponent). Both use
the capmark belief model. Prints a running score, a 95% interval and the Elo
difference; replays go to --out. Self-play caveat: it measures A vs B, not vs
arena opponents — use it to reject changes, confirm the survivors in the arena.
"""
from __future__ import annotations

import argparse
import json
import math
from multiprocessing import Pool
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
BELIEF = 'belief/B_capmark_int8.onnx'


def bot_argv(root: Path, cfgs, py: str, method: str = 'A'):
    argv = [py, str(root / 'bot' / 'entry.py'), '--belief', str(ROOT / BELIEF), '--method', method]
    for c in cfgs:
        argv += ['--cfg', c]
    return argv


def play(job):
    from bot.local_match import run_local_match
    i, a, b, base, inc, out = job
    a_white = i % 2 == 0
    white, black = (a, b) if a_white else (b, a)
    started = time.time()
    r = run_local_match(white, black, base=base, increment=inc, arena_timing=True,
                        match_id=f'ab{i:04d}',
                        log_prefix=str(Path(out) / f'ab{i:04d}') if out else None)
    if out:
        (Path(out) / f'ab{i:04d}.json').write_text(json.dumps(r))
    res = r['result']
    score = 0.5 if res == '1/2-1/2' else (1.0 if (res == '1-0') == a_white else 0.0)
    if res not in ('1-0', '0-1', '1/2-1/2'):
        score = None
    return i, a_white, score, r.get('reason'), len(r.get('frames', [])), time.time() - started


def make_worktree(ref: str) -> Path:
    path = Path('/tmp') / f'fow_ref_{ref}'
    if not path.exists():
        subprocess.run(['git', 'worktree', 'add', '--detach', str(path), ref], cwd=ROOT, check=True)
        subprocess.run([sys.executable, str(path / 'tracker' / 'cpp' / 'build.py')], check=True)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--games', type=int, default=100)
    p.add_argument('--jobs', type=int, default=6)
    p.add_argument('--a-cfg', action='append', default=[])
    p.add_argument('--b-cfg', action='append', default=[])
    p.add_argument('--a-method', default='A')
    p.add_argument('--b-method', default='A')
    p.add_argument('--b-ref', default=None, help='git ref for a frozen B (temp worktree)')
    p.add_argument('--base-time', type=float, default=60.0)
    p.add_argument('--increment', type=float, default=1.0)
    p.add_argument('--out', default=None, help='directory for replays')
    args = p.parse_args()
    py = sys.executable
    a = bot_argv(ROOT, args.a_cfg, py, args.a_method)
    b = bot_argv(make_worktree(args.b_ref) if args.b_ref else ROOT, args.b_cfg, py, args.b_method)
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
    print(f'A: {args.a_method} {args.a_cfg or "(tree)"}   B: {args.b_method} {args.b_ref or ""} {args.b_cfg or "(tree)"}   '
          f'{args.games} games, {args.base_time}+{args.increment}, {args.jobs} parallel', flush=True)
    jobs = [(i, a, b, args.base_time, args.increment, args.out) for i in range(args.games)]
    scores, failed = [], 0
    with Pool(args.jobs) as pool:
        for i, a_white, s, reason, plies, secs in pool.imap_unordered(play, jobs):
            if s is None:
                failed += 1
            else:
                scores.append(s)
            n = len(scores); m = sum(scores) / n if n else 0.0
            print(f'  game {i:3d} A={"W" if a_white else "B"} '
                  f'{"fail" if s is None else s} ({reason}, {plies} plies, {secs:.0f}s)  '
                  f'running A score {m:.3f} over {n}', flush=True)
    n = len(scores); m = sum(scores) / n
    se = math.sqrt(sum((x - m) ** 2 for x in scores) / max(n - 1, 1) / n)
    elo = lambda s: -400 * math.log10(1 / min(max(s, 1e-3), 1 - 1e-3) - 1)
    print(f'A score {m:.3f} +- {1.96 * se:.3f} (95%) over {n} games, {failed} failed; '
          f'Elo diff {elo(m):+.0f} [{elo(m - 1.96 * se):+.0f}, {elo(m + 1.96 * se):+.0f}]', flush=True)


if __name__ == '__main__':
    main()
