#!/usr/bin/env python3
"""Round robin between fog-of-war bots at the arena time control, both colours.

Every game is saved as a full record (frames with true board, both observations,
moves, clocks) to OUT/<white>__<black>__<n>.json; finished games are skipped on a
rerun, so an interrupted tournament resumes. Prints a crosstable, each bot's score
with a 95% interval, and Bradley-Terry ratings (Elo scale, mean 0).

    .venv/bin/python gt/tournament.py --out reports/rr1 --games 20 --jobs 7 \
        --bots lean_q100 lean_q50 lean_q20 lean_q05 v14 baseline random
    .venv/bin/python gt/tournament.py --out reports/rr1 --table-only
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
PY = str(ROOT / '.venv/bin/python')
BELIEF = str(ROOT / 'belief/B_capmark_int8.onnx')
WORKTREES = Path('/home/mrpotato/classes/6.7980/FogOfWar-wt')   # durable (the scratchpad gets cleared)
OLD = {'v11': 'a4e7981', 'v8': 'd75f2ba'}   # git worktree add --detach WORKTREES/<ref> <ref>


STAGES = {'1': '0:all:all,3:12:128,5:4:64'}    # lean_q.._s1: decision-level deepening


def bot_argv(name: str):
    """lean_q<NN>[_r<roots>] | v14 | v14N | v11 | v8 | baseline | random"""
    if name.startswith('lean_q'):
        parts = name.split('_')
        q = int(parts[1][1:]) / 100.0
        argv = [PY, str(ROOT / 'gt/lean.py'), '--risk', str(q)]
        for p in parts[2:]:
            if p.startswith('r'):
                argv += ['--roots', p[1:]]
            elif p == 'd0':                 # one pass, no 2-ply king-threat check
                argv += ['--deep-top', '0']
            elif p.startswith('s') and p[1:] in STAGES:
                argv += ['--stages', STAGES[p[1:]]]
            elif p.startswith('g') and p[1:].isdigit():     # gtcfr solver, most seconds per move
                argv += ['--solver', 'gtcfr', '--gt-secs', p[1:]]
            elif p.startswith('L') and p[1:].isdigit():     # gtcfr leaf depth
                argv += ['--gt-leaf-depth', p[1:]]
            elif p == 'dv':                                  # diverse tree boards
                argv += ['--gt-diverse']
            elif p.startswith('M') and p[1:].isdigit():     # move choice: M50 = 0.5 mean + 0.5 CVaR
                argv += ['--gt-blend', str(int(p[1:]) / 100)]
            elif p == 'C':                                   # whole-move time budget from the clock
                argv += ['--gt-clock']
            elif p == 'U':                                   # shortlist: half Stockfish mean, half capture safety
                argv += ['--gt-shortlist', 'union']
            elif p == 'V':                                   # tree boards picked by move values (+ worst boards)
                argv += ['--gt-value-boards']
            elif p.startswith('D') and p[1:].isdigit():     # Stockfish leaf depth
                argv += ['--gt-sf-depth', p[1:]]
            elif p == 'SF':                                  # Stockfish leaves in gtcfr
                argv += ['--gt-leaf', 'sf']
            elif p == 'T':                                   # Obscuro schedule: 2 threads, final CFR, last iterate
                argv += ['--gt-sched', 'obscuro']
            elif p == 'X':                                   # Obscuro exploring rule, all root moves
                argv += ['--gt-explore-rule', 'obscuro']
            elif p == 'O':                                   # Obscuro subgame: opponent infosets, carried root, gadget, tree reuse
                argv += ['--gt-opp-sets', '--gt-gadget', '--gt-reuse']
            elif p.startswith('B') and p[1:].isdigit():     # boards in the gtcfr tree
                argv += ['--gt-boards', p[1:]]
            elif p.startswith('k') and p[1:].isdigit():     # belief-guided tracker cap: share kept by score (%)
                argv += ['--prior-cap', str(int(p[1:]) / 100.0)]
        return argv
    if name == 'v14':
        return [PY, str(ROOT / 'bot/entry.py'), '--belief', BELIEF, '--method', 'A']
    if name == 'v14N':      # same engine, method N opponent model (naive belief, beta 0.5)
        return [PY, str(ROOT / 'bot/entry.py'), '--belief', BELIEF, '--method', 'N']
    if name in OLD:         # frozen older versions in their own worktrees
        wt = WORKTREES / OLD[name]
        argv = [PY, str(wt / 'bot/entry.py'), '--belief', BELIEF, '--method', 'A']
        if name != 'v8':    # v8 predates Stockfish; v11 needs the untracked binary
            argv += ['--stockfish', str(ROOT / 'third_party/stockfish/linux/stockfish')]
        return argv
    if name == 'baseline':
        return [PY, str(ROOT / 'baseline.py')]
    if name == 'random':
        return [PY, str(ROOT / 'uniform_random.py')]
    raise ValueError(name)


def play(job):
    from bot.local_match import run_local_match
    white, black, n, base, inc, out = job
    path = Path(out) / f'{white}__{black}__{n}.json'
    t0 = time.time()
    r = run_local_match(bot_argv(white), bot_argv(black), base=base, increment=inc, arena_timing=True,
                        match_id=f'{white}__{black}__{n}', log_prefix=str(Path(out) / 'logs' / path.stem))
    r.update(white_name=white, black_name=black, seconds=time.time() - t0)
    path.write_text(json.dumps(r))
    return white, black, r['result'], r.get('reason'), len(r['frames']) - 1, time.time() - t0


def load(out):
    games = []
    for f in sorted(Path(out).glob('*__*__*.json')):
        g = json.loads(f.read_text())
        if g['result'] in ('1-0', '0-1', '1/2-1/2'):
            games.append(g)
    return games


def table(out):
    games = load(out)
    bots = sorted({g['white_name'] for g in games} | {g['black_name'] for g in games})
    pts = {(a, b): [0.0, 0] for a in bots for b in bots}
    for g in games:
        w, b = g['white_name'], g['black_name']
        s = {'1-0': 1.0, '0-1': 0.0, '1/2-1/2': 0.5}[g['result']]
        pts[(w, b)][0] += s; pts[(w, b)][1] += 1
        pts[(b, w)][0] += 1 - s; pts[(b, w)][1] += 1
    # Bradley-Terry by minorisation-maximisation (draws as half wins), light prior
    r = {a: 1.0 for a in bots}
    for _ in range(500):
        new = {}
        for a in bots:
            wins = sum(pts[(a, b)][0] for b in bots if b != a) + 0.5
            den = sum(pts[(a, b)][1] / (r[a] + r[b]) for b in bots if b != a) + 1.0 / (r[a] + 1.0)
            new[a] = wins / den
        gm = math.exp(sum(math.log(v) for v in new.values()) / len(new))
        r = {a: v / gm for a, v in new.items()}
    elo = {a: 400 * math.log10(r[a]) for a in bots}
    order = sorted(bots, key=lambda a: -elo[a])
    w = max(len(a) for a in bots)
    print(f"{len(games)} games\n{'':{w}s}  " + '  '.join(f'{a[:9]:>9s}' for a in order) + '    score [95% CI]       Elo')
    for a in order:
        cells = []
        for b in order:
            s, n = pts[(a, b)]
            cells.append(f'{"-":>9s}' if a == b or n == 0 else f'{s:4.1f}/{n:<4d}')
        s = sum(pts[(a, b)][0] for b in bots if b != a); n = sum(pts[(a, b)][1] for b in bots if b != a)
        p = s / n if n else float('nan'); se = math.sqrt(max(p * (1 - p), 0.01) / n) if n else 0
        print(f'{a:{w}s}  ' + '  '.join(cells) + f'    {p:5.1%} [{p - 1.96 * se:.0%}, {p + 1.96 * se:.0%}]  {elo[a]:+5.0f}')
    reasons = {}
    for g in games:
        reasons[g['reason']] = reasons.get(g['reason'], 0) + 1
    print('endings: ' + ', '.join(f'{k} {v}' for k, v in sorted(reasons.items(), key=lambda x: -x[1])))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True)
    ap.add_argument('--bots', nargs='*', default=[])
    ap.add_argument('--games', type=int, default=20, help='games per pair (colours alternate)')
    ap.add_argument('--games-vs-random', type=int, default=4, help='games per pair involving the weak anchors (random, baseline)')
    ap.add_argument('--base', type=float, default=180.0)
    ap.add_argument('--inc', type=float, default=2.0)
    ap.add_argument('--jobs', type=int, default=7)
    ap.add_argument('--table-only', action='store_true')
    args = ap.parse_args()
    out = Path(args.out); (out / 'logs').mkdir(parents=True, exist_ok=True)
    if not args.table_only:
        jobs = []
        for a, b in itertools.combinations(args.bots, 2):
            n_games = args.games_vs_random if {'random', 'baseline'} & {a, b} else args.games
            for n in range(n_games):
                w, bl = (a, b) if n % 2 == 0 else (b, a)
                if not (out / f'{w}__{bl}__{n}.json').exists():
                    jobs.append((w, bl, n, args.base, args.inc, str(out)))
        # interleave pairings so partial results cover every pair
        jobs.sort(key=lambda j: (j[2], j[0], j[1]))
        print(f'{len(jobs)} games to play', flush=True)
        with Pool(args.jobs) as pool:
            for i, (w, bl, res, why, plies, secs) in enumerate(pool.imap_unordered(play, jobs), 1):
                print(f'[{i}/{len(jobs)}] {w} vs {bl}: {res} ({why}, {plies} plies, {secs:.0f}s)', flush=True)
    table(out)


if __name__ == '__main__':
    main()
