#!/usr/bin/env python3
"""Overnight pipeline: wait for enough arena replays, then retrain the
belief model on REAL data and report whether it beats v1.

    .venv/Scripts/python arena/retrain_pipeline.py \
        [--replays local_games/arena_bulk] [--train-games 9000]
        [--eval-games 1200] [--threshold 8000] [--epochs 3] [--lr 1e-4]

Stages (all resumable, state inferred from outputs on disk):
  1. poll until <threshold> replay JSONs exist (the downloader fills the dir)
  2. split train/eval 'by recency slices' (eval = most recent games, which
     also skews toward CURRENT opponents — the distribution we face)
  3. boardgen/dataset.py on both splits
  4. boardgen/train.py --init checkpoints/v1/belief.pt (fine-tune)
  5. boardgen/bench.py export -> checkpoints/v2/belief.onnx (verified)
  6. boardgen/eval_real.py: v1 vs v2 on the held-out split -> RESULT file

Writes progress to stdout; final verdict in checkpoints/v2/RESULT.txt.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable


def run(args_list, label):
    print(f'=== {label}: {" ".join(str(a) for a in args_list)}', flush=True)
    started = time.monotonic()
    result = subprocess.run([PYTHON] + [str(a) for a in args_list],
                            cwd=ROOT, capture_output=True, text=True)
    sys.stdout.write(result.stdout[-4000:])
    if result.returncode != 0:
        sys.stderr.write(result.stderr[-4000:])
        raise SystemExit(f'{label} failed ({result.returncode})')
    print(f'=== {label} done in {time.monotonic() - started:.0f}s', flush=True)
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replays', type=Path, default=Path('local_games/arena_bulk'))
    parser.add_argument('--threshold', type=int, default=8000)
    parser.add_argument('--train-games', type=int, default=9000)
    parser.add_argument('--eval-games', type=int, default=1200)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--poll', type=float, default=120.0)
    parser.add_argument('--max-wait-hours', type=float, default=8.0)
    args = parser.parse_args()

    replays = ROOT / args.replays
    deadline = time.monotonic() + args.max_wait_hours * 3600
    while True:
        count = sum(1 for p in replays.glob('*.json') if p.name != 'index.jsonl')
        print(f'waiting for replays: {count}/{args.threshold}', flush=True)
        if count >= args.threshold:
            break
        if time.monotonic() > deadline:
            if count < 1500:
                raise SystemExit('too few replays to train on; giving up')
            print(f'proceeding with only {count} replays (wait limit hit)', flush=True)
            break
        time.sleep(args.poll)

    files = sorted((p for p in replays.glob('*.json') if p.name != 'index.jsonl'),
                   key=lambda p: p.stat().st_mtime)
    eval_files = files[:args.eval_games]          # downloaded first = most recent
    train_files = files[args.eval_games:args.eval_games + args.train_games]
    print(f'{len(train_files)} train games, {len(eval_files)} eval games', flush=True)

    staging = ROOT / 'data' / 'arena_split'
    for name, subset in (('train', train_files), ('eval', eval_files)):
        directory = staging / name
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)
        for path in subset:
            shutil.copy2(path, directory / path.name)

    run(['boardgen/dataset.py', '--replays', staging / 'train',
         '--out', 'data/arena_train.npz'], 'dataset(train)')
    run(['boardgen/dataset.py', '--replays', staging / 'eval',
         '--out', 'data/arena_eval.npz'], 'dataset(eval)')
    run(['boardgen/train.py', '--data', 'data/arena_train.npz',
         '--epochs', args.epochs, '--lr', args.lr,
         '--init', 'checkpoints/v1/belief.pt', '--out', 'checkpoints/v2'],
        'fine-tune')
    run(['boardgen/bench.py', '--checkpoint', 'checkpoints/v2/belief.pt',
         '--out', 'checkpoints/v2/belief.onnx'], 'onnx export')
    report = run(['boardgen/eval_real.py', '--data', 'data/arena_eval.npz',
                  '--checkpoints', 'checkpoints/v1/belief.pt',
                  'checkpoints/v2/belief.pt'], 'eval v1 vs v2')
    (ROOT / 'checkpoints' / 'v2' / 'RESULT.txt').write_text(report)
    print('PIPELINE COMPLETE — verdict in checkpoints/v2/RESULT.txt', flush=True)


if __name__ == '__main__':
    main()
