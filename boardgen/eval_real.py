#!/usr/bin/env python3
"""Compare belief checkpoints on REAL arena data: hidden-square log-loss and
accuracy at full masking (t=1), exactly train.py's validation metric, but on
a dataset built from arena replays (held-out evaluation for the retrain).

    .venv/Scripts/python boardgen/eval_real.py --data data/arena_eval.npz \
        --checkpoints checkpoints/v1/belief.pt checkpoints/v2/belief.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import BeliefNet
from train import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, nargs='+', required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    data = np.load(args.data)
    arrays = {key: data[key] for key in data.files}
    indices = np.arange(len(arrays['obs']))
    print(f'{len(indices)} evaluation examples '
          f'({arrays["game"].max() + 1} games)')
    for path in args.checkpoints:
        snapshot = torch.load(path, map_location=args.device)
        config = snapshot['config']
        model = BeliefNet(config['channels'], config['blocks']).to(args.device)
        model.load_state_dict(snapshot['state_dict'])
        loss, acc = evaluate(model, arrays, indices, args.device)
        print(f'{path}:  hidden log-loss {loss:.4f}   accuracy {acc:.3f}')


if __name__ == '__main__':
    main()
