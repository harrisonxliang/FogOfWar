"""Train the information-state value network on arena game outcomes.

    .venv/bin/python -m value.train --shards data/shards/arena30k_capmark --out checkpoints/value_v0

Labels: the game result from the viewer's side (win / draw / loss). Splits are
the shard builder's team splits, so test teams are never seen in training.
Writes model.pt, config.json and test_preds.npz (per-example probabilities for
comparison with baselines in value/baselines.py).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from value.model import ValueConfig, build, gap_bucket, config_dict

ROOT = Path(__file__).resolve().parent.parent
KEYS = ('cur', 'last', 'age', 'inv', 'ply', 'to_move', 'game', 'viewer', 't')


def load_split(root: Path, split: str, max_examples: int | None = None) -> dict[str, np.ndarray]:
    parts = {k: [] for k in KEYS}
    n = 0
    for f in sorted((root / split).glob('shard_*.npz')):
        with np.load(f) as z:
            for k in KEYS:
                parts[k].append(z[k])
            n += len(z['t'])
        if max_examples and n >= max_examples:
            break
    out = {k: np.concatenate(v) for k, v in parts.items()}
    if max_examples:
        out = {k: v[:max_examples] for k, v in out.items()}
    return out


def ratings(lb_path: Path) -> dict[str, float]:
    lb = json.load(open(lb_path))
    players = lb['players'] if isinstance(lb, dict) else lb
    return {p['id']: float(p['rating']) for p in players if p.get('rating') is not None}


def labels(data: dict, games: list[dict], rating: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """(wdl label 0 win / 1 draw / 2 loss for the viewer, rating gap viewer - opponent)."""
    res = np.array([g['result'] for g in games])
    rw = np.array([rating.get(g['white_team'], 1500.0) for g in games])
    rb = np.array([rating.get(g['black_team'], 1500.0) for g in games])
    gi = data['game'].astype(np.int64)
    white_viewer = data['viewer'] == 0
    r = res[gi]
    white_won, draw = r == '1-0', r == '1/2-1/2'
    win = np.where(white_viewer, white_won, ~white_won & ~draw)
    y = np.where(draw, 1, np.where(win, 0, 2)).astype(np.int64)
    gap = np.where(white_viewer, rw[gi] - rb[gi], rb[gi] - rw[gi]).astype(np.float32)
    return y, gap


def to_tensors(data, y, gap, idx, device):
    def t(a, dtype=torch.long):
        return torch.from_numpy(np.ascontiguousarray(a[idx])).to(device=device, dtype=dtype, non_blocking=True)
    return (t(data['cur']), t(data['last']), t(data['age']), t(data['inv']), t(data['ply']),
            t(data['to_move']), torch.from_numpy(gap_bucket(gap[idx]).astype(np.int64)).to(device)), t(y)


@torch.no_grad()
def predict(model, data, y, gap, device, batch=4096, zero_gap=False):
    model.eval()
    out = []
    g = np.zeros_like(gap) if zero_gap else gap
    for s in range(0, len(y), batch):
        idx = np.arange(s, min(s + batch, len(y)))
        x, _ = to_tensors(data, y, g, idx, device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            logits = model(*x)
        out.append(torch.softmax(logits.float(), -1).cpu().numpy())
    model.train()
    return np.concatenate(out)


def metrics(p: np.ndarray, y: np.ndarray) -> dict:
    eps = 1e-7
    ll = float(-np.log(np.clip(p[np.arange(len(y)), y], eps, 1)).mean())
    acc = float((p.argmax(1) == y).mean())
    score_pred = p[:, 0] + 0.5 * p[:, 1]
    score_true = np.where(y == 0, 1.0, np.where(y == 1, 0.5, 0.0))
    return {'logloss': round(ll, 4), 'acc': round(acc, 4), 'brier_score': round(float(((score_pred - score_true) ** 2).mean()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shards', default=str(ROOT / 'data/shards/arena30k_capmark'))
    ap.add_argument('--lb', default=str(ROOT / 'data/lb_2026-12-06.json'))
    ap.add_argument('--out', default=str(ROOT / 'checkpoints/value_v0'))
    ap.add_argument('--epochs', type=float, default=2.0)
    ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--max-train', type=int, default=None)
    ap.add_argument('--no-gap', action='store_true')
    ap.add_argument('--d-model', type=int, default=128)
    ap.add_argument('--layers', type=int, default=4)
    args = ap.parse_args()

    root, out = Path(args.shards), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    games = json.load(open(root / 'meta.json'))['games']
    rating = ratings(Path(args.lb))
    tr = load_split(root, 'train', args.max_train)
    va = load_split(root, 'val', 200_000)
    te = load_split(root, 'test')
    ytr, gtr = labels(tr, games, rating)
    yva, gva = labels(va, games, rating)
    yte, gte = labels(te, games, rating)
    print(f'train {len(ytr)}  val {len(yva)}  test {len(yte)}  label mix train {np.bincount(ytr, minlength=3) / len(ytr)}', flush=True)

    cfg = ValueConfig(d_model=args.d_model, n_layers=args.layers, use_gap=not args.no_gap)
    model = build(cfg).to(device)
    print(f'params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = int(args.epochs * len(ytr) / args.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 500) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    rng = np.random.default_rng(0)
    t0, step, best = time.time(), 0, 1e9
    while step < steps:
        perm = rng.permutation(len(ytr))
        for s in range(0, len(perm) - args.batch + 1, args.batch):
            idx = np.sort(perm[s:s + args.batch])
            x, yy = to_tensors(tr, ytr, gtr, idx, device)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                loss = F.cross_entropy(model(*x).float(), yy)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 500 == 0:
                print(f'step {step}/{steps}  loss {loss.item():.4f}  {time.time() - t0:.0f}s', flush=True)
            if step % 2500 == 0 or step == steps:
                m = metrics(predict(model, va, yva, gva, device), yva)
                print(f'  val {m}', flush=True)
                if m['logloss'] < best:
                    best = m['logloss']
                    torch.save(model.state_dict(), out / 'model.pt')
            if step >= steps:
                break
    model.load_state_dict(torch.load(out / 'model.pt'))
    p_gap = predict(model, te, yte, gte, device)
    p_zero = predict(model, te, yte, gte, device, zero_gap=True)
    res = {'test_with_gap': metrics(p_gap, yte), 'test_gap_zero': metrics(p_zero, yte), 'n_test': int(len(yte))}
    print(json.dumps(res), flush=True)
    json.dump({'config': config_dict(cfg), 'args': vars(args), 'results': res}, open(out / 'config.json', 'w'), indent=1)
    np.savez_compressed(out / 'test_preds.npz', p_gap=p_gap.astype(np.float32), p_zero=p_zero.astype(np.float32),
                        y=yte, gap=gte, game=te['game'], viewer=te['viewer'], t=te['t'])


if __name__ == '__main__':
    main()
