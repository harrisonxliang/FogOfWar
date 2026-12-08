"""Value network v1: dense future-event targets + TD-style soft targets + left-right mirroring.

    .venv/bin/python -m value.train_v1 --out checkpoints/value_v1 [--no-td] [--no-aux] [--no-mirror]

Differences from value/train.py (v0):
  aux     extra heads for material change over the next 2/4/8 moves, a net loss
          of >= 2 pawns within 2 moves, and king capture within 8 plies
          (value/labels.py; every position gets its own labels)
  td      win/draw/loss target = 0.5 * final result + 0.5 * v0's prediction for
          the same viewer 8 plies later (a one-step TD(lambda)-style target with
          v0 as the bootstrap), so early positions aren't blamed for late blunders
  mirror  file mirroring (a<->h) of half of each batch; light/dark bishop
          inventory slots swap. FoW is symmetric under it apart from castling.
Same splits, test set and output files as v0, so value/compare.py works unchanged.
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
from value.train import load_split, labels, ratings, metrics, predict

ROOT = Path(__file__).resolve().parent.parent
AUX = ('d4', 'd8', 'd16', 'drop2', 'king8')
MIRROR = torch.arange(64) ^ 7
INV_SWAP = torch.tensor([0, 1, 3, 2, 4, 5, 6])


def td_partner(data) -> np.ndarray:
    """Row index of the same (game, viewer) example 8 frames later, or -1."""
    n = len(data['t'])
    j = np.arange(n) + 8
    ok = j < n
    jj = np.where(ok, j, 0)
    ok &= (data['game'][jj] == data['game']) & (data['viewer'][jj] == data['viewer']) & \
          (data['t'][jj].astype(np.int64) == data['t'].astype(np.int64) + 8)
    return np.where(ok, j, -1)


def batch(data, gap, idx, device):
    def t(a):
        return torch.from_numpy(np.ascontiguousarray(a[idx])).to(device=device, dtype=torch.long)
    return [t(data['cur']), t(data['last']), t(data['age']), t(data['inv']), t(data['ply']),
            t(data['to_move']), torch.from_numpy(gap_bucket(gap[idx]).astype(np.int64)).to(device)]


def mirror_half(x, device):
    cur, last, age, inv = x[:4]
    m = torch.rand(cur.shape[0], device=device) < 0.5
    perm, sw = MIRROR.to(device), INV_SWAP.to(device)
    cur = torch.where(m[:, None], cur[:, perm], cur)
    last = torch.where(m[:, None], last[:, perm], last)
    age = torch.where(m[:, None], age[:, perm], age)
    inv = torch.where(m[:, None], inv[:, sw], inv)
    return [cur, last, age, inv] + x[4:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shards', default=str(ROOT / 'data/shards/arena30k_capmark'))
    ap.add_argument('--aux-dir', default=str(ROOT / 'data/shards/arena30k_capmark_aux'))
    ap.add_argument('--teacher', default=str(ROOT / 'checkpoints/value_v0'))
    ap.add_argument('--lb', default=str(ROOT / 'data/lb_2026-12-06.json'))
    ap.add_argument('--out', default=str(ROOT / 'checkpoints/value_v1'))
    ap.add_argument('--epochs', type=float, default=2.0)
    ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--aux-weight', type=float, default=0.3)
    ap.add_argument('--td-mix', type=float, default=0.5, help='weight of the bootstrap in the WDL target')
    ap.add_argument('--no-td', action='store_true')
    ap.add_argument('--no-aux', action='store_true')
    ap.add_argument('--no-mirror', action='store_true')
    args = ap.parse_args()

    root, out = Path(args.shards), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    games = json.load(open(root / 'meta.json'))['games']
    rating = ratings(Path(args.lb))
    tr, va, te = load_split(root, 'train'), load_split(root, 'val', 200_000), load_split(root, 'test')
    ytr, gtr = labels(tr, games, rating)
    yva, gva = labels(va, games, rating)
    yte, gte = labels(te, games, rating)
    aux_tr = np.load(Path(args.aux_dir) / 'train.npz')
    A = np.stack([aux_tr[k] for k in AUX], 1).astype(np.float32)
    A[:, :3] /= 3.0                                   # material deltas in units of ~a minor piece
    aux_te = np.load(Path(args.aux_dir) / 'test.npz')

    target = np.eye(3, dtype=np.float32)[ytr]
    if not args.no_td:
        tcfg = json.load(open(Path(args.teacher) / 'config.json'))['config']
        teacher = build(tcfg).to(device)
        teacher.load_state_dict(torch.load(Path(args.teacher) / 'model.pt'))
        p0 = predict(teacher, tr, ytr, gtr, device)
        j = td_partner(tr)
        has = j >= 0
        target[has] = (1 - args.td_mix) * target[has] + args.td_mix * p0[j[has]]
        print(f'TD targets for {has.mean():.1%} of rows', flush=True)
        del teacher

    cfg = ValueConfig(n_aux=0 if args.no_aux else len(AUX))
    model = build(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = int(args.epochs * len(ytr) / args.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 500) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    rng = np.random.default_rng(0)
    t0, step, best = time.time(), 0, 1e9
    while step < steps:
        perm = rng.permutation(len(ytr))
        for s in range(0, len(perm) - args.batch + 1, args.batch):
            idx = np.sort(perm[s:s + args.batch])
            x = batch(tr, gtr, idx, device)
            if not args.no_mirror:
                x = mirror_half(x, device)
            tgt = torch.from_numpy(target[idx]).to(device)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                logits, aux = model.forward_all(*x)
            logits = logits.float()
            loss = -(tgt * F.log_softmax(logits, -1)).sum(-1).mean()
            if aux is not None:
                aux = aux.float()
                a = torch.from_numpy(A[idx]).to(device)
                loss = loss + args.aux_weight * (F.smooth_l1_loss(aux[:, :3], a[:, :3])
                                                 + F.binary_cross_entropy_with_logits(aux[:, 3:], a[:, 3:]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 1000 == 0:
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
    if cfg.n_aux:
        model.eval()
        outs = []
        with torch.no_grad():
            for s in range(0, len(yte), 4096):
                idx = np.arange(s, min(s + 4096, len(yte)))
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                    outs.append(model.forward_all(*batch(te, gte, idx, device))[1].float().cpu().numpy())
        au = np.concatenate(outs)
        for k, i in (('drop2', 3), ('king8', 4)):
            yb = aux_te[k] > 0.5
            r = np.argsort(np.argsort(au[:, i])) + 1
            res[f'auc_{k}'] = round(float((r[yb].sum() - yb.sum() * (yb.sum() + 1) / 2) / (yb.sum() * (~yb).sum())), 4)
        res['corr_d8'] = round(float(np.corrcoef(au[:, 1], aux_te['d8'])[0, 1]), 4)
        np.save(out / 'test_aux.npy', au.astype(np.float32))
    print(json.dumps(res), flush=True)
    json.dump({'config': config_dict(cfg), 'args': vars(args), 'results': res}, open(out / 'config.json', 'w'), indent=1)
    np.savez_compressed(out / 'test_preds.npz', p_gap=p_gap.astype(np.float32), p_zero=p_zero.astype(np.float32),
                        y=yte, gap=gte, game=te['game'], viewer=te['viewer'], t=te['t'])


if __name__ == '__main__':
    main()
