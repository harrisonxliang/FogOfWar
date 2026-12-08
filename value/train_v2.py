"""Value network v2: v1 + objective capture labels + own/opponent rating conditioning.

    .venv/bin/python -m value.train_v2 --out checkpoints/value_v2

Adds to v1 (value/train_v1.py):
  objective heads  obj (pawns the viewer can win now, or minus what the opponent
                   can win, under best capture play on the true board), kc_us,
                   kc_them (king capture available) -- value/labels_obj.py.
                   Opponent-agnostic: what COULD happen, not what a player did.
  ratings          own and opponent rating tokens instead of the gap token, so the
                   bot can query "vs a strong (2100) opponent": positions that only
                   work because weak opponents miss things then look risky.
Test outputs: p_gap (true ratings), p_zero (both 1700), p_strong (1700 vs 2100).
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

from value.model import ValueConfig, build, config_dict, rating_bucket, GAP_ZERO
from value.train import load_split, labels, ratings, metrics, predict as predict_v0
from value.train_v1 import td_partner, MIRROR, INV_SWAP

ROOT = Path(__file__).resolve().parent.parent
AUX = ('d4', 'd8', 'd16', 'drop2', 'king8', 'obj', 'kc_us', 'kc_them')
REG = (0, 1, 2, 5)          # regression heads (scaled by 1/3); the rest are binary


def row_ratings(data, games, rating):
    rw = np.array([rating.get(g['white_team'], 1500.0) for g in games])
    rb = np.array([rating.get(g['black_team'], 1500.0) for g in games])
    gi = data['game'].astype(np.int64)
    white = data['viewer'] == 0
    own = np.where(white, rw[gi], rb[gi]).astype(np.float32)
    opp = np.where(white, rb[gi], rw[gi]).astype(np.float32)
    return own, opp


def inputs(data, own, opp, idx, device):
    def t(a):
        return torch.from_numpy(np.ascontiguousarray(a[idx])).to(device=device, dtype=torch.long)
    gap = torch.full((len(idx),), GAP_ZERO, dtype=torch.long, device=device)
    return [t(data['cur']), t(data['last']), t(data['age']), t(data['inv']), t(data['ply']), t(data['to_move']), gap,
            torch.from_numpy(rating_bucket(own[idx]).astype(np.int64)).to(device),
            torch.from_numpy(rating_bucket(opp[idx]).astype(np.int64)).to(device)]


def mirror_half(x, device):
    cur, last, age, inv = x[:4]
    m = torch.rand(cur.shape[0], device=device) < 0.5
    perm, sw = MIRROR.to(device), INV_SWAP.to(device)
    out = [torch.where(m[:, None], a[:, perm], a) for a in (cur, last, age)]
    out.append(torch.where(m[:, None], inv[:, sw], inv))
    return out + x[4:]


@torch.no_grad()
def predict(model, data, own, opp, device, batch=4096):
    model.eval()
    wdl, aux = [], []
    for s in range(0, len(own), batch):
        idx = np.arange(s, min(s + batch, len(own)))
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            lg, ax = model.forward_all(*inputs(data, own, opp, idx, device))
        wdl.append(torch.softmax(lg.float(), -1).cpu().numpy())
        aux.append(ax.float().cpu().numpy())
    model.train()
    return np.concatenate(wdl), np.concatenate(aux)


def auc(score, positive):
    r = np.argsort(np.argsort(score)) + 1
    n1 = positive.sum()
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * (~positive).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shards', default=str(ROOT / 'data/shards/arena30k_capmark'))
    ap.add_argument('--aux-dir', default=str(ROOT / 'data/shards/arena30k_capmark_aux'))
    ap.add_argument('--teacher', default=str(ROOT / 'checkpoints/value_v0'))
    ap.add_argument('--lb', default=str(ROOT / 'data/lb_2026-12-06.json'))
    ap.add_argument('--out', default=str(ROOT / 'checkpoints/value_v2'))
    ap.add_argument('--epochs', type=float, default=2.0)
    ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--aux-weight', type=float, default=0.3)
    ap.add_argument('--td-mix', type=float, default=0.5)
    args = ap.parse_args()

    root, out = Path(args.shards), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    games = json.load(open(root / 'meta.json'))['games']
    rating = ratings(Path(args.lb))
    tr, va, te = load_split(root, 'train'), load_split(root, 'val', 200_000), load_split(root, 'test')
    ytr, gtr = labels(tr, games, rating)
    yva, _ = labels(va, games, rating)
    yte, gte = labels(te, games, rating)
    otr, ptr_ = row_ratings(tr, games, rating)
    ova, pva = row_ratings(va, games, rating)
    ote, pte = row_ratings(te, games, rating)

    def aux_matrix(split):
        a = np.load(Path(args.aux_dir) / f'{split}.npz')
        b = np.load(Path(args.aux_dir) / f'{split}_obj.npz')
        m = np.stack([a[k] for k in AUX[:5]] + [b[k] for k in AUX[5:]], 1).astype(np.float32)
        m[:, list(REG)] /= 3.0
        return m
    A, Ate = aux_matrix('train'), aux_matrix('test')

    target = np.eye(3, dtype=np.float32)[ytr]
    tcfg = json.load(open(Path(args.teacher) / 'config.json'))['config']
    teacher = build(tcfg).to(device)
    teacher.load_state_dict(torch.load(Path(args.teacher) / 'model.pt'))
    p0 = predict_v0(teacher, tr, ytr, gtr, device)
    j = td_partner(tr)
    has = j >= 0
    target[has] = (1 - args.td_mix) * target[has] + args.td_mix * p0[j[has]]
    del teacher

    cfg = ValueConfig(n_aux=len(AUX), use_gap=False, use_ratings=True)
    model = build(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = int(args.epochs * len(ytr) / args.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 500) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    reg, binr = torch.tensor(REG, device=device), torch.tensor([i for i in range(len(AUX)) if i not in REG], device=device)
    rng = np.random.default_rng(0)
    t0, step, best = time.time(), 0, 1e9
    while step < steps:
        perm = rng.permutation(len(ytr))
        for s in range(0, len(perm) - args.batch + 1, args.batch):
            idx = np.sort(perm[s:s + args.batch])
            x = mirror_half(inputs(tr, otr, ptr_, idx, device), device)
            tgt = torch.from_numpy(target[idx]).to(device)
            a = torch.from_numpy(A[idx]).to(device)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                logits, aux = model.forward_all(*x)
            logits, aux = logits.float(), aux.float()
            loss = -(tgt * F.log_softmax(logits, -1)).sum(-1).mean() + args.aux_weight * (
                F.smooth_l1_loss(aux[:, reg], a[:, reg]) + F.binary_cross_entropy_with_logits(aux[:, binr], a[:, binr]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 1000 == 0:
                print(f'step {step}/{steps}  loss {loss.item():.4f}  {time.time() - t0:.0f}s', flush=True)
            if step % 2500 == 0 or step == steps:
                m = metrics(predict(model, va, ova, pva, device)[0], yva)
                print(f'  val {m}', flush=True)
                if m['logloss'] < best:
                    best = m['logloss']
                    torch.save(model.state_dict(), out / 'model.pt')
            if step >= steps:
                break
    model.load_state_dict(torch.load(out / 'model.pt'))
    p_gap, aux_te = predict(model, te, ote, pte, device)
    eq = np.full_like(ote, 1700.0)
    p_zero, _ = predict(model, te, eq, eq, device)
    p_strong, aux_strong = predict(model, te, eq, np.full_like(ote, 2100.0), device)
    res = {'test_with_ratings': metrics(p_gap, yte), 'test_equal_1700': metrics(p_zero, yte), 'n_test': int(len(yte))}
    opp_to_move = te['to_move'] == 0
    true_obj = Ate[:, 5] * 3.0
    res['auc_opp_can_win2 (opp to move)'] = round(auc(-aux_te[opp_to_move, 5], true_obj[opp_to_move] <= -2), 4)
    res['auc_drop2'] = round(auc(aux_te[:, 3], Ate[:, 3] > 0.5), 4)
    res['auc_kc_them'] = round(auc(aux_te[:, 7], Ate[:, 7] > 0.5), 4)
    res['mean_pred_obj_opp_to_move: true ratings / vs 2100'] = [round(float(aux_te[opp_to_move, 5].mean() * 3), 3),
                                                                round(float(aux_strong[opp_to_move, 5].mean() * 3), 3)]
    print(json.dumps(res), flush=True)
    json.dump({'config': config_dict(cfg), 'args': vars(args), 'results': res}, open(out / 'config.json', 'w'), indent=1)
    np.save(out / 'test_aux.npy', aux_te.astype(np.float32))
    np.savez_compressed(out / 'test_preds.npz', p_gap=p_gap.astype(np.float32), p_zero=p_zero.astype(np.float32),
                        p_strong=p_strong.astype(np.float32), y=yte, gap=gte, game=te['game'], viewer=te['viewer'], t=te['t'])


if __name__ == '__main__':
    main()
