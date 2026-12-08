"""Score value-network checkpoints on the move-ranking benchmark (value/rank_data.py).

For each real v14 decision point, the network's move = argmax over legal moves of
the expected score (P(win) + P(draw)/2, rating gap 0) averaged over 16 belief
boards ("fair": what the bot could actually compute) or on the true resulting
observation ("true": privileged reference). Reported against the same Stockfish
MultiPV scores: mean regret of the chosen move, piece-blunder rate (regret >=
300 cp) and the within-position AUC of separating blunders from non-blunders.

    .venv/bin/python -m value.rank_eval checkpoints/value_v0 checkpoints/value_v1 ...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from value.model import GAP_ZERO, build, rating_bucket

ROOT = Path(__file__).resolve().parent.parent
KEYS = ('cur', 'last', 'age', 'inv', 'ply', 'to_move')


@torch.no_grad()
def scores(model, z, prefix, device, batch=8192, own=1700.0, opp=2100.0):
    n = len(z[f'{prefix}_cur'])
    out, aux_out = [], []
    for s in range(0, n, batch):
        x = [torch.from_numpy(z[f'{prefix}_{k}'][s:s + batch].astype(np.int64)).to(device) for k in KEYS]
        nb = x[0].shape[0]
        gap = torch.full((nb,), GAP_ZERO, dtype=torch.long, device=device)
        extra = []
        if getattr(model.cfg, 'use_ratings', False):
            extra = [torch.full((nb,), int(rating_bucket(np.float32(own))), dtype=torch.long, device=device),
                     torch.full((nb,), int(rating_bucket(np.float32(opp))), dtype=torch.long, device=device)]
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            logits, aux = model.forward_all(*x, gap, *extra)
        p = torch.softmax(logits.float(), -1)
        out.append((p[:, 0] + 0.5 * p[:, 1]).cpu().numpy())
        if aux is not None:
            aux_out.append(aux.float().cpu().numpy())
    return np.concatenate(out), (np.concatenate(aux_out) if aux_out else None)


def evaluate(choice_by_pos, sf_by_pos):
    reg, blund = [], []
    for c, sf in zip(choice_by_pos, sf_by_pos):
        r = min(3000.0, max(0.0, sf.max() - sf[c]))
        reg.append(r); blund.append(r >= 300)
    return float(np.mean(reg)), float(np.mean(blund))


def auc_within(score_by_pos, sf_by_pos):
    aucs = []
    for sc, sf in zip(score_by_pos, sf_by_pos):
        bad = sf.max() - sf >= 300
        if bad.any() and (~bad).any():
            gs, bs = sc[~bad], sc[bad]
            aucs.append(((gs[:, None] > bs[None, :]).mean() + 0.5 * (gs[:, None] == bs[None, :]).mean()))
    return float(np.mean(aucs))


def main():
    z = np.load(ROOT / 'data/rank_v14.npz')
    nm, nw = z['n_moves'], int(z['n_worlds'])
    off = np.concatenate([[0], np.cumsum(nm)])
    sf_by_pos = [z['sf'][off[i]:off[i + 1]] for i in range(len(nm))]
    moves_by_pos = [list(z['moves'][off[i]:off[i + 1]]) for i in range(len(nm))]
    pos = {(r['game'], r['ply']): r for r in map(json.loads, open(ROOT / 'reports/v14_security/sweep_v14.jsonl'))}
    keys = list(zip(z['game'], z['ply']))
    rng = np.random.default_rng(0)
    print(f'{len(nm)} positions, {nm.sum()} moves\n')
    rows = []
    for lab, pick in (('arena move (v14 in the real game)', 'played'), ('v14 replay (same budget as other tests)', 'base')):
        ch = [moves_by_pos[i].index(pos[k][pick]) if pos[k][pick] in moves_by_pos[i] else int(np.argmax(sf_by_pos[i])) for i, k in enumerate(keys)]
        rows.append((lab,) + evaluate(ch, sf_by_pos) + (None,))
    ch = [int(rng.integers(0, n)) for n in nm]
    rows.append(('random legal move',) + evaluate(ch, sf_by_pos) + (0.5,))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for run in sys.argv[1:]:
        cfg = json.load(open(Path(run) / 'config.json'))['config']
        model = build(cfg).to(device).eval()
        model.load_state_dict(torch.load(Path(run) / 'model.pt', map_location=device))
        sc_fair, aux_fair = scores(model, z, 'fair', device)
        sc_true, _ = scores(model, z, 'true', device)
        fair_by_pos = [sc_fair[off[i] * nw:off[i + 1] * nw].reshape(nm[i], nw).mean(1) for i in range(len(nm))]
        true_by_pos = [sc_true[off[i]:off[i + 1]] for i in range(len(nm))]
        name = Path(run).name
        rows.append((f'{name}: fair (avg over {nw} belief boards)',) + evaluate([int(np.argmax(s)) for s in fair_by_pos], sf_by_pos) + (auc_within(fair_by_pos, sf_by_pos),))
        rows.append((f'{name}: true resulting view (privileged)',) + evaluate([int(np.argmax(s)) for s in true_by_pos], sf_by_pos) + (auc_within(true_by_pos, sf_by_pos),))
        if aux_fair is not None and aux_fair.shape[1] >= 8:
            # v2 objective head: predicted obj after our move (opponent to move) = -(pawns the
            # opponent can win with best capture play); higher = safer. Averaged over boards.
            ob = aux_fair[:, 5]
            o_by_pos = [ob[off[i] * nw:off[i + 1] * nw].reshape(nm[i], nw).mean(1) for i in range(len(nm))]
            rows.append((f'{name}: objective danger head only (fair)',) + evaluate([int(np.argmax(s)) for s in o_by_pos], sf_by_pos) + (auc_within(o_by_pos, sf_by_pos),))
            comb = [o + 3.0 * f for o, f in zip(o_by_pos, fair_by_pos)]
            rows.append((f'{name}: objective head + value (fair)',) + evaluate([int(np.argmax(s)) for s in comb], sf_by_pos) + (auc_within(comb, sf_by_pos),))
            sc_eq, _ = scores(model, z, 'fair', device, own=1700.0, opp=1700.0)
            eq_by_pos = [sc_eq[off[i] * nw:off[i + 1] * nw].reshape(nm[i], nw).mean(1) for i in range(len(nm))]
            rows.append((f'{name}: value queried vs equal 1700 (fair)',) + evaluate([int(np.argmax(s)) for s in eq_by_pos], sf_by_pos) + (auc_within(eq_by_pos, sf_by_pos),))
        if aux_fair is not None:
            # danger head alone: rank by -(P(net loss >= 2 within 2 moves)), averaged over boards
            dz = 1 / (1 + np.exp(-aux_fair[:, 3]))
            d_by_pos = [-dz[off[i] * nw:off[i + 1] * nw].reshape(nm[i], nw).mean(1) for i in range(len(nm))]
            rows.append((f'{name}: danger head only (fair)',) + evaluate([int(np.argmax(s)) for s in d_by_pos], sf_by_pos) + (auc_within(d_by_pos, sf_by_pos),))
    print(f"{'chooser':52s} {'mean regret':>11s} {'blunder rate':>12s} {'AUC good>blunder':>16s}")
    for lab, r, b, a in rows:
        print(f"{lab:52s} {r:9.0f}cp {b:12.1%} {('' if a is None else f'{a:.3f}'):>16s}")


if __name__ == '__main__':
    main()
