"""Outcome-prediction baselines for the value network, on held-out test-team positions.

For a sample of decision points (viewer to move, frame t >= 16) from test-team
games, computes:
  sf_true  Stockfish on the true board (oracle: sees everything)
  sf_pimc  mean Stockfish over 8 boards drawn from v14's belief weights over
           the C++ tracker's world set (how v14 judges a position)
  material own material minus the enemy's remaining set (from our features)
Each cp score is mapped to win/draw/loss by a 2-fold cross-fitted multinomial
logistic model with the rating gap as a second input, so every baseline gets
the same help the value network gets.

    .venv/bin/python -m value.baselines --games 150 --per-game 10 --out checkpoints/value_v0/baselines.npz
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SF = str(ROOT / 'third_party/stockfish/linux/stockfish')
CAP = str(ROOT / 'belief/B_capmark_int8.onnx')
CLIP = 2000.0
_eng = None


def _sf(board, pov, nodes):
    import chess
    import chess.engine
    global _eng
    b = board.copy(stack=False)
    b.castling_rights = b.clean_castling_rights()
    if not b.is_valid():
        k = b.king(not b.turn)
        if k is not None and b.is_attacked_by(b.turn, k):
            return CLIP if b.turn == pov else -CLIP   # side to move can capture the king
        return None
    for _ in range(2):
        try:
            if _eng is None:
                _eng = chess.engine.SimpleEngine.popen_uci(SF)
                _eng.configure({'Threads': 1, 'Hash': 16})
            s = _eng.analyse(b, chess.engine.Limit(nodes=nodes))['score'].pov(pov).score(mate_score=int(CLIP))
            return float(np.clip(s, -CLIP, CLIP))
        except Exception:
            try:
                _eng.quit()
            except Exception:
                pass
            _eng = None
    return None


def game_job(args):
    """Replay one game from the viewer's side; evaluate at the requested frames."""
    gid, viewer_white, frames_wanted, nodes, n_worlds = args
    import chess
    from referee import FowBoard
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import make_weighter
    d = json.load(gzip.open(ROOT / f'data/raw/games/{gid}.json.gz'))
    fr = d['frames']
    key = 'white' if viewer_white else 'black'
    tr = CppTracker(viewer_white, cap=100_000, seed=0, time_budget=1.5)
    W = make_weighter(CAP, viewer_white)
    W.topk, W.topk_random = True, 128
    fb = FowBoard()
    out = []
    want = set(frames_wanted)
    for p in range(len(fr) - 1):
        if p > 0:
            fb.push(chess.Move.from_uci(fr[p]['move']))
        obs = fr[p][key]
        tr.update(obs)
        W.observe(obs)
        if p in want:
            rng = np.random.default_rng(zlib.crc32(f'{gid}{p}'.encode()))
            worlds = tr.worlds()
            if len(worlds) > 1:
                worlds, lw, _ = W.score_worlds(worlds, rng, max_scored=1536)
                w = np.exp(np.asarray(lw, float) - np.max(lw)) if lw is not None else np.ones(len(worlds))
                w /= w.sum()
                idx = rng.choice(len(worlds), size=min(n_worlds, len(worlds)), replace=False, p=w) \
                    if (w > 0).sum() >= n_worlds else rng.choice(len(worlds), size=n_worlds, p=w)
                boards = [worlds[int(i)] for i in idx]
            else:
                boards = [worlds[0]] if len(worlds) else []
            vals = [_sf(b, viewer_white, nodes) for b in boards]
            vals = [v for v in vals if v is not None]
            true_v = _sf(fb, viewer_white, nodes * 2)
            out.append({'game_id': gid, 't': p, 'sf_true': true_v,
                        'sf_pimc': float(np.mean(vals)) if vals else None, 'n_boards': len(vals)})
        if (p + 1) % 2 == (1 if viewer_white else 0) and p + 1 < len(fr):
            mv = fr[p + 1]['move']
            tr.record_move(chess.Move.from_uci(mv))
            W.record_move(mv)
    return out


def fit_predict_logistic(x: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """2-fold cross-fitted multinomial logistic regression (torch, tiny)."""
    import torch
    p = np.zeros((len(y), 3))
    for f in np.unique(folds):
        trn, tst = folds != f, folds == f
        mu, sd = x[trn].mean(0), x[trn].std(0) + 1e-6
        xt = torch.tensor((x[trn] - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(y[trn])
        lin = torch.nn.Linear(x.shape[1], 3)
        opt = torch.optim.LBFGS(lin.parameters(), max_iter=200)

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(lin(xt), yt) + 1e-4 * (lin.weight ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            p[tst] = torch.softmax(lin(torch.tensor((x[tst] - mu) / sd, dtype=torch.float32)), -1).numpy()
    return p


def main():
    from value.train import load_split, labels, ratings
    ap = argparse.ArgumentParser()
    ap.add_argument('--shards', default=str(ROOT / 'data/shards/arena30k_capmark'))
    ap.add_argument('--lb', default=str(ROOT / 'data/lb_2026-12-06.json'))
    ap.add_argument('--games', type=int, default=150)
    ap.add_argument('--per-game', type=int, default=10)
    ap.add_argument('--nodes', type=int, default=30000)
    ap.add_argument('--worlds', type=int, default=8)
    ap.add_argument('--jobs', type=int, default=12)
    ap.add_argument('--out', default=str(ROOT / 'checkpoints/value_v0/baselines.npz'))
    args = ap.parse_args()
    root = Path(args.shards)
    games = json.load(open(root / 'meta.json'))['games']
    te = load_split(root, 'test')
    y, gap = labels(te, games, ratings(Path(args.lb)))
    rng = np.random.default_rng(0)
    ok = (te['to_move'] == 1) & (te['t'] >= 16)
    pairs = sorted({(int(g), int(v)) for g, v in zip(te['game'][ok], te['viewer'][ok])})
    rng.shuffle(pairs)
    pairs = pairs[:args.games]
    sel_rows, jobs = [], []
    for g, v in pairs:
        rows = np.flatnonzero(ok & (te['game'] == g) & (te['viewer'] == v))
        rows = np.sort(rng.choice(rows, size=min(args.per_game, len(rows)), replace=False))
        sel_rows.append(rows)
        jobs.append((games[g]['id'], v == 0, [int(te['t'][r]) for r in rows], args.nodes, args.worlds))
    with Pool(args.jobs) as pool:
        results = pool.map(game_job, jobs, chunksize=1)
    rows_all, sf_true, sf_pimc = [], [], []
    for rows, res in zip(sel_rows, results):
        by_t = {r['t']: r for r in res}
        for r in rows:
            e = by_t.get(int(te['t'][r]))
            if e is None or e['sf_true'] is None or e['sf_pimc'] is None:
                continue
            rows_all.append(r); sf_true.append(e['sf_true']); sf_pimc.append(e['sf_pimc'])
    rows_all = np.array(rows_all)
    yy, gg = y[rows_all], gap[rows_all]
    # material from our own features: own pieces (all visible to us) minus the enemy's remaining set
    val = np.array([0, 0, 1, 3, 3, 5, 9, 0, 0, 0, 0, 0, 0, 0])      # cur codes 2..7 = own P N B R Q K
    own = val[te['cur'][rows_all].astype(int)].sum(1)
    enemy = (te['inv'][rows_all].astype(float) * np.array([1, 3, 3, 3, 5, 9, 0])).sum(1)
    material = (own - enemy).astype(float)
    folds = (np.array([zlib.crc32(str(int(te['game'][r])).encode()) for r in rows_all]) % 2)
    preds = {}
    for name, x in (('material', material), ('sf_pimc', np.array(sf_pimc)), ('sf_true', np.array(sf_true))):
        preds[name] = fit_predict_logistic(np.stack([x / 100.0 if name != 'material' else x, gg / 100.0], 1), yy, folds)
    np.savez_compressed(args.out, rows=rows_all, y=yy, gap=gg, sf_true=np.array(sf_true), sf_pimc=np.array(sf_pimc),
                        material=material, **{f'p_{k}': v for k, v in preds.items()})
    print(f'saved {len(rows_all)} positions from {len(pairs)} games to {args.out}')


if __name__ == '__main__':
    main()
