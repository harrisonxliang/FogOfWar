"""Explicit-danger move choice on the move benchmark (v14's 667 real decision points).

score(move) = mean over sampled boards of [material the move captures in that board
              - the opponent's best capture gain afterwards (C++ FoW quiescence)]
Boards: 16 belief-weighted (as the network test), 200 uniform over the tracker's
consistent set, 200 belief-weighted. Also: ties broken by the v2 network's value,
and "v14 + veto" (keep v14's move unless its score is > 1 pawn below the best).

Metrics: Stockfish true-board regret / piece blunders (data/rank_v14.npz), and the
fog-valid one: material the opponent can win immediately after the chosen move
with direct captures on the true board (the capturer always sees its target).

    .venv/bin/python -m value.danger_test --games-dir <v14 games dir>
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
CAP = str(ROOT / 'belief/B_capmark_int8.onnx')
TEAM = "baby there's no plane"
VAL = {1: 1.0, 2: 3.0, 3: 3.0, 4: 5.0, 5: 9.0, 6: 15.0}
KING_CP = 50_000.0


def opp_gain(board, mover_white):
    """Pawns the side to move (the opponent) can win now with best capture play."""
    from bot.cpp_search import cpp_search, cpp_eval
    q = cpp_search(board, not mover_white, 0)
    if q >= KING_CP:
        return 15.0
    return float(np.clip((q - cpp_eval(board, not mover_white, False)) / 100.0, 0, 15))


def move_scores(boards, weights, ucis, me):
    import chess
    s = np.zeros(len(ucis))
    for b, w in zip(boards, weights):
        bb = b.copy(stack=False)
        bb.turn = me
        legal = {m.uci() for m in bb.pseudo_legal_moves}
        for j, u in enumerate(ucis):
            if u not in legal:
                continue                      # impossible in this board: counts 0
            m = chess.Move.from_uci(u)
            v = bb.piece_at(m.to_square)
            cap = VAL[v.piece_type] if v is not None and v.color != me else 0.0
            x = bb.copy(stack=False)
            x.push(m)
            s[j] += w * (cap - opp_gain(x, me))
    return s


def game_job(args):
    gpath, wanted, moves_by_ply = args
    import chess
    from referee import FowBoard
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import make_weighter
    d = json.load(gzip.open(gpath))
    me = d['white'] == TEAM
    key = 'white' if me else 'black'
    fr = d['frames']
    tr = CppTracker(me, cap=100_000, seed=0, time_budget=1.5)
    W = make_weighter(CAP, me)
    W.topk, W.topk_random = True, 128
    fb = FowBoard()
    out = []
    for p in range(len(fr) - 1):
        if p > 0:
            fb.push(chess.Move.from_uci(fr[p]['move']))
        obs = fr[p][key]
        tr.update(obs)
        W.observe(obs)
        if p + 1 in wanted:
            ucis = moves_by_ply[p + 1]
            rng = np.random.default_rng(zlib.crc32(f"{d['id']}{p}".encode()))
            allw = tr.worlds()
            n_all = len(allw)
            res = {'game': d['id'], 'ply': p + 1}
            if n_all > 1:
                scored, lw, _ = W.score_worlds(allw, rng, max_scored=1536)
                w = np.exp(np.asarray(lw, float) - np.max(lw)) if lw is not None else np.ones(len(scored))
                w /= w.sum()
                b16 = [scored[int(i)] for i in rng.choice(len(scored), 16, p=w)]
                bw200 = [scored[int(i)] for i in rng.choice(len(scored), 200, p=w)]
                iu = rng.choice(n_all, min(200, n_all), replace=False)
                bu200 = [allw[int(i)] for i in iu]
            else:
                b16 = bw200 = bu200 = [allw[0]]
            for name, bs in (('belief16', b16), ('uniform200', bu200), ('belief200', bw200)):
                res[name] = move_scores(bs, np.full(len(bs), 1.0 / len(bs)), ucis, me).tolist()
            # true-board quantities (metrics / oracle only)
            tb = fb.copy(stack=False)
            res['true'] = move_scores([tb], [1.0], ucis, me).tolist()
            gains = []
            for u in ucis:
                x = tb.copy(stack=False)
                x.push(chess.Move.from_uci(u))
                gains.append(opp_gain(x, me))
            res['true_opp_gain'] = gains
            out.append(res)
        if (p + 1) % 2 == (1 if me else 0) and p + 1 < len(fr):
            mv = fr[p + 1]['move']
            tr.record_move(chess.Move.from_uci(mv))
            W.record_move(mv)
    return out


def main():
    import torch
    from value.model import build
    import value.rank_eval as RE
    ap = argparse.ArgumentParser()
    ap.add_argument('--games-dir', required=True)
    ap.add_argument('--jobs', type=int, default=12)
    ap.add_argument('--value-run', default=str(ROOT / 'checkpoints/value_v2'))
    ap.add_argument('--out', default=str(ROOT / 'data/danger_test.json'))
    args = ap.parse_args()
    z = np.load(ROOT / 'data/rank_v14.npz')
    nm, nw = z['n_moves'], int(z['n_worlds'])
    off = np.concatenate([[0], np.cumsum(nm)])
    sf = [z['sf'][off[i]:off[i + 1]] for i in range(len(nm))]
    mv = [list(z['moves'][off[i]:off[i + 1]]) for i in range(len(nm))]
    keys = [(str(g), int(p)) for g, p in zip(z['game'], z['ply'])]
    by_game = {}
    for (g, p), ms in zip(keys, mv):
        by_game.setdefault(g, {})[p] = ms
    jobs = [(str(Path(args.games_dir) / f'{g}.json.gz'), set(d), d) for g, d in sorted(by_game.items())]
    with Pool(args.jobs) as pool:
        res = {(r['game'], r['ply']): r for chunk in pool.imap_unordered(game_job, jobs) for r in chunk}
    json.dump([res[k] for k in keys], open(args.out, 'w'))
    R = [res[k] for k in keys]

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = json.load(open(Path(args.value_run) / 'config.json'))['config']
    model = build(cfg).to(dev).eval()
    model.load_state_dict(torch.load(Path(args.value_run) / 'model.pt', map_location=dev))
    sc, aux = RE.scores(model, z, 'fair', dev)
    val = [sc[off[i] * nw:off[i + 1] * nw].reshape(nm[i], nw).mean(1) for i in range(len(nm))]
    pred = [aux[off[i] * nw:off[i + 1] * nw, 5].reshape(nm[i], nw).mean(1) * 3 for i in range(len(nm))]
    pos = {(r['game'], r['ply']): r for r in map(json.loads, open(ROOT / 'reports/v14_security/sweep_v14.jsonl'))}
    v14 = [mv[i].index(pos[k]['base']) if pos[k]['base'] in mv[i] else int(np.argmax(sf[i])) for i, k in enumerate(keys)]
    arena = [mv[i].index(pos[k]['played']) if pos[k]['played'] in mv[i] else int(np.argmax(sf[i])) for i, k in enumerate(keys)]

    def pick(scores, tie=None):
        out = []
        for i, s in enumerate(scores):
            s = np.asarray(s, float) + (1e-3 * np.asarray(tie[i]) if tie is not None else 0.0)
            out.append(int(np.argmax(s)))
        return out

    def veto(scores, base, margin=1.0, tie=None):
        out = []
        for i, s in enumerate(scores):
            s = np.asarray(s, float)
            out.append(base[i] if s[base[i]] >= s.max() - margin else pick([s], None if tie is None else [tie[i]])[0])
        return out

    true_gain = [np.asarray(r['true_opp_gain']) for r in R]
    cap_true = [np.asarray(r['true']) + g for r, g in zip(R, true_gain)]   # captured material on the true board
    choosers = [('v14 in the real arena game', arena), ('v14 replay', v14),
                ('ORACLE (true board): captured - opponent gain', pick([r['true'] for r in R])),
                ('network guess (v2): captured + predicted danger', pick([c + p for c, p in zip(cap_true, pred)]))]
    for name in ('belief16', 'uniform200', 'belief200'):
        sc_ = [r[name] for r in R]
        choosers.append((f'explicit danger, {name}', pick(sc_)))
        choosers.append((f'explicit danger, {name}, v2 value tie-break', pick(sc_, tie=val)))
        choosers.append((f'v14 + veto from explicit danger ({name})', veto(sc_, v14)))
    print(f"{len(R)} positions\n{'chooser':58s} {'SF regret':>9s} {'SF blunder':>10s} {'opp can win now':>15s} {'hangs >=2':>9s}")
    for lab, ch in choosers:
        reg, bl = RE.evaluate(ch, sf)
        g = np.array([true_gain[i][c] for i, c in enumerate(ch)])
        print(f'{lab:58s} {reg:7.0f}cp {bl:10.1%} {g.mean():13.2f}p {np.mean(g >= 2):9.1%}')


if __name__ == '__main__':
    main()
