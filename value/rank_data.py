"""Move-ranking benchmark data: v14's real arena decision points, every legal move.

For each position (from reports/v14_security/sweep_v14.jsonl, v14's own arena
games) and each legal move m, builds the value network's input for the position
AFTER m as the bot would see it:
  fair   for each of 16 boards drawn from v14's belief weights over the tracker's
         world set: our observation after m in that board (the bot cannot know
         which board is real, so it averages over them)
  true   our observation after m on the real board (privileged; optimistic reference)
and Stockfish's score of m on the real board (all moves at once via MultiPV).

    .venv/bin/python -m value.rank_data --games-dir <dir of v14 game .json.gz> --out data/rank_v14.npz
"""
from __future__ import annotations

import argparse
import copy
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
TEAM = "baby there's no plane"
N_WORLDS = 16
WIN = 3000.0
_eng = None


def sf_all_moves(board, legal, pov, nodes):
    """cp (pov) after each legal FoW move on the true board."""
    import chess
    import chess.engine
    global _eng
    out = {}
    enemy_king = board.king(not pov)
    for m in legal:
        if enemy_king is not None and m.to_square == enemy_king:
            out[m.uci()] = WIN                     # capturing the king wins
    b = board.copy(stack=False)
    b.castling_rights = b.clean_castling_rights()
    if b.is_valid():
        for _ in range(2):
            try:
                if _eng is None:
                    _eng = chess.engine.SimpleEngine.popen_uci(SF)
                    _eng.configure({'Threads': 1, 'Hash': 32})
                infos = _eng.analyse(b, chess.engine.Limit(nodes=nodes), multipv=max(1, b.legal_moves.count()))
                for info in infos:
                    if 'pv' in info and info['pv']:
                        u = info['pv'][0].uci()
                        out.setdefault(u, float(np.clip(info['score'].pov(pov).score(mate_score=int(WIN)), -WIN, WIN)))
                break
            except Exception:
                try:
                    _eng.quit()
                except Exception:
                    pass
                _eng = None
    for m in legal:
        out.setdefault(m.uci(), -WIN)              # leaves our king capturable (illegal in chess)
    return out


def after_features(vt, move_uci, obs_after):
    from belief.features import stack_features
    v = copy.deepcopy(vt)
    v.own_move(move_uci)
    v.observe(obs_after)
    return v.features()


def game_job(args):
    gpath, wanted, nodes = args
    import chess
    from referee import FowBoard, observation, fow_moves
    from tracker.cpp_tracker import CppTracker
    from bot.beliefs import make_weighter
    from belief.features import ViewTracker, stack_features
    d = json.load(gzip.open(gpath))
    me = d['white'] == TEAM
    key = 'white' if me else 'black'
    fr = d['frames']
    tr = CppTracker(me, cap=100_000, seed=0, time_budget=1.5)
    W = make_weighter(CAP, me)
    W.topk, W.topk_random = True, 128
    vt = ViewTracker(me, capture_marks=True)
    fb = FowBoard()
    out = []
    for p in range(len(fr) - 1):
        if p > 0:
            mv = fr[p]['move']
            fb.push(chess.Move.from_uci(mv))
            if (p % 2 == 1) == me:
                vt.own_move(mv)
        obs = fr[p][key]
        tr.update(obs)
        W.observe(obs)
        vt.observe(obs)
        if p + 1 in wanted:
            rng = np.random.default_rng(zlib.crc32(f"{d['id']}{p}".encode()))
            legal = list(fow_moves(fb))
            worlds = tr.worlds()
            if len(worlds) > 1:
                worlds, lw, _ = W.score_worlds(worlds, rng, max_scored=1536)
                w = np.exp(np.asarray(lw, float) - np.max(lw)) if lw is not None else np.ones(len(worlds))
                w /= w.sum()
                idx = rng.choice(len(worlds), size=N_WORLDS, p=w)
                boards = [worlds[int(i)] for i in idx]
            else:
                boards = [worlds[0]] * N_WORLDS
            wb = []
            for b in boards:
                bb = FowBoard(b.fen()) if not isinstance(b, FowBoard) else b.copy(stack=False)
                bb.turn = me
                wb.append((bb, {x.uci() for x in fow_moves(bb)}))
            feats_fair, feats_true, ucis = [], [], []
            for m in legal:
                u = m.uci()
                ucis.append(u)
                tb = fb.copy(stack=False); tb.push(m)
                feats_true.append(after_features(vt, u, observation(tb, me)))
                for b0, moves0 in wb:
                    if u in moves0:
                        bb = b0.copy(stack=False)
                        bb.push(chess.Move.from_uci(u))
                        feats_fair.append(after_features(vt, u, observation(bb, me)))
                    else:
                        feats_fair.append(feats_true[-1])   # move impossible in this board: fall back
            sf = sf_all_moves(fb, legal, me, nodes)
            out.append({'game': d['id'], 'ply': p + 1, 'moves': ucis, 'sf': [sf[u] for u in ucis],
                        'fair': stack_features(feats_fair), 'true': stack_features(feats_true)})
        if (p + 1) % 2 == (1 if me else 0) and p + 1 < len(fr):
            mv = fr[p + 1]['move']
            tr.record_move(chess.Move.from_uci(mv))
            W.record_move(mv)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games-dir', required=True)
    ap.add_argument('--positions', default=str(ROOT / 'reports/v14_security/sweep_v14.jsonl'))
    ap.add_argument('--nodes', type=int, default=300_000)
    ap.add_argument('--jobs', type=int, default=12)
    ap.add_argument('--out', default=str(ROOT / 'data/rank_v14.npz'))
    args = ap.parse_args()
    pos = [json.loads(l) for l in open(args.positions)]
    by_game = {}
    for r in pos:
        by_game.setdefault(r['game'], set()).add(r['ply'])
    jobs = [(str(Path(args.games_dir) / f'{g}.json.gz'), plies, args.nodes) for g, plies in sorted(by_game.items())
            if (Path(args.games_dir) / f'{g}.json.gz').exists()]
    with Pool(args.jobs) as pool:
        res = [x for chunk in pool.imap_unordered(game_job, jobs) for x in chunk]
    keys = ('cur', 'last', 'age', 'inv', 'ply', 'to_move')
    arr = {f'{s}_{k}': np.concatenate([r[s][k] for r in res]).astype(np.uint8) for s in ('fair', 'true') for k in keys}
    n_moves = np.array([len(r['moves']) for r in res])
    np.savez_compressed(args.out, n_moves=n_moves, sf=np.concatenate([r['sf'] for r in res]).astype(np.float32),
                        moves=np.array([u for r in res for u in r['moves']]), game=np.array([r['game'] for r in res]),
                        ply=np.array([r['ply'] for r in res]), n_worlds=N_WORLDS, **arr)
    print(f'saved {len(res)} positions, {n_moves.sum()} moves to {args.out}')


if __name__ == '__main__':
    main()
