"""Replay v14 vs v15 arms on v14's 667 benchmark positions (same seeds/budgets as
reports/v14_security/sweep_v14.py: plies >= 16, every other own move, budget =
arena time spent / 2.5). Grade with data/rank_v14.npz (Stockfish true-board scores
for every legal move) via grade_v15.py.

    cd reports/v15 && ../../.venv/bin/python sweep_v15.py 7
"""
import dataclasses
import glob
import gzip
import json
import sys
import zlib

R = '/home/mrpotato/classes/6.7980/FogOfWar'
sys.path.insert(0, R)
import chess
import numpy as np
from tracker.cpp_tracker import CppTracker
from bot.configs import for_method
from bot.planner import plan_move
from bot.beliefs import make_weighter
from bot.entry import add_plausibility, set_endgame_terms, set_piece_exposure, set_kernel_toggles
from bot.opening_prior import add_opening_prior
from bot.capture_risk import capture_risk_penalties
from referee import FowBoard

CAP = R + '/belief/B_capmark_int8.onnx'
SF = R + '/third_party/stockfish/linux/stockfish'
T = "baby there's no plane"
GAMES = '/tmp/claude-1000/s/398233321973/scratchpad/v14'


import os
ARMS = os.environ.get('ARMS', 'v14,v15_mix,v15_r1,v15_r2').split(',')
OUT = os.environ.get('OUT', 'sweep_v15.jsonl')


def arms(cfg):
    v = lambda **k: dataclasses.replace(cfg, v15=1.0, **k)
    table = {'v14': cfg, 'v15_mix': v(v15_risk=0.0), 'v15_r1': v(v15_risk=1.0), 'v15_r2': v(v15_risk=2.0),
             'v16': dataclasses.replace(cfg, safety_first=1.0),
             'v17': dataclasses.replace(cfg, verify=1.0),
             'v14t': dataclasses.replace(cfg, verify_mult=1.75)}   # v14 given v17's extra time
    # a trailing digit is a repeat of the same arm (separate run, same seed): v14_2, v16_2
    return tuple((a, table[a.rsplit('_', 1)[0] if a.rsplit('_', 1)[-1].isdigit() else a]) for a in ARMS)


def run_game(path):
    rows = []
    cfg = for_method('A', eval_mode='stockfish', sf_path=SF, belief_onnx=CAP)
    set_endgame_terms(cfg.endgame_terms > 0); set_piece_exposure(cfg.piece_exposure); set_kernel_toggles(cfg)
    d = json.load(gzip.open(path)); me = d['white'] == T; fr = d['frames']; key = 'white' if me else 'black'; ci = 0 if me else 1
    tr = CppTracker(me, cap=100_000, seed=0, time_budget=1.5)
    W = make_weighter(CAP, me); W.topk = cfg.belief_topk > 0; W.topk_random = int(cfg.belief_topk_random)
    fb = FowBoard(); ours = 0
    for p in range(len(fr) - 1):
        if p > 0:
            fb.push(chess.Move.from_uci(fr[p]['move']))
        obs = fr[p][key]; tr.update(obs); W.observe(obs)
        if (p + 1) % 2 != (1 if me else 0):
            continue
        played = fr[p + 1]['move']
        if p + 1 >= 16 and ours % 2 == 0:
            legal = tr.legal_moves(); seed = zlib.crc32(f"{d['id']}{p}".encode())
            spent = fr[p]['clocks'][ci] - fr[p + 1]['clocks'][ci] + 2.0; bud = max(0.3, spent / 2.5)
            worlds = tr.worlds(); allw = worlds; lw = None
            if len(worlds) > 1:
                worlds, lw, _ = W.score_worlds(worlds, np.random.default_rng(seed), max_scored=1536)
            if lw is not None and cfg.belief_temp != 1.0: lw = np.asarray(lw, float) / cfg.belief_temp
            if lw is not None and cfg.plaus_temp > 0: lw = add_plausibility(lw, worlds, me, cfg)
            if cfg.opening_prior > 0 and len(worlds) > 1:
                lw = add_opening_prior(lw if lw is not None else np.zeros(len(worlds)), worlds, 2 * ours + (0 if me else 1), cfg.opening_alpha)
            crisk = capture_risk_penalties(obs, me, legal, worlds, cfg.capture_risk) if cfg.capture_risk > 0 else {}
            out = {'game': d['id'], 'ply': p + 1, 'played': played, 'budget': bud, 'S': tr.size()}
            for name, c in arms(cfg):
                base_name = name.rsplit('_', 1)[0] if name.rsplit('_', 1)[-1].isdigit() else name
                b_arm = bud * c.verify_mult if base_name == 'v14t' else bud
                vx = (c.verify_mult - 1.0) * bud if c.verify > 0 else 0.0
                ch, dg = plan_move(worlds, legal, me, c, b_arm, np.random.default_rng(seed),
                                   danger_index=0 if tr.danger() else None, log_weights=lw,
                                   extra_penalties=dict(crisk), ply=p, all_worlds=allw,
                                   verify_extra=vx)
                out[name] = ch
                out[name + '_verify'] = dg.get('verify')
                out[name + '_breadth'] = dg.get('breadth')
                out[name + '_rounds'] = dg.get('completed_rounds')
                out[name + '_safety'] = dg.get('safety')
            rows.append(out)
        tr.record_move(chess.Move.from_uci(played)); W.record_move(played); ours += 1
    return rows


if __name__ == '__main__':
    from multiprocessing import Pool
    files = sorted(glob.glob(GAMES + '/*.json.gz'))
    if len(sys.argv) > 2:
        files = files[:int(sys.argv[2])]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 7) as pool, open(OUT, 'w') as fh:
        n = 0
        for rows in pool.imap_unordered(run_game, files):
            for r in rows:
                fh.write(json.dumps(r) + '\n')
            n += len(rows); print(n, file=sys.stderr, flush=True)
