#!/usr/bin/env python3
"""Re-run OUR side of an arena replay through the real bot stack, instrumented.

History always follows the moves actually played (so the tracker state matches
the real game); at each target ply the harness asks the planner what it WOULD
play and prints the full risk/value picture: per-move king-loss mass, the
allowed set, the chosen move vs the move actually played, and whether the
actually-played move was flagged. This is the regression harness for rated
losses (boardeval/NOTES.md post-mortem, Dec 1).

Usage:
    .venv/Scripts/python bot/replay_debug.py local_games/arena/zhgf2qgt.json \
        --side white --plies 18 36 --budget 6
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess
import numpy as np

from bot.beliefs import make_weighter
from bot.configs import for_method
from bot.planner import move_risk, plan_move
from bot.entry import make_tracker


def analyze(replay_path, side_name, targets, budget, method, score_cap,
            belief='checkpoints/v1/belief.onnx'):
    replay = json.loads(Path(replay_path).read_text())
    frames = replay['frames']
    side = side_name == 'white'
    cfg = for_method(method)
    tracker = make_tracker('exact', side, None, 0, 1.5)
    weighter = make_weighter(belief, side)
    rng = np.random.default_rng(0)
    print(f"replay {replay['id']}: we are {side_name} "
          f"({replay[side_name]}), result {replay['result']} ({replay['reason']})\n")

    for i in range(len(frames) - 1):
        ply = frames[i]['ply']
        obs = frames[i][side_name]
        tracker.update(obs)
        if weighter is not None:
            weighter.observe(obs)
        mover_is_us = (ply % 2 == 0) == side
        actual_uci = frames[i + 1]['move']
        if mover_is_us:
            if ply in targets:
                _report(tracker, weighter, side, cfg, rng, ply, actual_uci,
                        budget, score_cap)
            tracker.record_move(chess.Move.from_uci(actual_uci))
            if weighter is not None and hasattr(weighter, 'record_move'):
                weighter.record_move(actual_uci)
    print('done (history replayed to the end)')


def _report(tracker, weighter, side, cfg, rng, ply, actual_uci, budget, score_cap):
    legal = tracker.legal_moves()
    worlds = tracker.worlds()
    total = len(worlds)
    log_weights = None
    if weighter is not None and total > 1:
        worlds, log_weights, _ = weighter.score_worlds(worlds, rng,
                                                       max_scored=score_cap)
    mass, info = move_risk(worlds, legal, side, log_weights=log_weights,
                           epsilon_veto=cfg.epsilon_veto, max_worlds=10_000,
                           rng=rng)  # full slice: exact mass over scored worlds
    by_mass = sorted(zip(legal, mass), key=lambda p: p[1])
    floor = by_mass[0][1]

    print(f'=== ply {ply}: actually played {actual_uci} ===')
    print(f'  |S| total={total} scored={len(worlds)} danger={tracker.danger()} '
          f'risk worlds used={info["risk_worlds"]}')
    print(f'  risk floor={floor:.4f}; per-move mass (sorted, * = played):')
    for move, m in by_mass:
        marker = ' *' if move.uci() == actual_uci else ''
        print(f'    {move.uci():7s} mass={m:.4f}{marker}')
    actual_mass = next((m for mv, m in zip(legal, mass)
                        if mv.uci() == actual_uci), None)
    print(f'  played-move mass={actual_mass:.4f} -> risk penalty '
          f'{actual_mass * cfg.risk_penalty:.0f} cp '
          f'(capped out: {actual_mass > max(floor + 1e-9, cfg.risk_cap)})')

    chosen, diag = plan_move(worlds, legal, side, cfg, budget, rng,
                             danger_index=0 if tracker.danger() else None,
                             log_weights=log_weights)
    print(f'  planner would play: {chosen} '
          f'(rounds={diag["completed_rounds"]}, '
          f'allowed={diag["risk"]["allowed"]}/{diag["risk"]["legal"]})')

    # Value table: score every legal move the way a full-width round does.
    from boardeval.evaluator import get_eval_config
    from boardeval.weighting import sample_worlds
    from bot.belief_sources import get_belief_source
    from bot.planner import score_pair, _memoized
    evals = get_eval_config(cfg.eval_mode)
    evals = dict(evals, reply=_memoized(evals['reply']),
                 truth=_memoized(evals['truth']))
    source = get_belief_source(cfg)
    indices, agg, _ = sample_worlds(worlds, 16, rng, log_weights=log_weights,
                                    epsilon=cfg.epsilon,
                                    danger_index=0 if tracker.danger() else None)
    picked = [worlds[j] for j in indices]
    rows = []
    for move in legal:
        values = [score_pair(world, move, side, cfg, source, evals['reply'],
                             evals['truth'], rng) for world in picked]
        rows.append((move.uci(), float(np.dot(values, agg))))
    rows.sort(key=lambda r: -r[1])
    print(f'  value table over K={len(picked)} weighted worlds (top 10, * = played):')
    for uci, value in rows[:10]:
        print(f'    {uci:7s} V={value:9.1f}{" *" if uci == actual_uci else ""}')
    if actual_uci not in [u for u, _ in rows[:10]]:
        value = next(v for u, v in rows if u == actual_uci)
        rank = [u for u, _ in rows].index(actual_uci) + 1
        print(f'    ...     {actual_uci} V={value:9.1f} (rank {rank}) *')
    if EXPLAIN:
        _explain(picked, agg, side, cfg, evals, actual_uci)
    print()


EXPLAIN: list = []  # move ucis to break down per world at target plies


def _explain(worlds, agg, side, cfg, evals, actual_uci):
    """Per-world forensics for the EXPLAIN moves: what does each sampled world
    contain, what is the opponent's best reply there, and what does it score?"""
    from referee import fow_moves as moves_of
    from boardeval.evaluator import terminal_score as term
    for uci in EXPLAIN:
        move = chess.Move.from_uci(uci)
        print(f'  -- explain {uci}:')
        for wi, world in enumerate(worlds):
            x2 = world.copy(stack=False)
            if not x2.is_pseudo_legal(move):
                print(f'     w{wi:02d} (agg={agg[wi]:.3f}) move not pseudo-legal')
                continue
            x2.push(move)
            t = term(x2, side)
            if t is not None:
                print(f'     w{wi:02d} (agg={agg[wi]:.3f}) TERMINAL {t:+.0f}')
                continue
            best_v, best_r = None, None
            for reply in moves_of(x2):
                x2.push(reply)
                v = evals['truth'](x2, side)
                x2.pop()
                if best_v is None or v < best_v:
                    best_v, best_r = v, reply.uci()
            f6 = x2.piece_at(chess.F6)
            print(f'     w{wi:02d} (agg={agg[wi]:.3f}) f6={f6.symbol() if f6 else "-"} '
                  f'min reply {best_r} -> {best_v:8.1f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay', type=Path)
    parser.add_argument('--side', required=True, choices=('white', 'black'))
    parser.add_argument('--plies', type=int, nargs='+', required=True)
    parser.add_argument('--budget', type=float, default=6.0)
    parser.add_argument('--method', default='A')
    parser.add_argument('--score-cap', type=int, default=1536)
    parser.add_argument('--belief', default='checkpoints/v1/belief.onnx')
    parser.add_argument('--explain', nargs='*', default=[],
                        help='move ucis to break down per sampled world')
    args = parser.parse_args()
    EXPLAIN.extend(args.explain)
    analyze(args.replay, args.side, set(args.plies), args.budget,
            args.method, args.score_cap, belief=args.belief)


if __name__ == '__main__':
    main()
