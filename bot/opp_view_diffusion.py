"""Method C's opponent model, diffusion edition — the project thesis made live.

For a hypothetical world x2 (a full board we're considering moving into), the
OPPONENT sees only observation(x2, them). We hand that single observation to
P1's masked-diffusion belief model (belief/), which SAMPLES J plausible full
boards the opponent might believe in, and we score the opponent's best reply
on each sampled board. V(x2) mixes that belief-aware reply value with the
clairvoyant min (beta), so we neither assume the opponent is omniscient
(method A's flaw: the bot can't attack through fog) nor blind.

This differs from bot/opp_view.py's ghost (true board minus unseen pieces):
here the opponent HALLUCINATES hidden squares from a learned prior, the way a
real diffusion-belief opponent does — so our fog raids work against a model
that actually guesses wrong the way arena opponents do.

A single ViewTracker is incremental (needs full history); for an arbitrary x2
we build a history-free ViewFeatures from the one observation (last = cur,
age 0 on visible / 'never' on hidden, inventory counted from what's visible +
the opponent's full starting set for hidden pieces). Less precise than a
tracked view, but a sound one-shot belief and exactly the diffusion signal we
want. Fail-open: any error -> clairvoyant reply (method A behaviour).
"""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from referee import fow_moves, observation


_SAMPLER = None
_SAMPLER_TRIED = False


def _get_sampler(onnx_path):
    global _SAMPLER, _SAMPLER_TRIED
    if _SAMPLER_TRIED:
        return _SAMPLER
    _SAMPLER_TRIED = True
    try:
        from belief.sampler import DiffusionBelief
        _SAMPLER = DiffusionBelief(str(onnx_path), threads=2)
        _SAMPLER.warmup(batch=8, T=1)
    except Exception as error:   # model missing / wrong signature / import
        print(f'[bot] diffusion opp model unavailable ({error}); method C -> A',
              file=sys.stderr, flush=True)
        _SAMPLER = None
    return _SAMPLER


def _one_shot_view(board, viewer_is_white, ply):
    """A history-free ViewFeatures for `viewer` looking at `board`."""
    from belief.features import (ViewFeatures, canonical_cur, inv_slot,
                                 CUR_TO_LAST, UNSEEN, OWN0, ENEMY0)
    import numpy as np
    obs = observation(board, viewer_is_white)
    cur = canonical_cur(obs, viewer_is_white)
    visible = cur != UNSEEN
    # `last` uses its own 9-value alphabet via CUR_TO_LAST (NOT cur's 14-value
    # one) — copying cur raw indexed the model's `last` embedding out of bounds.
    # Mirror ViewTracker.observe: last[visible] = CUR_TO_LAST[cur]; else 0.
    last = np.zeros(64, dtype=np.uint8)
    last[visible] = CUR_TO_LAST[cur[visible]]
    age = np.where(visible, 0, 5).astype(np.uint8)   # 0 = seen now, 5 = never
    # Inventory = own pieces we can see. (Hidden-own is impossible: a viewer
    # always sees all of its own pieces, so this is exact for own inv.)
    inv = np.zeros(7, dtype=np.uint8)
    own = np.flatnonzero((cur >= OWN0) & (cur < ENEMY0))
    for s in own:
        inv[inv_slot(int(cur[s]) - OWN0 + 1, int(s))] += 1
    # The model's `ply` feature is the 8-move BUCKET (min(t//8, 31)), not the
    # raw ply — passing raw ply indexed its embedding out of bounds.
    ply_bucket = min(int(ply) // 8, 31)
    return ViewFeatures(cur=cur, last=last, age=age, inv=inv, ply=ply_bucket,
                        to_move=1, viewer_is_white=bool(viewer_is_white),
                        obs=obs, t=int(ply))


def diffusion_opp_value(x2, side, cfg, searcher, onnx_path, rng, ply):
    """V(x2) for method C. searcher(board, side, depth) -> clairvoyant value.

    beta * clairvoyant_min + (1-beta) * belief_reply, where belief_reply is the
    opponent's best true-continuation over replies they would consider on their
    diffusion-sampled belief boards."""
    v_min = searcher(x2, side, cfg.search_depth)
    if cfg.beta >= 1.0:
        return v_min
    sampler = _get_sampler(onnx_path)
    replies = list(fow_moves(x2))
    if sampler is None or not replies:
        return v_min
    try:
        view = _one_shot_view(x2, not side, ply)
        boards = sampler.sample([view], cfg.J, cfg.T, rng)[0]  # J believed FENs
    except Exception as error:
        print(f'[bot] diffusion sample failed ({error}); method C -> A',
              file=sys.stderr, flush=True)
        return v_min
    # Rank the opponent's true-legal replies by how good they look AVERAGED
    # over their sampled belief boards (what a belief-driven opponent prefers),
    # then take the true continuation over their top-3.
    import chess
    scores = np.zeros(len(replies))
    counted = 0
    for fen_board in boards:
        try:
            believed = chess.Board(None)
            believed.set_board_fen(fen_board.replace('?', '1'))
        except Exception:
            continue
        believed.turn = (not side)
        counted += 1
        for i, reply in enumerate(replies):
            if believed.is_pseudo_legal(reply):
                believed.push(reply)
                scores[i] += _cheap(believed, not side)
                believed.pop()
    if counted == 0:
        return v_min
    order = np.argsort(-scores)[:3]
    v_belief = None
    for i in order:
        x3 = x2.copy(stack=False)
        x3.push(replies[int(i)])
        value = searcher(x3, side, max(1, cfg.search_depth - 1))
        if v_belief is None or value < v_belief:
            v_belief = value
    return cfg.beta * v_min + (1.0 - cfg.beta) * v_belief


def _cheap(board, side):
    from boardeval.evaluator import material_eval
    return material_eval(board, side, fog=False)
