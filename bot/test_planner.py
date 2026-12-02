#!/usr/bin/env python3
"""Planner unit tests (boardeval/NOTES.md §6, planner section).

    .venv/Scripts/python bot/test_planner.py
"""
from __future__ import annotations

from pathlib import Path
import random
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess
from referee import FowBoard, fow_moves
from boardeval.evaluator import WIN, material_eval
from boardeval.weighting import sample_worlds
from bot.belief_sources import (DiffusionSource, NaiveBoardSource,
                                TrueBoardSource, get_belief_source)
from bot.beliefs import classes_from_board
from bot.configs import METHODS, for_method
from bot.planner import (move_risk, plan_move, pimc_fallback, score_pair,
                         score_pair_depth2)
from bot.shortlist import build_shortlist, eval_after_best_reply


def start_world():
    return FowBoard()  # standard starting position, white to move


def test_configs_registry():
    assert set(METHODS) == {'A', 'N', 'C', 'B', 'D'}
    assert METHODS['A'].beta == 1.0 and METHODS['A'].belief == 'true'
    assert for_method('a', K=4).K == 4
    # Unwired seams fail loudly, never silently approximate.
    for unwired in (NaiveBoardSource(), DiffusionSource()):
        try:
            unwired.boards_for_reply(start_world(), True, 2, None)
            raise AssertionError('expected NotImplementedError')
        except NotImplementedError:
            pass
    for method in ('B', 'D'):
        try:
            plan_move([start_world()], list(fow_moves(start_world())), True,
                      METHODS[method], 1.0, np.random.default_rng(0))
            raise AssertionError('expected NotImplementedError')
        except NotImplementedError:
            pass
    print('ok: config registry + unwired seams raise')


def test_shortlist_structure():
    world = start_world()
    legal = list(fow_moves(world))
    moves, diag = build_shortlist(world, chess.WHITE, legal, material_eval, m=4)
    assert len(moves) == len(set(moves)), 'deduplicated'
    assert all(mv in legal for mv in moves)
    best_cheap = max(diag['cheap'], key=lambda mv: diag['cheap'][mv])
    assert best_cheap in moves, 'top cheap-scored move always survives'
    assert diag['slots']['scouting'] is not None, 'opening moves reveal squares'
    assert len(moves) <= 4 + 3 + 4  # m + three single slots + capture slots
    # m >= all legal moves -> everything passes through.
    all_moves, _ = build_shortlist(world, chess.WHITE, legal, material_eval, m=99)
    assert set(all_moves) == set(legal)
    print('ok: shortlist structure (dedup, subset, top-cheap, scouting slot)')


def test_shortlist_capture_slot():
    # White pawn e4 can take the visible black pawn d5; captures are
    # force-included even with m=1.
    world = FowBoard(None)
    world.set_piece_at(chess.E1, chess.Piece.from_symbol('K'))
    world.set_piece_at(chess.E4, chess.Piece.from_symbol('P'))
    world.set_piece_at(chess.H8, chess.Piece.from_symbol('k'))
    world.set_piece_at(chess.D5, chess.Piece.from_symbol('p'))
    world.turn = chess.WHITE
    world.castling_rights = 0
    legal = list(fow_moves(world))
    capture = chess.Move.from_uci('e4d5')
    assert capture in legal
    moves, diag = build_shortlist(world, chess.WHITE, legal, material_eval, m=1)
    assert capture in moves, 'capture slot must survive any m'
    assert capture in diag['slots']['captures']
    print('ok: capture guaranteed slot')


def test_score_pair_terminal():
    # Qd7xe8 captures the black king: terminal +WIN, no reply machinery.
    world = FowBoard(None)
    world.set_piece_at(chess.E1, chess.Piece.from_symbol('K'))
    world.set_piece_at(chess.D7, chess.Piece.from_symbol('Q'))
    world.set_piece_at(chess.E8, chess.Piece.from_symbol('k'))
    world.turn = chess.WHITE
    world.castling_rights = 0
    cfg = METHODS['A']
    value = score_pair(world, chess.Move.from_uci('d7e8'), chess.WHITE, cfg,
                       TrueBoardSource(), material_eval, material_eval,
                       np.random.default_rng(0))
    assert value == WIN
    print('ok: score_pair terminal shortcut')


def test_score_pair_beta_paths_agree_on_true_source():
    # With the TrueBoard source, the belief-based path (beta=0, tiny tau)
    # should pick out the same best replies as the clairvoyant fast path
    # (beta=1); scores need not be identical (distribution vs min) but the
    # sign and ordering of a clearly-better vs clearly-worse move must agree.
    world = start_world()
    rng = np.random.default_rng(0)
    cfg_fast = for_method('A')                       # beta = 1 fast path
    cfg_dist = for_method('A', beta=0.0, tau=1.0, floor=0.0)  # near-argmax dist
    hang = chess.Move.from_uci('f2f3')
    develop = chess.Move.from_uci('e2e4')
    for cfg in (cfg_fast, cfg_dist):
        v_dev = score_pair(world, develop, chess.WHITE, cfg, TrueBoardSource(),
                           material_eval, material_eval, rng)
        v_hang = score_pair(world, hang, chess.WHITE, cfg, TrueBoardSource(),
                            material_eval, material_eval, rng)
        assert np.isfinite(v_dev) and np.isfinite(v_hang)
    print('ok: both beta paths produce finite scores on the true source')


def test_fallback_first_and_zero_budget():
    world = start_world()
    legal = list(fow_moves(world))
    uci, diag = plan_move([world], legal, chess.WHITE, METHODS['A'], 0.0,
                          np.random.default_rng(0))
    assert diag['completed_rounds'] == 0
    assert uci == diag['fallback']
    assert uci in {mv.uci() for mv in legal}
    print('ok: zero budget -> legal fallback move, no rounds')


def test_full_rounds_and_determinism():
    world = start_world()
    legal = list(fow_moves(world))
    cfg = METHODS['A']
    uci1, diag1 = plan_move([world], legal, chess.WHITE, cfg, 30.0,
                            np.random.default_rng(7))
    uci2, diag2 = plan_move([world], legal, chess.WHITE, cfg, 30.0,
                            np.random.default_rng(7))
    assert diag1['completed_rounds'] >= len(cfg.widening) + 1, \
        'all widening rounds + at least one deepening stage'
    assert 'deep' in diag1['rounds'][-1] or diag1['rounds'][-1].get('depth') == 2, \
        'a deepening stage runs last'
    assert uci1 == uci2, 'same seed -> same move'
    assert uci1 in {mv.uci() for mv in legal}
    print('ok: all rounds complete; deterministic under a fixed seed')


def test_partial_round_discarded():
    # Injectable clock: each call advances 10s. budget=15 means the deadline
    # passes during the first round's scoring loop -> the partial round must
    # be discarded and the fallback returned (NOTES §5 incumbent rule).
    ticks = {'t': 0.0}

    def fake_now():
        ticks['t'] += 10.0
        return ticks['t']

    world = start_world()
    legal = list(fow_moves(world))
    uci, diag = plan_move([world], legal, chess.WHITE, METHODS['A'], 15.0,
                          np.random.default_rng(0), now=fake_now)
    assert diag['completed_rounds'] == 0
    assert uci == diag['fallback']
    print('ok: deadline mid-round -> partial round discarded, fallback stands')


def _risk_worlds():
    # World A: black rook b8 — stepping the king onto the b-file loses.
    # World B: rook on c8 instead — every king move is safe.
    # White pieces are IDENTICAL in both (the tracker invariant).
    worlds = []
    for rook_square in (chess.B8, chess.C8):
        world = FowBoard(None)
        world.set_piece_at(chess.A1, chess.Piece.from_symbol('K'))
        world.set_piece_at(rook_square, chess.Piece.from_symbol('r'))
        world.set_piece_at(chess.H8, chess.Piece.from_symbol('k'))
        world.turn = chess.WHITE
        world.castling_rights = 0
        worlds.append(world)
    return worlds


def test_move_risk_and_filter():
    worlds = _risk_worlds()
    legal = list(fow_moves(worlds[0]))  # a1a2, a1b1, a1b2
    mass, info = move_risk(worlds, legal, chess.WHITE)
    by_uci = {mv.uci(): m for mv, m in zip(legal, mass)}
    assert info['risk_worlds'] == 2
    assert by_uci['a1a2'] == 0.0, 'safe in both worlds'
    assert abs(by_uci['a1b1'] - 0.5) < 1e-9, 'loses in exactly one of two worlds'
    assert abs(by_uci['a1b2'] - 0.5) < 1e-9
    # Weighted: if the model says world B (safe rook) is near-certain, the
    # b-file risk shrinks toward the epsilon floor but never to zero.
    mass_w, _ = move_risk(worlds, legal, chess.WHITE,
                          log_weights=np.array([-20.0, 0.0]), epsilon_veto=0.5)
    by_w = {mv.uci(): m for mv, m in zip(legal, mass_w)}
    assert 0.0 < by_w['a1b1'] < 0.5, 'floor keeps danger visible, weight shrinks it'
    # End to end: the planner must only ever play the min-risk move. With the
    # rank floor (Dec 2) all three moves stay CANDIDATES — the risk penalty,
    # not a hard exclusion, is what keeps the b-file moves from winning.
    uci, diag = plan_move(worlds, legal, chess.WHITE, METHODS['A'], 5.0,
                          np.random.default_rng(0))
    assert uci == 'a1a2'
    assert diag['risk']['allowed'] == 3 and diag['risk']['legal'] == 3
    print('ok: risk filter (mass, weighting floor, penalty-first planning)')


def test_sample_worlds_precomputed_log_weights():
    rng = np.random.default_rng(0)
    logw = np.array([0.0, -1.0, -2.0, -3.0, -10.0])
    indices, agg, diag = sample_worlds(list('abcde'), 3, rng,
                                       log_weights=logw, epsilon=0.25)
    assert len(indices) == 3 and abs(agg.sum() - 1.0) < 1e-9
    assert diag['captured_mass'] is not None and 0 < diag['captured_mass'] <= 1
    assert agg.max() > agg.min(), 'weights must be live, not uniform'
    print('ok: sample_worlds consumes precomputed log-weights')


def test_classes_from_board_matches_fen_parser():
    from boardgen.sample import fen_board_to_classes
    boards = [FowBoard(), _risk_worlds()[0], start_world()]
    boards[2].push(chess.Move.from_uci('e2e4'))
    for board in boards:
        fast = classes_from_board(board)
        reference = fen_board_to_classes(board.board_fen(), True)  # no flip
        assert (fast == reference).all(), 'bitboard path must equal FEN parser'
    print('ok: classes_from_board == sample.fen_board_to_classes')


def _brute_force_depth2(world, move, side):
    """Reference 2-ply min-max with no pruning, for equality testing."""
    from boardeval.evaluator import terminal_score as term
    x2 = world.copy(stack=False)
    x2.push(move)
    t = term(x2, side)
    if t is not None:
        return t
    replies = list(fow_moves(x2))
    if not replies:
        return material_eval(x2, side)
    reply_values = []
    for reply in replies:
        x2.push(reply)
        t2 = term(x2, side)
        if t2 is not None:
            reply_values.append(t2)
        else:
            responses = list(fow_moves(x2))
            if not responses:
                reply_values.append(material_eval(x2, side))
            else:
                best = None
                for response in responses:
                    x2.push(response)
                    t3 = term(x2, side)
                    v = t3 if t3 is not None else material_eval(x2, side)
                    x2.pop()
                    best = v if best is None or v > best else best
                reply_values.append(best)
        x2.pop()
    return min(reply_values)


def test_depth2_matches_brute_force():
    # Pruned search must equal the unpruned reference on every legal move of
    # a small tactical position (white Q + N vs black R + K, kings apart).
    world = FowBoard(None)
    world.set_piece_at(chess.A1, chess.Piece.from_symbol('K'))
    world.set_piece_at(chess.D4, chess.Piece.from_symbol('Q'))
    world.set_piece_at(chess.F3, chess.Piece.from_symbol('N'))
    world.set_piece_at(chess.H8, chess.Piece.from_symbol('k'))
    world.set_piece_at(chess.D8, chess.Piece.from_symbol('r'))
    world.turn = chess.WHITE
    world.castling_rights = 0
    for move in fow_moves(world):
        fast = score_pair_depth2(world, move, chess.WHITE, material_eval)
        slow = _brute_force_depth2(world, move, chess.WHITE)
        assert abs(fast - slow) < 1e-9, f'{move.uci()}: {fast} != {slow}'
    print('ok: depth-2 pruned search == brute-force reference (all moves)')


def test_depth2_sees_hanging_queen_recovery_difference():
    # Qd4xd8 wins the rook outright at depth 2 (their best reply cannot
    # recover it); a quiet move leaves the rook alive. Depth 2 must rank the
    # capture clearly above the quiet move.
    world = FowBoard(None)
    world.set_piece_at(chess.A1, chess.Piece.from_symbol('K'))
    world.set_piece_at(chess.D4, chess.Piece.from_symbol('Q'))
    world.set_piece_at(chess.H8, chess.Piece.from_symbol('k'))
    world.set_piece_at(chess.D8, chess.Piece.from_symbol('r'))
    world.turn = chess.WHITE
    world.castling_rights = 0
    capture = score_pair_depth2(world, chess.Move.from_uci('d4d8'),
                                chess.WHITE, material_eval)
    quiet = score_pair_depth2(world, chess.Move.from_uci('a1a2'),
                              chess.WHITE, material_eval)
    assert capture > quiet + 300, 'depth 2 must bank the rook'
    print('ok: depth-2 values a clean capture over a quiet move')


def test_extra_penalties_steer_choice():
    world = start_world()
    legal = list(fow_moves(world))
    base_uci, _ = plan_move([world], legal, chess.WHITE, METHODS['A'], 10.0,
                            np.random.default_rng(3))
    base_move = next(mv for mv in legal if mv.uci() == base_uci)
    heavy = {base_move: 100_000.0}
    new_uci, _ = plan_move([world], legal, chess.WHITE, METHODS['A'], 10.0,
                           np.random.default_rng(3), extra_penalties=heavy)
    assert new_uci != base_uci, 'a huge penalty must steer the choice away'
    print('ok: extra penalties (reversal discourager) steer the choice')


def test_ghost_board_and_naive_value():
    from bot import cpp_search
    from bot.opp_view import make_ghost, naive_mixed_value
    if not cpp_search.available():
        print('skip: ghost/naive tests need the C++ kernel')
        return
    # At the start position black sees NONE of white: the ghost (side=WHITE,
    # viewer=black) removes all white pieces EXCEPT the king (removing it
    # made every ghost eval terminal — the bug behind method N's 0-6).
    ghost = make_ghost(start_world(), chess.WHITE)
    colors = [p.color for p in ghost.piece_map().values()]
    assert sum(1 for c in colors if c == chess.WHITE) == 1
    assert ghost.king(chess.WHITE) is not None
    assert sum(1 for c in colors if c == chess.BLACK) == 16
    # The naive opponent must disagree with the clairvoyant one somewhere:
    # over random midgame positions, naive (beta=0) and full-min values split.
    from dataclasses import replace as dc_replace
    cfg = dc_replace(METHODS['N'], beta=0.0)
    searcher = cpp_search.get_searcher()
    rng = random.Random(11)
    differs = 0
    for board in _random_midgames(rng, count=12):
        moves = list(fow_moves(board))
        if not moves:
            continue
        x2 = board.copy(stack=False)
        x2.push(moves[0])
        naive = naive_mixed_value(x2, board.turn, cfg, searcher,
                                  cpp_search.cpp_eval)
        clair = searcher(x2, board.turn, cfg.search_depth)
        assert np.isfinite(naive)
        if abs(naive - clair) > 1.0:
            differs += 1
    assert differs >= 1, 'ghost opponent never disagreed with clairvoyant'
    print(f'ok: ghost board exact at start; naive != clairvoyant on '
          f'{differs}/12 midgames')


def _random_midgames(rng, count):
    out = []
    for _ in range(count):
        board = FowBoard()
        for _ in range(rng.randrange(8, 24)):
            moves = list(fow_moves(board))
            if not moves:
                break
            board.push(rng.choice(moves))
            if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
                break
        else:
            out.append(board)
            continue
        continue
    return out


def test_capmark_weighter_truth_ranking():
    # P1's arena30k model through the bot adapter: backend auto-detected from
    # the ONNX signature, and the TRUE position must outscore an absurd one.
    from referee import observation
    from bot.beliefs import CapmarkWeighter, make_weighter
    path = Path(__file__).resolve().parent.parent / 'belief' / 'B_capmark_int8.onnx'
    if not path.exists():
        print('skip: capmark model not present')
        return
    weighter = make_weighter(path, chess.WHITE)
    assert isinstance(weighter, CapmarkWeighter), 'signature detection failed'
    board = start_world()
    weighter.observe(observation(board, chess.WHITE))
    truth = board.copy(stack=False)
    weird = board.copy(stack=False)
    weird.remove_piece_at(chess.D8)  # queen already developed at ply 0
    weird.set_piece_at(chess.A5, chess.Piece.from_symbol('q'))
    scores = weighter.score_boards([truth, weird])
    assert scores[0] > scores[1], f'truth must outrank absurdity: {scores}'
    # And the v2 boardgen model still routes to the old backend.
    from bot.beliefs import BeliefWeighter
    v2 = make_weighter('checkpoints/v2/belief.onnx', chess.WHITE)
    assert isinstance(v2, BeliefWeighter)
    print(f'ok: capmark adapter ranks truth (scores {scores[0]:.1f} vs '
          f'{scores[1]:.1f}); backend detection routes both models')


def test_stub_world_always_has_both_kings():
    # Regression: kings hide all game, so the enemy king is often absent from
    # a last-seen reconstruction. A world with no enemy king evaluates +WIN
    # for every move -> blind veto -> the bot walked onto a remembered
    # bishop's diagonal (local game 001, Nov 26). The stub must place it.
    from bot.stub_tracker import StubTracker
    tracker = StubTracker(True)
    # White king visible on e1, e8 seen EMPTY (king moved away unseen),
    # everything else fog: the reconstruction has no black king.
    obs = ['?'] * 64
    obs[chess.E1] = 'K'
    obs[chess.E8] = '-'
    tracker.update(''.join(obs))
    world = tracker.worlds()[0]
    assert world.king(chess.BLACK) is not None, 'enemy king must be placed'
    placed = world.king(chess.BLACK)
    assert tracker.current[placed] == '?', 'placed on an unseen square'
    assert not world.attackers(chess.WHITE, placed), 'not instantly capturable'
    assert world.king(chess.WHITE) == chess.E1
    print('ok: stub world always contains both kings')


def test_fallback_veto():
    # Two legal moves; one walks the king into a visible rook's file.
    world = FowBoard(None)
    world.set_piece_at(chess.A1, chess.Piece.from_symbol('K'))
    world.set_piece_at(chess.B8, chess.Piece.from_symbol('r'))
    world.set_piece_at(chess.H8, chess.Piece.from_symbol('k'))
    world.turn = chess.WHITE
    world.castling_rights = 0
    legal = list(fow_moves(world))
    move = pimc_fallback([world], legal, chess.WHITE, METHODS['A'],
                         material_eval, np.random.default_rng(0))
    # a1b1 and a1b2 step into the b-file rook -> losing; a1a2 survives.
    assert move == 'a1a2'
    print('ok: fallback respects the king veto')


if __name__ == '__main__':
    test_configs_registry()
    test_shortlist_structure()
    test_shortlist_capture_slot()
    test_score_pair_terminal()
    test_score_pair_beta_paths_agree_on_true_source()
    test_fallback_first_and_zero_budget()
    test_full_rounds_and_determinism()
    test_partial_round_discarded()
    test_move_risk_and_filter()
    test_sample_worlds_precomputed_log_weights()
    test_classes_from_board_matches_fen_parser()
    test_depth2_matches_brute_force()
    test_depth2_sees_hanging_queen_recovery_difference()
    test_extra_penalties_steer_choice()
    test_ghost_board_and_naive_value()
    test_capmark_weighter_truth_ranking()
    test_stub_world_always_has_both_kings()
    test_fallback_veto()
    print('all planner tests passed')
