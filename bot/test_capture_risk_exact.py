"""Tests for the exact belief-based recapture risk (bot/capture_risk.py,
CANDIDATES.md #1): exact_recapture_penalties and the risk_penalties dispatcher."""
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import chess
import numpy as np
from bot.capture_risk import (exact_recapture_penalties, risk_penalties, capture_risk_penalties,
                              REGAIN)

QXD5 = chess.Move(chess.D1, chess.D5)


def _world(extra: dict) -> chess.Board:
    """White Qd1 Ke1 vs black pd5 + `extra` {square: symbol}; white to move."""
    b = chess.Board(None)
    b.set_piece_at(chess.D1, chess.Piece.from_symbol('Q'))
    b.set_piece_at(chess.E1, chess.Piece.from_symbol('K'))
    b.set_piece_at(chess.D5, chess.Piece.from_symbol('p'))
    for sq, sym in extra.items():
        b.set_piece_at(sq, chess.Piece.from_symbol(sym))
    b.turn = chess.WHITE
    return b


def _obs(visible: dict = None) -> str:
    """Our fog view: own pieces, the d-file up to the pawn on d5, rest unseen."""
    obs = ['?'] * 64
    obs[chess.D1] = 'Q'
    obs[chess.E1] = 'K'
    for sq in (chess.D2, chess.D3, chess.D4):
        obs[sq] = '-'
    obs[chess.D5] = 'p'
    for sq, sym in (visible or {}).items():
        obs[sq] = sym
    return ''.join(obs)


def _cfg(mode, scale=1.0, worlds=512, queen_risk=1.0):
    return SimpleNamespace(capture_risk=scale, capture_risk_mode=mode, crisk_worlds=worlds,
                           queen_risk=queen_risk)


def test_half_the_worlds_hide_a_knight():
    # world 1: hidden black knight on f6 attacks d5; world 2: the knight sits on h8 (no attack)
    worlds = [_world({chess.F6: 'n', chess.A8: 'k'}), _world({chess.H8: 'n', chess.A8: 'k'})]
    legal = [QXD5, chess.Move(chess.E1, chess.E2)]
    for scale in (1.0, 0.6):
        pen = exact_recapture_penalties(_obs(), chess.WHITE, legal, worlds, None, scale)
        assert set(pen) == {QXD5}, pen
        assert abs(pen[QXD5] - 0.5 * 900 * (1 - REGAIN) * scale) < 1e-6, pen


def test_visible_attacker_contributes_nothing():
    # the knight on f6 is VISIBLE in obs: the search prices that recapture itself -> no penalty
    worlds = [_world({chess.F6: 'n', chess.A8: 'k'})]
    obs = _obs({chess.F6: 'n'})
    pen = exact_recapture_penalties(obs, chess.WHITE, [QXD5], worlds, None, 1.0)
    assert pen == {}, pen
    # same world, the knight hidden -> full mass
    pen = exact_recapture_penalties(_obs(), chess.WHITE, [QXD5], worlds, None, 1.0)
    assert abs(pen[QXD5] - 900 * (1 - REGAIN)) < 1e-6, pen


def test_hidden_king_counts_as_attacker():
    worlds = [_world({chess.E6: 'k'})]      # black king adjacent to d5, unseen
    pen = exact_recapture_penalties(_obs(), chess.WHITE, [QXD5], worlds, None, 1.0)
    assert abs(pen[QXD5] - 900 * (1 - REGAIN)) < 1e-6, pen
    # a king two squares away does not
    pen = exact_recapture_penalties(_obs(), chess.WHITE, [QXD5], [_world({chess.F7: 'k'})], None, 1.0)
    assert pen == {}, pen


def test_log_weights_follow_the_heavy_world():
    attack, quiet = _world({chess.F6: 'n', chess.A8: 'k'}), _world({chess.H8: 'n', chess.A8: 'k'})
    full = 900 * (1 - REGAIN)
    pen = exact_recapture_penalties(_obs(), chess.WHITE, [QXD5], [attack, quiet], np.array([0.0, -10.0]), 1.0)
    assert full * 0.999 < pen[QXD5] <= full, pen
    pen = exact_recapture_penalties(_obs(), chess.WHITE, [QXD5], [attack, quiet], np.array([-10.0, 0.0]), 1.0)
    assert pen == {}, pen                   # ~0.03 cp: below the 1 cp floor
    # max_worlds=1 keeps only the heaviest world
    pen = exact_recapture_penalties(_obs(), chess.WHITE, [QXD5], [quiet, attack], np.array([-1.0, 0.0]), 1.0,
                                    max_worlds=1)
    assert abs(pen[QXD5] - full) < 1e-6, pen


def test_quiet_queen_and_promotion_classes():
    # quiet queen landing on d4 attacked by a hidden knight on e6 in 1 of 2 worlds; queen_risk scales it
    worlds = [_world({chess.E6: 'n', chess.A8: 'k'}), _world({chess.H8: 'n', chess.A8: 'k'})]
    qd4 = chess.Move(chess.D1, chess.D4)
    pen = exact_recapture_penalties(_obs(), chess.WHITE, [qd4], worlds, None, 1.0)
    assert abs(pen[qd4] - 0.5 * 900 * (1 - REGAIN)) < 1e-6, pen
    pen = exact_recapture_penalties(_obs(), chess.WHITE, [qd4], worlds, None, 1.0, queen_risk=0.5)
    assert abs(pen[qd4] - 0.25 * 900 * (1 - REGAIN)) < 1e-6, pen
    assert exact_recapture_penalties(_obs(), chess.WHITE, [qd4], worlds, None, 1.0, queen_risk=0.0) == {}
    # promotion a7a8=Q with a hidden black rook on h8 (attacks a8 along the empty rank) in one world
    def promo_world(rook_sq):
        b = chess.Board(None)
        b.set_piece_at(chess.A7, chess.Piece.from_symbol('P'))
        b.set_piece_at(chess.E1, chess.Piece.from_symbol('K'))
        b.set_piece_at(chess.E3, chess.Piece.from_symbol('k'))
        b.set_piece_at(rook_sq, chess.Piece.from_symbol('r'))
        b.turn = chess.WHITE
        return b
    obs = ['?'] * 64
    obs[chess.A7] = 'P'; obs[chess.E1] = 'K'; obs[chess.A8] = '-'
    obs = ''.join(obs)
    promo = chess.Move(chess.A7, chess.A8, promotion=chess.QUEEN)
    pen = exact_recapture_penalties(obs, chess.WHITE, [promo], [promo_world(chess.H8), promo_world(chess.H1)],
                                    None, 1.0)
    assert abs(pen[promo] - 0.5 * 900 * (1 - REGAIN)) < 1e-6, pen


def test_mix_mode_is_the_average():
    worlds = [_world({chess.F6: 'n', chess.A8: 'k'}), _world({chess.H8: 'n', chess.A8: 'k'})]
    legal = [QXD5, chess.Move(chess.D1, chess.D4), chess.Move(chess.E1, chess.E2)]
    table = risk_penalties(_obs(), chess.WHITE, legal, worlds, None, _cfg('table'))
    exact = risk_penalties(_obs(), chess.WHITE, legal, worlds, None, _cfg('exact'))
    mix = risk_penalties(_obs(), chess.WHITE, legal, worlds, None, _cfg('mix'))
    assert table == capture_risk_penalties(_obs(), chess.WHITE, legal, worlds, 1.0)
    assert exact == exact_recapture_penalties(_obs(), chess.WHITE, legal, worlds, None, 1.0)
    assert QXD5 in table and QXD5 in exact and table[QXD5] != exact[QXD5]
    for mv in set(table) | set(exact):
        want = 0.5 * table.get(mv, 0.0) + 0.5 * exact.get(mv, 0.0)
        if want >= 1.0:
            assert abs(mix[mv] - want) < 1e-9, (mv, mix.get(mv), want)
        else:
            assert mv not in mix
    assert set(mix) <= set(table) | set(exact)


def test_dispatcher_never_raises():
    assert risk_penalties(None, True, [1, 2], 'worlds', 'x', _cfg('exact')) == {}
    assert risk_penalties('?' * 64, True, [chess.Move(chess.D1, chess.D5)], [None], None, _cfg('exact')) == {}
    assert risk_penalties(_obs(), True, [QXD5], [_world({chess.F6: 'n'})], 'bad', _cfg('mix')) == {}
    assert risk_penalties(_obs(), True, [QXD5], [_world({chess.F6: 'n'})], None, object()) == {}
    assert risk_penalties(_obs(), True, [QXD5], [_world({chess.F6: 'n'})], None, _cfg('exact', scale=0.0)) == {}
    # unknown mode falls back to the table
    worlds = [_world({chess.F6: 'n', chess.A8: 'k'})]
    assert (risk_penalties(_obs(), True, [QXD5], worlds, None, _cfg('bogus'))
            == capture_risk_penalties(_obs(), True, [QXD5], worlds, 1.0))


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok:', name)
