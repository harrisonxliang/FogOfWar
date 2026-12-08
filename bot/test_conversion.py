"""Tests for bot/conversion.py (conversion mode: risk appetite by material lead)."""
import time

import chess
import numpy as np
import pytest

from bot.configs import for_method
from bot.conversion import apply_conversion, describe, material_lead

# World 1: white is up a rook (black rook on a8 removed) -> +500 for white.
W_UP_ROOK = chess.Board('1nbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQk - 0 1')
# World 2: white is down a queen (white queen removed) -> -900 for white.
W_DOWN_QUEEN = chess.Board('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1')


def test_material_lead_weighted():
    worlds = [W_UP_ROOK, W_DOWN_QUEEN]
    # softmax([log 3, log 1]) = [0.75, 0.25]
    lw = np.log(np.array([3.0, 1.0]))
    lead = material_lead(worlds, lw, chess.WHITE)
    assert lead == pytest.approx(0.75 * 500 + 0.25 * -900)


def test_material_lead_uniform_when_none():
    worlds = [W_UP_ROOK, W_DOWN_QUEEN]
    lead = material_lead(worlds, None, chess.WHITE)
    assert lead == pytest.approx(0.5 * 500 + 0.5 * -900)


def test_material_lead_sign_flips_with_side():
    worlds = [W_UP_ROOK, W_DOWN_QUEEN]
    lw = np.log(np.array([3.0, 1.0]))
    assert material_lead(worlds, lw, chess.BLACK) == pytest.approx(
        -material_lead(worlds, lw, chess.WHITE))


def test_material_lead_single_and_empty():
    assert material_lead([W_UP_ROOK], None, chess.WHITE) == pytest.approx(500)
    assert material_lead([], None, chess.WHITE) == 0.0
    assert material_lead([chess.Board()], np.zeros(1), chess.WHITE) == 0.0


def test_material_lead_max_worlds_keeps_top_by_weight():
    # 5 worlds; the heavy ones are the "up a rook" boards. Top-2 by weight -> both up a rook.
    worlds = [W_DOWN_QUEEN, W_UP_ROOK, W_DOWN_QUEEN, W_UP_ROOK, W_DOWN_QUEEN]
    lw = np.array([0.0, 5.0, 0.0, 5.0, 0.0])
    assert material_lead(worlds, lw, chess.WHITE, max_worlds=2) == pytest.approx(500)


def test_material_lead_never_raises():
    assert material_lead([None, 'junk'], None, chess.WHITE) == 0.0
    assert material_lead([W_UP_ROOK], np.array([np.nan]), chess.WHITE) == pytest.approx(500)


def test_apply_conversion_off():
    cfg = for_method('A')
    assert cfg.conversion_mode == 0.0
    assert apply_conversion(cfg, 1000.0) is cfg
    assert apply_conversion(cfg, -1000.0) is cfg
    assert describe(1000.0, cfg, apply_conversion(cfg, 1000.0)) == ''


def test_apply_conversion_ahead():
    cfg = for_method('A', conversion_mode=1.0)
    out = apply_conversion(cfg, 412.0)
    assert out is not cfg
    assert out.lam == pytest.approx(cfg.conv_lam)
    assert out.risk_cap == pytest.approx(cfg.conv_risk_cap)
    assert out.capture_risk == pytest.approx(cfg.capture_risk * cfg.conv_crisk)
    # original untouched (frozen dataclass; replace returns a copy)
    assert cfg.lam == 0.2 and cfg.risk_cap == 0.25 and cfg.capture_risk == 0.6
    # other fields carried over
    assert out.method == cfg.method and out.K == cfg.K
    s = describe(412.0, cfg, out)
    assert s == 'conv lead=+412 lam=0.35 rcap=0.15 crisk=1.20'


def test_apply_conversion_behind():
    cfg = for_method('A', conversion_mode=1.0)
    out = apply_conversion(cfg, -300.0)  # boundary inclusive
    assert out.lam == pytest.approx(0.1)
    assert out.risk_cap == pytest.approx(0.35)
    assert out.capture_risk == cfg.capture_risk
    assert describe(-300.0, cfg, out).startswith('conv lead=-300 lam=0.10 rcap=0.35')


def test_apply_conversion_even():
    cfg = for_method('A', conversion_mode=1.0)
    assert apply_conversion(cfg, 299.0) is cfg
    assert apply_conversion(cfg, -299.0) is cfg
    assert apply_conversion(cfg, 0.0) is cfg
    assert describe(0.0, cfg, cfg) == ''


def test_apply_conversion_older_config_object():
    class Old:  # no conv_* fields at all
        conversion_mode = 1.0
        lam = 0.2
        risk_cap = 0.25
        capture_risk = 0.6
    old = Old()
    # dataclasses.replace fails on a non-dataclass -> never raises, returns cfg
    assert apply_conversion(old, 1000.0) is old
    assert apply_conversion(object(), 1000.0) is not None


def test_timing_512_worlds():
    mid = chess.Board('r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N2NP1/PP2PPBP/R2Q1RK1 w - - 0 10')
    worlds = [mid.copy() for _ in range(512)]
    lw = np.random.default_rng(0).normal(size=512)
    material_lead(worlds, lw, chess.WHITE)  # warm
    t0 = time.perf_counter()
    reps = 5
    for _ in range(reps):
        lead = material_lead(worlds, lw, chess.WHITE)
    ms = (time.perf_counter() - t0) * 1000 / reps
    print(f'\nmaterial_lead 512 worlds: {ms:.2f} ms/call (lead={lead:+.0f})')
    # independent cross-check of the bitboard path via piece_map
    vals = {chess.PAWN: 100, chess.KNIGHT: 300, chess.BISHOP: 300,
            chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
    expect = sum(vals[pc.piece_type] * (1 if pc.color == chess.WHITE else -1)
                 for pc in mid.piece_map().values())
    assert lead == pytest.approx(expect)  # identical worlds -> weights cancel
    assert ms < 50  # loose; target is well under 5 ms
