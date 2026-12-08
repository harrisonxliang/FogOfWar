#!/usr/bin/env python3
"""Dec 8 planner changes: two belief temperatures (candidate #4), terminal_value
plumbing (candidate #2) and the decision audit (candidate #12).

    .venv/Scripts/python -m pytest bot/test_planner_dec8.py -q
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess
from referee import FowBoard, fow_moves
from bot.configs import for_method
from bot.planner import format_audit, plan_move

AUDIT_KEYS = {'top', 'pairs', 'deep', 'term_worlds', 'term_mass', 'lw',
              'agglw', 'k', 'm'}


def _cfg(**overrides):
    base = dict(eval_mode='handcrafted', use_cpp_search=False, sf_path='',
                breadth=0.0, widening=((3, 4), (5, None)), deep_topk=2)
    base.update(overrides)
    return for_method('A', **base)


def _worlds():
    """Five white-to-move worlds after 1.e4 with different hidden replies."""
    worlds = []
    for reply in ('e7e5', 'c7c5', 'e7e6', 'd7d5', 'g8f6'):
        board = FowBoard()
        board.push(chess.Move.from_uci('e2e4'))
        board.push(chess.Move.from_uci(reply))
        worlds.append(board)
    legal = [mv for mv in fow_moves(worlds[0])
             if all(w.is_pseudo_legal(mv) for w in worlds)]
    return worlds, legal


def _run(seed=3, budget=20.0, **kw):
    worlds, legal = _worlds()
    cfg = kw.pop('cfg', None) or _cfg()
    return plan_move(worlds, legal, chess.WHITE, cfg, budget,
                     np.random.default_rng(seed), **kw)


LOGW = np.array([0.0, -0.5, -1.0, -2.0, -3.0])


def test_agg_none_is_bit_identical():
    uci_a, diag_a = _run(log_weights=LOGW)
    uci_b, diag_b = _run(log_weights=LOGW, agg_log_weights=None)
    assert uci_a == uci_b
    assert diag_a['rounds'] == diag_b['rounds']
    assert diag_a['completed_rounds'] >= 2
    # Same scores in both temperatures -> same aggregation weights -> same move.
    uci_c, diag_c = _run(log_weights=LOGW, agg_log_weights=LOGW.copy())
    assert uci_c == uci_a and diag_c['rounds'] == diag_a['rounds']
    assert diag_c['audit']['agglw'] == 1 and diag_a['audit']['agglw'] == 0


def test_agg_log_weights_runs_and_is_legal():
    worlds, legal = _worlds()
    uci, diag = _run(log_weights=LOGW, agg_log_weights=LOGW / 3.0)
    assert uci in {mv.uci() for mv in legal}
    assert diag['completed_rounds'] >= 1
    assert diag['audit']['lw'] == 1 and diag['audit']['agglw'] == 1


def test_audit_keys_and_format():
    uci, diag = _run(log_weights=LOGW)
    audit = diag['audit']
    assert AUDIT_KEYS <= set(audit), audit
    assert audit['top'] and audit['top'][0][0] == uci
    assert all(isinstance(score, int) for _, score in audit['top'])
    assert audit['pairs'] > 0 and audit['k'] > 0 and audit['m'] >= len(audit['top'])
    assert audit['deep'] >= 1
    assert 0 <= audit['term_mass'] <= 1.0
    line = format_audit(diag)
    assert line and line.startswith('top=') and ' pairs=' in line
    assert f'lw=1 agglw=0' in line
    # Fallback-only turn (zero budget) still audits without raising.
    _, diag0 = _run(budget=0.0)
    assert diag0['audit']['k'] == 0 and diag0['audit']['top'] == []
    assert format_audit(diag0)


def test_audit_off():
    uci, diag = _run(cfg=_cfg(audit=0.0))
    assert 'audit' not in diag
    assert format_audit(diag) == ''
    assert format_audit({}) == '' and format_audit(None) == ''


def test_terminal_value_knob_accepted():
    # Plumbing only: the knob must reach decide without raising (0 = off).
    uci, diag = _run(cfg=_cfg(terminal_value=1500.0), log_weights=LOGW)
    worlds, legal = _worlds()
    assert uci in {mv.uci() for mv in legal}
