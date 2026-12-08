"""Observation-keyed opening book (CANDIDATES #7, lane C1).

Key = (k, observation): k is the 1-based ply number of the move about to be
played (white's first move k=1, black's first move k=2; in general
k = plies_played + 1), observation is our exact 64-char view BEFORE the move
(a1 = index 0, file-major within each rank, '?' unseen, '-' empty, FEN piece
letters; uppercase = white) -- the same string the referee sends and the
replay frames store in frames[k-1]['white'|'black'].

Table: belief/opening_book.json, built by belief/build_opening_book.py.
Fail-open everywhere: a missing/corrupt table or any exception -> None, and
the caller falls back to the planner.
"""
from __future__ import annotations

import hashlib
import json
import os

import chess

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'belief', 'opening_book.json')
ONE_MOVE_WHITE = 'd2d4'
ONE_MOVE_BLACK = 'c7c5'   # Dec 8: c5 replaces c6 (every estimator puts c5 0.03-0.10 above c6)

_CACHE: dict = {}


def key_hash(k: int, obs: str) -> int:
    """Identical to the lane's builder: blake2b-8 of 'k:obs', little-endian int."""
    return int.from_bytes(hashlib.blake2b(f'{k}:{obs}'.encode(), digest_size=8).digest(), 'little')


def load_book(path: str | None = None) -> dict:
    """{str(hash): {k, move, edge, n, n_move, players}}; cached per path; {} on any failure."""
    path = path or DEFAULT_PATH
    if path in _CACHE:
        return _CACHE[path]
    entries: dict = {}
    try:
        with open(path, encoding='utf-8') as fh:
            data = json.load(fh)
        raw = data.get('entries', data) if isinstance(data, dict) else {}
        for h, e in raw.items():
            if isinstance(e, dict) and isinstance(e.get('move'), str) and 'k' in e:
                entries[str(h)] = e
    except Exception:
        entries = {}
    _CACHE[path] = entries
    return entries


def describe(k: int, observation: str, path: str | None = None) -> dict | None:
    """The table entry for (k, observation) or None (for the stderr line)."""
    try:
        return load_book(path).get(str(key_hash(int(k), observation)))
    except Exception:
        return None


def _pick(legal_moves, uci: str) -> chess.Move | None:
    for mv in legal_moves:
        if mv.uci() == uci:
            return mv
    return None


def book_move(k: int, observation: str, legal_moves, side: bool, cfg, path: str | None = None) -> chess.Move | None:
    """Book move for ply k (see module doc) under `observation`, or None.

    cfg: PlannerConfig-like with opening_book (0 off, 1 one-move book, 2 deep table),
    book_max_ply (10), book_min_edge (0.02). side: True = we are white. Never raises.
    """
    try:
        level = float(getattr(cfg, 'opening_book', 0) or 0)
        if level <= 0:
            return None
        legal = list(legal_moves)
        k = int(k)
        if level >= 2 and k <= int(getattr(cfg, 'book_max_ply', 10)):
            entry = describe(k, observation, path)
            if entry is not None and float(entry.get('edge', 0.0)) >= float(getattr(cfg, 'book_min_edge', 0.02)):
                mv = _pick(legal, entry['move'])
                if mv is not None:
                    return mv
        if k == (1 if side else 2):
            return _pick(legal, ONE_MOVE_WHITE if side else ONE_MOVE_BLACK)
        return None
    except Exception:
        return None
