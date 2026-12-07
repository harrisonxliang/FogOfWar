"""Opening position-frequency prior (Dec 3): log-weight bonus log(count + alpha) for
each scored world, from belief/opening_prior.npz (belief/build_opening_prior.py).
Held-out gain over capmark/3 alone: +0.36 nats on the true world for plies 2-16,
exactly where the world set explodes (43k worlds at ply 13 in 6jt1yjsi).
Fail-open: missing file or any error -> weights unchanged."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / 'belief' / 'opening_prior.npz'
_TABLE = None
_TRIED = False


def _key(ply: int, board64: str) -> int:
    return int.from_bytes(hashlib.blake2b(f'{ply}:{board64}'.encode(), digest_size=8).digest(), 'little')


def load(path=DEFAULT_PATH):
    global _TABLE, _TRIED
    if _TABLE is not None or _TRIED:
        return _TABLE
    _TRIED = True
    try:
        z = np.load(path)
        _TABLE = {'keys': z['keys'], 'counts': z['counts'], 'max_ply': int(z['max_ply'])}
    except Exception:
        _TABLE = None
    return _TABLE


def board64(board) -> str:
    return ''.join(board.piece_at(s).symbol() if board.piece_at(s) else '-' for s in range(64))


def counts_for(worlds, plies_played: int):
    """Corpus count of each world's exact position at this ply (0 = unseen)."""
    t = load()
    if t is None or plies_played < 1 or plies_played > t['max_ply']:
        return None
    ks = np.array([_key(plies_played, board64(w)) for w in worlds], dtype=np.uint64)
    idx = np.searchsorted(t['keys'], ks)
    idx = np.minimum(idx, len(t['keys']) - 1)
    hit = t['keys'][idx] == ks
    return np.where(hit, t['counts'][idx], 0).astype(np.float64)


def add_opening_prior(log_weights, worlds, plies_played: int, alpha: float = 0.1):
    """log_weights + log(count + alpha); unchanged when the table does not apply."""
    try:
        c = counts_for(worlds, plies_played)
        if c is None:
            return log_weights
        return np.asarray(log_weights, dtype=float) + np.log(c + alpha)
    except Exception:
        return log_weights
