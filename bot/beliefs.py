"""Belief-model integration for the live bot — the wiring for likelihood
weighting (the piece that was built Nov 25 and never connected).

What this provides per turn:
  - a BeliefState maintained from our raw observation stream (same class the
    offline X1 harness uses, so training and play share one code path);
  - score_worlds(): log-weights for a bounded slice of the tracker's S via ONE
    ONNX forward pass. The weights feed world selection, aggregation, and the
    risk filter (boardeval/NOTES.md §3).

Cost control: the C++ tracker holds S natively and materializes python-chess
boards lazily, so scoring ALL of a 100k-cap S would pay seconds of board
building before the model's ~20 ms even starts. We score min(|S|, max_scored)
worlds — the danger world (index 0, LazyWorlds contract) plus a uniform
sample — and convert boards to model classes straight from bitboards (no FEN
strings; ~15 us/board instead of ~170 us board_fen + parse).

Fail-open: any load or scoring failure degrades to unweighted (predictor-less)
behavior with a stderr note. A broken model must never cost the move.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess

from boardgen.encoding import EMPTY, SYMBOL_TO_CLASS, UNKNOWN, canonicalize
from boardgen.sample import BeliefState, OnnxPredictor, hidden_log_probs

# Class index for each (piece_type, color), from encoding.PIECES order
# 'PNBRQKpnbrqk': white P..K = 0..5, black p..k = 6..11.
_TYPE_BASE = {chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 2,
              chess.ROOK: 3, chess.QUEEN: 4, chess.KING: 5}


def classes_from_board(board) -> np.ndarray:
    """(64,) uint8 class array (true orientation, a1..h8) from bitboards.

    Equivalent to sample.fen_board_to_classes(board.board_fen(), True) minus
    the canonicalization — callers canonicalize in batch. Unit-tested against
    that function directly.
    """
    classes = np.full(64, EMPTY, dtype=np.uint8)
    for piece_type, base in _TYPE_BASE.items():
        bb = int(board.pieces_mask(piece_type, chess.WHITE))
        while bb:
            lsb = bb & -bb
            classes[lsb.bit_length() - 1] = base
            bb ^= lsb
        bb = int(board.pieces_mask(piece_type, chess.BLACK))
        while bb:
            lsb = bb & -bb
            classes[lsb.bit_length() - 1] = base + 6
            bb ^= lsb
    return classes


class BeliefWeighter:
    """Maintains our BeliefState and scores tracker worlds with the ONNX model."""

    def __init__(self, onnx_path, side: bool, threads: int = 1):
        self.side = side
        self.state = BeliefState(side)
        self.predictor = OnnxPredictor(onnx_path, threads=threads)
        self.ply = 0

    def observe(self, observation_text: str) -> None:
        """Feed one raw observation line (bot receives one per ply)."""
        to_move_white = self.ply % 2 == 0
        self.state.update(observation_text, self.ply, to_move_white == self.side)
        self.ply += 1

    def score_boards(self, boards) -> np.ndarray:
        """(N,) log-weights: log p(hidden squares of each board | our view).

        One forward pass total, same math as boardgen.sample.score but fed
        from bitboards instead of FEN strings.
        """
        per_square = hidden_log_probs(self.predictor, self.state)  # (64, 13)
        hidden = np.where(self.state.obs == UNKNOWN)[0]
        if len(hidden) == 0:
            return np.zeros(len(boards))
        classes = np.stack([classes_from_board(b) for b in boards])
        classes = canonicalize(classes, self.side)
        return per_square[hidden, classes[:, hidden]].sum(axis=1).astype(np.float64)

    def score_worlds(self, worlds, rng, max_scored: int = 1536):
        """Bounded scoring slice of the tracker's S.

        Returns (boards, log_weights, info):
          boards       — concrete FowBoards, index 0 preserved (danger world);
          log_weights  — (len(boards),) or None when len < 2;
          info         — {'total', 'scored'} for diagnostics.
        When |S| > max_scored the slice is index 0 + a uniform sample — the
        uniform pre-cut is unavoidable until the tracker itself truncates by
        likelihood (P2 hook; keeps top-scored + random tail).
        """
        total = len(worlds)
        if total == 0:
            return [], None, {'total': 0, 'scored': 0}
        if total <= max_scored:
            indices = range(total)
        else:
            rest = rng.choice(np.arange(1, total), size=max_scored - 1, replace=False)
            indices = [0] + sorted(int(i) for i in rest)
        boards = [worlds[i] for i in indices]
        if len(boards) < 2:
            return boards, None, {'total': total, 'scored': len(boards)}
        return boards, self.score_boards(boards), {'total': total, 'scored': len(boards)}


class CapmarkWeighter:
    """P1's arena30k capture-mark model (belief/, PR #1) as the live weighter.

    Same interface as BeliefWeighter plus record_move(uci) — the ViewTracker
    needs our own moves to type capture marks. Scoring is ONE batch-1
    marginals() pass ([64, 7] probs over {empty-of-enemy, enemy P..K} by
    ORIGINAL square) and a numpy gather over each world's enemy pieces on
    our unseen squares — faster than the boardgen path, and the model is
    trained on 19k real arena games (belief/results/RESULTS.md)."""

    def __init__(self, onnx_path, side: bool, threads: int = 2):
        from belief.features import ViewTracker
        from belief.sampler import DiffusionBelief
        self.side = side
        self.tracker = ViewTracker(viewer_is_white=side, capture_marks=True)
        self.belief = DiffusionBelief(str(onnx_path), threads=threads)
        self.belief.warmup(batch=8, T=1)
        self.ply = 0

    def observe(self, observation_text: str) -> None:
        self.tracker.observe(observation_text)
        self.ply += 1

    def record_move(self, uci: str) -> None:
        self.tracker.own_move(uci)

    def log_marginals(self) -> np.ndarray:
        """(64, 7) log-probs for the current view — the tracker's capping
        prior (CppTracker.set_prior). Call after observe(); one forward pass."""
        probs = self.belief.marginals(self.tracker.features())
        return np.log(np.maximum(probs, 1e-12))

    def score_boards(self, boards) -> np.ndarray:
        view = self.tracker.features()
        probs = self.belief.marginals(view)  # [64, 7], original squares
        log_probs = np.log(np.maximum(probs, 1e-12))
        unseen = np.array([i for i, ch in enumerate(view.obs) if ch == '?'],
                          dtype=np.int64)
        if len(unseen) == 0:
            return np.zeros(len(boards))
        classes = np.stack([classes_from_board(b) for b in boards])
        if self.side:   # we are white: enemy classes 6..11 -> 1..6
            enemy = np.where((classes >= 6) & (classes < 12), classes - 5, 0)
        else:           # we are black: enemy classes 0..5 -> 1..6
            enemy = np.where(classes < 6, classes + 1, 0)
        return log_probs[unseen[None, :], enemy[:, unseen]].sum(axis=1) \
            .astype(np.float64)

    def score_worlds(self, worlds, rng, max_scored: int = 1536):
        total = len(worlds)
        if total == 0:
            return [], None, {'total': 0, 'scored': 0}
        if total <= max_scored:
            indices = range(total)
        else:
            rest = rng.choice(np.arange(1, total), size=max_scored - 1,
                              replace=False)
            indices = [0] + sorted(int(i) for i in rest)
        boards = [worlds[i] for i in indices]
        if len(boards) < 2:
            return boards, None, {'total': total, 'scored': len(boards)}
        return boards, self.score_boards(boards), \
            {'total': total, 'scored': len(boards)}


def make_weighter(onnx_path, side: bool):
    """A weighter or None — a missing model/runtime must not kill the bot.

    Backend is detected from the ONNX input signature (path-independent, so
    the staged default path can carry either model): 'planes' = boardgen
    BeliefWeighter; 'cur'/'xt' = belief/ CapmarkWeighter."""
    try:
        path = Path(onnx_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent.parent / path
        if not path.exists():
            print(f'[bot] belief model not found at {path}; weighting OFF',
                  file=sys.stderr, flush=True)
            return None
        import onnxruntime as ort
        probe = ort.InferenceSession(str(path),
                                     providers=['CPUExecutionProvider'])
        names = {i.name for i in probe.get_inputs()}
        del probe
        if 'planes' in names:
            return BeliefWeighter(path, side)
        return CapmarkWeighter(path, side)
    except Exception as error:  # onnxruntime missing, bad file, ...
        print(f'[bot] belief model load failed ({error}); weighting OFF',
              file=sys.stderr, flush=True)
        return None
