"""breadth.clip_breadth / weighted_breadth clipping (Dec 8 poisoned-capture autopsy)."""
import numpy as np

from bot.breadth import ILLEGAL, clip_breadth, weighted_breadth


def test_terminal_mass_no_longer_dominates():
    # 1 move, 20 worlds: one king-capture world (+100k) at 5% weight, the rest -700.
    m = np.array([[100000.0] + [-700.0] * 19])
    w = np.array([0.05] + [0.05] * 19)
    raw = weighted_breadth(m, w)[0]
    assert raw > 4000
    clipped = weighted_breadth(m, w, win_cap=1500.0, terminal_value=2500.0)[0]
    assert abs(clipped - (0.05 * 2500 - 0.95 * 700)) < 1e-6


def test_king_loss_and_illegal_untouched():
    m = np.array([[-100000.0, 300.0, ILLEGAL]])
    c = clip_breadth(m, 1500.0, 2500.0)
    assert c[0, 0] == -100000.0 and c[0, 1] == 300.0 and c[0, 2] == ILLEGAL
    b = weighted_breadth(m, np.array([0.5, 0.5, 0.0]), 1500.0, 2500.0)[0]
    assert abs(b - (-100000.0 * 0.5 + 300.0 * 0.5)) < 1e-6


def test_off_is_identity():
    m = np.array([[100000.0, 1800.0, -50.0]])
    assert np.array_equal(clip_breadth(m), m)
    assert np.allclose(weighted_breadth(m, np.ones(3) / 3), weighted_breadth(m, np.ones(3) / 3, 0.0, 0.0))


def test_breadth_pass_epsilon_measure():
    # BreadthPass with epsilon mixes B_full's weights like the sampler; without it, pure softmax.
    import chess
    from bot.breadth import BreadthPass, available
    if not available():
        return
    worlds = [chess.Board(), chess.Board('rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2')]
    moves = list(worlds[0].legal_moves)[:4]
    lw = np.array([0.0, -5.0])
    a = BreadthPass(worlds, lw, moves, True, max_worlds=16)
    b = BreadthPass(worlds, lw, moves, True, max_worlds=16, epsilon=0.3)
    if a.ok and b.ok:
        # the second world gets weight ~0.15 with the mix vs ~0.007 without
        assert not np.allclose(a.b_full, b.b_full) or np.allclose(a.b_full, a.b_full[0])
