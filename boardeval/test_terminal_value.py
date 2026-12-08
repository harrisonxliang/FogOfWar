"""decide.aggregate terminal_value (Dec 8, CANDIDATES #2): terminal worlds map
to a fixed value instead of saturating with win_cap."""
import numpy as np

from boardeval.decide import aggregate, choose


def test_lane_e_order_restored():
    # 16 worlds, lam 0.2. quiet: +1800 everywhere; mate9: +100k in 9 worlds,
    # +1800 in 7; shuffle: +2200 everywhere.
    quiet = np.full(16, 1800.0)
    mate9 = np.array([100000.0] * 9 + [1800.0] * 7)
    shuffle = np.full(16, 2200.0)
    v = np.vstack([quiet, mate9, shuffle])
    s_cap = aggregate(v, None, 0.2, win_cap=1500.0)
    assert abs(s_cap[0] - 1560) < 1e-6 and abs(s_cap[1] - 1560) < 1e-6 and abs(s_cap[2] - 1640) < 1e-6
    s_tv = aggregate(v, None, 0.2, win_cap=1500.0, terminal_value=2500.0)
    assert s_tv[1] > s_tv[2] > s_tv[0] or s_tv[1] > s_tv[2] >= s_tv[0]
    assert abs(s_tv[1] - (0.8 * (9 * 2500 + 7 * 1500) / 16 + 0.2 * 1800)) < 1e-6


def test_snipe_gamble_still_bounded():
    # Bc5 shape (fd1n9pis): 1 of 14 worlds mates, the rest lose the bishop (-300).
    v = np.array([[100000.0] + [-300.0] * 13, [50.0] * 14])
    s = aggregate(v, None, 0.2, win_cap=1500.0, terminal_value=2500.0)
    assert s[1] > s[0]


def test_king_loss_untouched_and_default_identical():
    v = np.array([[-100000.0, 500.0], [200.0, 200.0]])
    a = aggregate(v, None, 0.2, win_cap=1500.0)
    b = aggregate(v, None, 0.2, win_cap=1500.0, terminal_value=0.0)
    assert np.allclose(a, b)
    mv, diag = choose(['a', 'b'], v, None, lam=0.2, veto_threshold=0.25,
                      win_cap=1500.0, terminal_value=2500.0)
    assert mv == 'b'
