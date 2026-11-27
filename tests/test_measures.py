"""The measures on hand-made values."""
import numpy as np

from finetune.measures import apply_offset, fit_offset, game_changes, stability, value_losses, white_wdl


def test_white_wdl_flips_for_black():
    z = np.log(np.array([[0.2, 0.3, 0.5], [0.2, 0.3, 0.5]]))            # (loss, draw, win) for the mover
    w = white_wdl(z, np.array([True, False]))
    assert np.allclose(w[0], [0.5, 0.3, 0.2]) and np.allclose(w[1], [0.2, 0.3, 0.5])


def test_a_pure_mover_lean_zigzags():
    # White's true value is level; a head that adds 4 points for whoever is to move alternates 54, 46, 54, ...
    ply = np.arange(40)
    v = 0.5 + np.where(ply % 2 == 0, 0.04, -0.04)
    s = stability([game_changes(v, ply)])
    assert np.isclose(s["drop"], 8.0) and np.isclose(s["corr"], -1.0) and s["share5"] == 100


def test_a_steady_trend_is_not_a_lean():
    # 20 equal rises for White: the mover's drop is -1 on White's moves and +1 on Black's, zero on average
    s = stability([game_changes(np.linspace(0.4, 0.6, 21), np.arange(10, 31))])
    assert abs(s["drop"]) < 1e-9 and s["share5"] == 0 and np.isclose(s["sd"], 0)


def test_losses():
    wdl = np.array([[0.5, 0.3, 0.2], [1.0, 0.0, 0.0]])
    se, ce = value_losses(wdl, np.array([1.0, 0.0]))
    assert np.allclose(se, [0.35 ** 2, 1.0]) and np.isclose(ce[0], -np.log(0.5)) and np.isfinite(ce[1])


def test_offset_recovers_a_planted_lean():
    rng = np.random.default_rng(0)
    n = 200000
    pieces = rng.integers(2, 33, n)
    truth = rng.uniform(0.1, 0.9, n)
    shift = 0.3 * (32 - pieces) / 30                                    # the head over-rates the mover late on
    seen = 1 / (1 + np.exp(-(np.log(truth / (1 - truth)) + shift)))
    result = (rng.uniform(size=n) < truth).astype(float)
    w = fit_offset(seen, pieces, result)
    fixed = apply_offset(w, seen, pieces)
    assert abs((fixed - result).mean()) < 0.003 < abs((seen - result).mean())
