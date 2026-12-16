# AI-assisted (Claude): tests for the calibration helpers (16 Dec 2026).
import numpy as np
import pytest

from transit_hunter.calibration import (ece_if_perfect, ensemble_prob, precision, reliability_table, shift_prior, sigmoid)
from transit_hunter.metrics import ece


def test_perfect_model_has_the_ece_that_luck_gives_and_overconfident_one_more():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 2, 4000)
    p = sigmoid(z)
    y = rng.random(4000) < p
    mean, hi = ece_if_perfect(p)
    assert 0 < mean < hi < 0.05
    assert ece(p, y) < 1.3 * hi
    assert ece(sigmoid(3 * z), y) > 2 * hi


def test_reliability_table_counts_every_window_once():
    p = np.array([0.0, 0.05, 0.55, 1.0])
    t = reliability_table(p, [0, 1, 1, 1])
    assert sum(r["n"] for r in t) == 4
    assert t[0]["observed"] == 0.5 and t[-1] == dict(lo=0.9, hi=1.0, n=1, predicted=1.0, observed=1.0)


def test_ensemble_uses_each_members_own_temperature():
    assert ensemble_prob([[2.0], [6.0]], [1.0, 3.0])[0] == pytest.approx(sigmoid(2.0))


def test_shift_prior():
    assert shift_prior(0.8, 0.5) == pytest.approx(0.8)          # same world, same number
    assert shift_prior(0.5, 0.01) == pytest.approx(0.01)        # no evidence: the base rate
    # 96% in a half-half world, one window in 100: odds 24 * (1/99) = 0.242 -> 19.5%
    assert shift_prior(0.96, 0.01) == pytest.approx(24 / 99 / (1 + 24 / 99))


def test_precision_matches_a_count_by_hand():
    # 1,000 windows, 10 with a transit: 5 found; 990 empty, 1% alarms = 9.9
    assert precision(0.5, 0.01, 0.01) == pytest.approx(5 / 14.9)
    assert np.isnan(precision(0.0, 0.0, 0.5))


def test_star_ranges_sees_a_better_network_and_keeps_the_pair_order():
    from conftest import load_script
    script = load_script("40_calibration.py")
    rng = np.random.default_rng(3)
    n = 3000
    y, tic = (np.arange(n) % 2).astype(float), np.arange(n) // 10
    noise = rng.normal(size=n)
    scores = {"good": (noise + 3.0 * y)[None], "weak": np.stack([noise + 1.5 * y] * 2)}
    base, diff = script.star_ranges(scores, [("good", "weak"), ("weak", "good")], y, np.full(n, 10.0), tic, n_boot=100)
    d, lo, hi = diff[("good", "weak")]
    assert d == pytest.approx(base["good"] - base["weak"]) and 0 < lo < d < hi
    assert diff[("weak", "good")][0] == pytest.approx(-d)
