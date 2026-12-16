# AI-assisted (Claude): tests for the second, coarser look. 16 Dec 2026.
import numpy as np
import pytest

from transit_hunter.config import PipelineConfig
from transit_hunter.two_scales import budget_threshold, coarse_config, found, rebin


def test_coarse_config_keeps_the_points_and_doubles_the_time():
    a, b = PipelineConfig(), coarse_config(PipelineConfig())
    assert b.window == a.window and b.pad == a.pad
    assert b.cadence_days == pytest.approx(2 * a.cadence_days)
    assert b.detrend_window_days / b.cadence_days == pytest.approx(a.detrend_window_days / a.cadence_days)


def test_rebin():
    t, f = rebin(np.arange(7.0), np.array([1, 3, np.nan, 5, np.nan, np.nan, 9.0]))
    assert t.tolist() == [0.5, 2.5, 4.5]
    assert f[:2].tolist() == [2.0, 5.0] and np.isnan(f[2])


def test_a_long_dip_looks_half_as_long():
    flux = np.ones(400)
    flux[100:180] -= 0.01
    assert (rebin(np.arange(400.0), flux)[1] < 0.995).sum() == 40


def test_budget_threshold():
    s = np.arange(100.0)
    assert (s > budget_threshold(s, 3)).sum() == 3
    assert (s > budget_threshold(s, 3.9)).sum() == 3
    assert (s > budget_threshold(s, 0.5)).sum() == 0
    w = np.ones(100)
    w[99] = 3                                         # the star with the highest score was drawn three times
    assert (s > budget_threshold(s, 3, w)).sum() == 1
    assert (s > budget_threshold(s, 2, w)).sum() == 0


def test_found_keeps_the_total_budget():
    rng = np.random.default_rng(0)
    fine, coarse = rng.normal(size=1000), rng.normal(size=400)
    f = found(fine, np.full(1000, -np.inf), fine, coarse, 10)
    assert f["fine"].sum() == 10 and f["both"].sum() == 5 and f["coarse"].sum() == 0
    c = found(np.full(400, -np.inf), coarse, fine, coarse, 10)
    assert c["both"].sum() == 5
