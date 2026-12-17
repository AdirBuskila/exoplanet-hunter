# AI-assisted (Claude): size and period from one dip. 17 Dec 2026.
import numpy as np
import pytest

from transit_hunter.inject import TransitParams, A_RS_EARTH, transit_model
from transit_hunter.single_period import (a_rs_for, allowed, cdf_at, fit_shape, period_draws, quantiles, stretch_sampler, transit_excluded)

CAD = 10 / 1440


def star(period=60.0, rho=2.0, k=0.05, b=0.2, sigma=4e-4, days=27.0, t0=12.0, seed=0):
    t = np.arange(0, days, CAD)
    p = TransitParams(t0=t0, rp=k, a_rs=A_RS_EARTH * period ** (2 / 3) * rho ** (1 / 3), b=b, period=period, u1=0.4, u2=0.25)
    f = transit_model(t, p, CAD) + sigma * np.random.default_rng(seed).normal(size=len(t))
    return t, f, p


def test_sampler_finds_a_known_gaussian():
    rng = np.random.default_rng(1)
    c, acc = stretch_sampler(lambda v: -0.5 * ((v[0] - 3) ** 2 + (v[1] / 0.1) ** 2), rng.normal(size=(20, 2)), 3000, rng)
    c = c[500:].reshape(-1, 2)
    assert c.mean(0) == pytest.approx([3, 0], abs=0.1)
    assert c.std(0) == pytest.approx([1, 0.1], rel=0.1)
    assert 0.2 < acc < 0.95


def test_a_rs_gives_back_the_duration():
    a = a_rs_for(0.2, 0.1, 0.5, period=30.0)
    assert TransitParams(0, 0.1, a, 0.5, 30.0, 0.4, 0.25).duration == pytest.approx(0.2)


def test_fit_and_period_hold_the_truth():
    t, f, p = star()
    s = fit_shape(t, f, 12 - p.duration / 2, 12 + p.duration / 2, steps=600, burn=200)
    assert np.median(s["t0"]) == pytest.approx(12.0, abs=0.01)
    assert np.median(s["k"]) == pytest.approx(0.05, rel=0.1)
    assert np.median(s["dur"]) == pytest.approx(p.duration, rel=0.07)
    d = period_draws(s, 2.0, 0.1, np.random.default_rng(0), p_min=20)
    lo, hi = quantiles(d["period"], d["weight"], [0.025, 0.975])
    assert lo < 60 < hi
    assert d["n_eff"] > 100


def test_data_without_a_second_dip_exclude_short_periods():
    t, f, p = star()
    ex = transit_excluded([(t, f)], 12.0, p.duration, 0.0025)
    ok = allowed(np.array([5.0, 10.0, 11.0, 60.0]), 12.0, ex)
    assert list(ok) == [False, False, False, True]


def test_a_real_second_dip_is_not_excluded():
    t, f, p = star()
    f = f + transit_model(t, TransitParams(**{**p.__dict__, "t0": 25.0}), CAD) - 1
    ex = transit_excluded([(t, f)], 12.0, p.duration, 0.0025)
    assert allowed(np.array([13.0, 6.5]), 12.0, ex).tolist() == [True, False]


def test_weighted_helpers():
    x, w = np.array([3.0, 1.0, 2.0]), np.array([1.0, 1.0, 2.0])
    assert quantiles(x, w, 0.5)[0] == 2.0
    assert cdf_at(x, w, 2.5) == pytest.approx(0.75)
    assert np.isnan(quantiles(x, 0 * w, 0.5)[0])


def test_dip_read_as_a_dip_of_a_brighter_companion_means_a_smaller_ratio():
    from conftest import load_script
    s45 = load_script("45_candidate_facts.py")
    n = 4000
    rng = np.random.default_rng(0)
    shape = dict(t0=np.full(n, 5.0), dur=0.2 + 0.005 * rng.normal(size=n), b=rng.uniform(0, 0.5, n), k=np.full(n, 0.08))
    a = dict(s45.host_rows("x", shape, 0.5, 0.5, 1.0, []))["x: radius [Earth radii]"][2]
    b = dict(s45.host_rows("x", shape, 0.5, 0.5, 0.25, []))["x: radius [Earth radii]"][2]
    assert a == pytest.approx(0.08 * 0.5 / 0.009168, rel=0.02)
    assert b == pytest.approx(a / 2, rel=0.02)


def test_published_periods_find_the_real_orbit_behind_a_gap():
    import pandas as pd
    from conftest import load_script
    s44 = load_script("44_period_from_one_dip.py")
    w = pd.DataFrame(dict(tic=[1, 1, 2, 3], period=[700.0, 35.001, 50.0, 60.0]))
    m = s44.match_published(w, [1, 1, 2], [35.0, 11.3, 21.0])
    assert m["pub_n"].tolist()[:2] == [20, 1]
    assert m["pub_period"].isna().tolist() == [False, False, True, True]
