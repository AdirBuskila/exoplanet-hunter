# AI-assisted (Claude): tests of the star's-own-flickering check (variability.py, scripts/52). 21 Dec 2026.
import numpy as np
import pandas as pd
import pytest

from conftest import load_script
from transit_hunter.variability import box_snr, box_snr_pieces, dip_against_star, kernel, rotation_period

CAD = 10 / 1440


def star(n=1200, wave=0.004, noise=0.001, seed=0):
    t = np.arange(n) * CAD
    return t, 1 + wave * np.sin(2 * np.pi * t / 1.3) + noise * np.random.default_rng(seed).normal(size=n)


def test_rotation_period_is_found():
    t, f = star()
    assert rotation_period(t, f - 1) == pytest.approx(1.3, rel=0.05)


def test_box_snr_for_white_noise_is_depth_over_error():
    t = np.arange(200) * CAD
    y = np.zeros(200)
    y[100:112] = -0.003
    c, s = box_snr(t, y, 0.001 ** 2 * np.eye(200), [12 * CAD])[0]
    assert s[100] == pytest.approx(3 * np.sqrt(12), rel=1e-6)
    assert np.nanargmax(s) == 100


def test_pieces_agree_with_the_whole_light_curve():
    """At the piece size really used: typically within 0.04, at worst about 0.5 near the ends of a piece (measured 21 Dec)."""
    t, f = star(1500)
    p, y = np.log([0.004, 5.0, 1.0, 0.001, 0.5, 0.001]), f - f.mean()
    whole = box_snr(t, y, kernel(t, p, 1.3) + 1e-4, [0.1])[0][1][:1450]
    cut = box_snr_pieces(t, y, p, 1.3, 1e-4, [0.1])[0][1][:1450]
    assert np.array_equal(np.isfinite(whole), np.isfinite(cut))
    d = np.abs(whole - cut)
    assert np.nanmedian(d) < 0.1 and np.nanpercentile(d, 95) < 0.3 and np.nanmax(d) < 0.7


def test_a_real_dip_stands_out_and_a_low_point_of_the_wave_does_not():
    t, f = star()
    dip = f.copy()
    dip[(t > 4.0) & (t < 4.12)] -= 0.004
    good = dip_against_star(t, dip, 4.0, 4.12)
    low = 1.3 * 3.75                          # the wave's minimum
    bad = dip_against_star(t, f, low - 0.06, low + 0.06)
    assert good["margin"] > 1.5 and good["snr_gp"] > 8
    assert bad["snr_gp"] < 4


def test_upside_down_compares_with_the_bumps():
    t, f = star()
    f[(t > 6.0) & (t < 6.1)] += 0.006         # a flare
    r = dip_against_star(t, f, 4.0, 4.12, upside_down=True)
    assert r["other_bump"] > r["other_dip"]
    assert r["margin"] == pytest.approx(r["snr_gp"] / r["other_bump"])


def test_rule_and_matching():
    m = load_script("52_star_noise_check.py")
    cal = pd.DataFrame(dict(truth=["planet"] * 101 + ["noise"] * 101, margin=np.r_[np.linspace(1, 2, 101), np.linspace(0, 1, 101)]))
    low, high = m.limits(cal)
    assert (low, high) == pytest.approx((1.05, 0.9))
    assert m.verdict(np.nan, 1, 2) == "not measured"
    assert [m.verdict(x, 1, 2) for x in (0.5, 1.5, 2.5)] == ["noise-like", "open", "supported"]
    got = m.match_planets(pd.DataFrame(dict(local_snr=[5.0, 10, 20, 40])), pd.DataFrame(dict(local_snr=[11.0, 10.5])), 1)
    assert sorted(got["local_snr"]) == [10, 20]
