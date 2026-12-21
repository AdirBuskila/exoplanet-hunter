# AI-assisted (Claude), 21 Dec 2026
import numpy as np

from transit_hunter import period_fit as pf

CAD = 10 / 1440


def star(period=7.3, depths=(0.03, 0.03), secondary=0.0, noise=0.01, seed=0):
    """Three 25-day sectors spread over 400 days; odd and even transits may have different depths."""
    rng, segs = np.random.default_rng(seed), []
    for start in (100.0, 260.0, 475.0):
        t = start + np.arange(0, 25, CAD)
        f = 1 + rng.normal(0, noise, len(t))
        n = np.round((t - 101.0) / period).astype(int)
        inside = np.abs(t - 101.0 - n * period) < 0.05
        f[inside] -= np.where(n[inside] % 2 == 0, depths[0], depths[1])
        f[np.abs((t - 101.0) % period - period / 2) < 0.05] -= secondary
        segs.append((t, f))
    return segs


def fitted(segs, p=(5, 10)):
    t, f, e = pf.join(segs)
    b = pf.bls(t, f, e, pf.frequency_periods(*p, 0.1, t[-1] - t[0]), [0.1])
    fit = pf.refine(t, f, e, b["period"], b["t0"], b["duration"])
    return b, fit, pf.report(t, f, e, fit)


def test_finds_the_period_and_depth():
    b, fit, rep = fitted(star())
    assert abs(fit["period"] - 7.3) < 0.002
    assert abs((fit["t0"] - 101.0 + 3.65) % 7.3 - 3.65) < 0.02
    assert abs(rep["depth"][0] - 0.03) < 4 * rep["depth"][1] + 0.002
    assert rep["odd_even_sigma"] < 4 and len(rep["transits"]) >= 9
    segs = star()
    t, f, e = pf.join(pf.shifted(segs, np.random.default_rng(1)))
    assert pf.bls(t, f, e, pf.frequency_periods(5, 10, 0.1, t[-1] - t[0]), [0.1])["snr"] < b["snr"]


def test_two_stars_show_as_odd_even_or_second_dip():
    assert fitted(star(depths=(0.045, 0.02)))[2]["odd_even_sigma"] > 5
    rep = fitted(star(secondary=0.015))[2]
    assert rep["half"][0] / rep["half"][1] > 5 and abs(rep["other"]["phase"] - 0.5) < 0.02


def test_box_needs_data():
    t = np.arange(0, 1, CAD)
    assert np.isnan(pf.box_at(t, np.zeros(len(t)), np.ones(len(t)), 5.0, 0.1)[0])
