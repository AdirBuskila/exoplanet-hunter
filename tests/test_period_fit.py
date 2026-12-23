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


def folded(k, b, rho=4.0, period=10.0, noise=0.01, seed=0):
    import batman
    rng = np.random.default_rng(seed)
    t = np.concatenate([s + np.arange(0, 25, CAD) for s in (100.0, 260.0, 475.0, 700.0)])
    p = batman.TransitParams()
    a = 4.2083 * rho ** (1 / 3) * period ** (2 / 3)
    p.t0, p.per, p.rp, p.a, p.inc, p.ecc, p.w, p.limb_dark, p.u = 105.0, period, k, a, np.degrees(np.arccos(b / a)), 0.0, 90.0, "quadratic", [0.3, 0.3]
    f = batman.TransitModel(p, t, supersample_factor=7, exp_time=CAD).light_curve(p) - 1 + rng.normal(0, noise, len(t))
    return t, f, np.full(len(t), noise), dict(period=period, t0=105.0, duration=0.08)


def test_size_with_a_known_period():
    from transit_hunter.single_period import quantiles
    g = pf.size_grid(*folded(0.2, 0.3), rho=4.0, n_rho=3, n_b=21, ks=np.linspace(0.17, 0.24, 36))   # strong dip: needs a fine grid
    lo, hi = quantiles(g["k"], g["weight"], [0.01, 0.99])
    assert lo < 0.2 < hi and hi < 0.26 and g["chi2"] < 1.6 * g["n"]
    g = pf.size_grid(*folded(0.45, 1.15), rho=4.0, n_rho=3, n_b=21)           # grazing: only a wide range of sizes, not a false small planet
    lo, hi = quantiles(g["k"], g["weight"], [0.02, 0.98])
    assert lo < 0.45 < hi and hi - lo > 0.1


# AI-assisted (Claude), 23 Dec 2026
def test_edge_points_are_left_out_only_when_asked():
    t = np.concatenate([np.arange(0, 10, 1 / 144), np.arange(12, 20, 1 / 144)])
    y = 1 + 1e-4 * np.random.default_rng(0).normal(size=len(t))
    bad = pf.near_edge(t, y, 0.5)
    for c, expected in ((0.2, True), (5, False), (9.8, True), (12.3, True), (16, False), (19.8, True)):
        assert bad[np.argmin(np.abs(t - c))] == expected
    assert not pf.near_edge(t, y, 0.0).any()
    a, b = pf.join([(t, y)])[0], pf.join([(t, y)], edge_d=0.5)[0]
    assert len(a) == len(t) and len(b) == (~bad).sum()


def test_a_masked_stretch_no_longer_wins():
    segs = star()
    segs[1][1][(segs[1][0] > 266) & (segs[1][0] < 266.4)] -= 0.4           # stray light: much deeper than the planet
    assert abs(fitted(segs)[1]["period"] - 7.3) > 0.002
    clean = [(t, pf.without(t, f, [(265.5, 267)])) for t, f in segs]
    assert abs(fitted(clean)[1]["period"] - 7.3) < 0.002
    assert np.isfinite(segs[1][1]).all()                                   # the input is not changed


def test_trial_periods_are_fine_enough_for_long_periods():
    dur, span = 0.12, 2200.0
    p = pf.frequency_periods(8, 30, dur, span)
    assert p[0] == 8 and abs(p[-1] - 30) < 1e-9
    assert (np.diff(p) / p[:-1] * span).max() <= 0.2501 * dur              # drift of the last transit = span * dP / P
