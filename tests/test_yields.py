# AI-assisted (Claude): tests of the expected-yield calculation.
import numpy as np

from transit_hunter import yields as y


def test_rates_add_up_to_the_papers_totals():
    # Dressing & Charbonneau 2015, Table 5, 0.5-200 days, and the abstract's 2.5 +- 0.2 planets of 1-4 Earth radii
    total = [88.74, 69.72, 55.72, 23.45, 7.41, 2.27]
    assert np.allclose(y.RATE[1:].sum(1), total, atol=0.03)
    assert abs(y.RATE[1:].sum() / 100 - 2.5) < 0.05


def test_duration_of_the_earth():
    a_rs = y.A_RS_EARTH * 365.25 ** (2 / 3)
    assert abs(y.duration_days(365.25, a_rs, 0.00917, 0.0) * 24 - 13.1) < 0.2


def _one(found, t1=27.0, frac=1.0, n=4000, **kw):
    stars = dict(r_star=np.array([0.3, 0.3]), rho=np.array([10.0, 10.0]))
    lcs = dict(star=np.array([0, 1]), t0=np.zeros(2), t1=np.full(2, t1), frac=np.full(2, frac), sigma=np.full(2, 1e-3))
    return y.expected_by_cell(stars, lcs, found, np.random.default_rng(0), n=n, **kw)


def test_expected_counts_match_the_formula():
    e = _one(lambda s, d: np.ones_like(s))
    # periods 60-200 d: at most one transit in 27 d; chance = crossing chance x 27 / P, averaged over log-uniform P
    p = np.exp(np.linspace(np.log(60.3), np.log(200), 4001))
    a = y.A_RS_EARTH * p ** (2 / 3) * 10 ** (1 / 3)
    want = 2 * np.mean((1 + 2.25 * y.R_EARTH_PER_RSUN / 0.3) / a * 27 / p)
    assert abs(e["seen_1"][3, 4] / want - 1) < 0.05
    assert e["seen_2"][3, 4] == 0 and e["seen_3+"][3, 0] > 0 and e["seen_1"][3, 0] == 0
    assert np.allclose(e["found_1"], e["seen_1"])


def test_nothing_found_means_zero_and_gaps_reduce():
    assert sum(_one(lambda s, d: np.zeros_like(s))[f"found_{c}"].sum() for c in ("1", "2", "3+")) == 0
    full, half = _one(lambda s, d: np.ones_like(s)), _one(lambda s, d: np.ones_like(s), frac=0.5)
    assert abs(half["seen_1"][3, 4] / full["seen_1"][3, 4] - 0.5) < 0.05
    assert _one(lambda s, d: np.ones_like(s), min_duration_d=9.0)["found_1"].sum() == 0


def test_curve_and_rate_draws():
    assert y.curve(np.array([1, 5, 99]), [0, 4, 7, 10], [0.1, 0.5, 0.9]).tolist() == [0.1, 0.5, 0.9]
    d = y.draw_rates(np.random.default_rng(1), 500)
    assert d.shape == (500, 7, 5) and (d >= 0).all()
