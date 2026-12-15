# AI-assisted (Claude), 15 Dec 2026: offline tests of the "matching second dip" rule.
import numpy as np
import pandas as pd
import pytest

from transit_hunter.second_dip import box_scatter, chance_by_star, chance_in, matching_dips, near_gap

CAD, DUR = 10 / 1440, 5 / 24


def _lc(seed=0, dips=(), days=25.0, noise=1e-3, depth=3e-3):
    rng = np.random.default_rng(seed)
    t = 1000 + np.arange(0, days, CAD)
    f = 1 + rng.normal(0, noise, t.size)
    for t0 in dips:
        f[np.abs(t - t0) <= DUR / 2] -= depth
    return t, f


def test_finds_the_matching_dip_only():
    t, f = _lc(dips=(1010.0,))
    s = box_scatter(t, f, DUR)
    m = matching_dips(t, f, DUR, 3e-3, s)
    assert len(m) == 1 and abs(m[0]["t_mid"] - 1010) < 0.1 and m[0]["sigma"] > 5
    assert matching_dips(t, f, DUR, 9e-3, s) == []            # another depth is no match
    assert matching_dips(*_lc(seed=1), DUR, 3e-3, s) == []    # plain noise


def test_dip_next_to_a_gap_does_not_count():
    t, f = _lc(dips=(1010.0,))
    assert not near_gap(t, f, 1010.0, DUR)
    f[(t > 1010.15) & (t < 1010.25)] = np.nan                 # 2.4 hours missing just after the dip
    assert near_gap(t, f, 1010.0, DUR)
    assert matching_dips(t, f, DUR, 3e-3, 2e-4) == []
    assert near_gap(t, f, t[0] + 0.1, DUR)                    # the start of the light curve is an edge too


def test_chance_in_several_sectors():
    assert chance_in(10, 100, 1) == pytest.approx(0.1)
    assert chance_in(10, 100, 2) == pytest.approx(0.19)
    assert np.isnan(chance_in(0, 0, 3))

def test_chance_by_star_counts_stars_not_sectors():
    nan = np.nan
    rows = pd.DataFrame(dict(tic=[1, 1, 2, 2, 3], best_sigma=[6.0, 7.0, nan, nan, 9.0]))
    assert chance_by_star(rows, 2) == (2, 0.5)               # star 3 has too few sectors
    assert chance_by_star(rows, 2, min_sigma=8.0) == (2, 0.0)
    assert chance_by_star(rows, 3)[0] == 0
