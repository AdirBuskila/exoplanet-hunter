# AI-assisted (Claude): tests for injecting transits sized to each star (TIC radius and density).
import numpy as np
import pandas as pd
import pytest

from transit_hunter.dataset import InjectionDataset
from transit_hunter.inject import R_EARTH_PER_RSUN, sample_transit_params_for_star, star_density


def test_star_density():
    assert star_density(1.0, 1.0) == pytest.approx(1.0)
    assert star_density(0.3, 0.3) == pytest.approx(0.3 / 0.027)
    assert np.isnan(star_density(np.nan, 0.3)) and np.isnan(star_density(0.3, 0.0))


def test_planet_never_bigger_than_cap_on_tiny_star():
    rng = np.random.default_rng(0)
    for _ in range(500):
        p, rp_e = sample_transit_params_for_star(rng, 0, 1, r_star=0.1, rho_star=40.0, rp_earth_range=(0.8, 12.0),
                                                 period_range=(20, 400), b_max=0.9, max_rp_rs=0.3)
        assert p.rp <= 0.3 and 0.8 <= rp_e <= 12.0
        assert p.rp == pytest.approx(rp_e * R_EARTH_PER_RSUN / 0.1)


def test_denser_star_gives_shorter_transit():
    rng1, rng2 = np.random.default_rng(1), np.random.default_rng(1)
    a, _ = sample_transit_params_for_star(rng1, 0, 1, 0.3, 1.0, (2, 2.0001), (50, 50.0001), 0.0, 0.3)
    b, _ = sample_transit_params_for_star(rng2, 0, 1, 0.3, 30.0, (2, 2.0001), (50, 50.0001), 0.0, 0.3)
    assert b.duration < a.duration


def test_dataset_uses_star_table(lc_files):
    stars = pd.DataFrame(dict(tic=range(1, 9), radius=[0.3] * 7 + [np.nan], mass=[0.3] * 8))
    ds = InjectionDataset(lc_files, deterministic=True, seed=3, p_inject=1.0, star_table=stars)
    d = ds.get_numpy(0)
    assert d["params"].shape == (7,) and d["params"][5] == pytest.approx(0.3 / 0.027, rel=1e-3)
    assert ds.n_fallback_stars == 1


def test_dataset_without_star_table_keeps_old_params(lc_files):
    ds = InjectionDataset(lc_files, deterministic=True, seed=3, p_inject=1.0)
    d = ds.get_numpy(0)
    assert d["params"].shape == (7,) and d["params"][3] > 0 and d["params"][5] == 0 and d["params"][6] == 0


def test_true_depth_of_grazing_transit_is_smaller_than_rp_squared():
    from transit_hunter.inject import TransitParams, transit_model, true_depth
    t = np.linspace(-0.3, 0.3, 4000)
    p = TransitParams(t0=0.0, rp=0.2, a_rs=30.0, b=1.1, period=30.0, u1=0.4, u2=0.2)   # grazing: 1-rp < b < 1+rp
    d = true_depth(t, p)
    assert d == pytest.approx(1 - transit_model(t, p).min()) and d < 0.5 * p.rp ** 2


def test_dataset_depth_param_is_the_real_depth(lc_files):
    from transit_hunter.inject import true_depth
    ds = InjectionDataset(lc_files, deterministic=True, seed=4, p_inject=1.0)
    d = ds.get_numpy(0)
    assert d["params"][0] == pytest.approx(true_depth(d["time"], d["transit"], ds.cfg.cadence_days), rel=1e-4)


def test_tiny_star_radius_falls_back_instead_of_crashing(lc_files):
    stars = pd.DataFrame(dict(tic=range(1, 9), radius=[0.013] * 8, mass=[0.6] * 8))   # white-dwarf-like values
    ds = InjectionDataset(lc_files, deterministic=True, seed=5, p_inject=1.0, star_table=stars)
    assert ds.n_fallback_stars == 8
    assert all(ds.get_numpy(i)["y"] == 1 for i in range(len(ds)))
