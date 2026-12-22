# AI-assisted (Claude): tests for scripts/56_sector_ranking.py (which older sectors are worth searching). 22 Dec 2026.
import numpy as np
import pandas as pd

from conftest import load_script


def test_sector_ranges_and_blocks():
    m = load_script("56_sector_ranking.py")
    assert m.parse_sectors("5") == [5] and m.parse_sectors("1-3") == [1, 2, 3]
    assert m.blocks(range(1, 8), 3) == [[1, 2, 3], [4, 5, 6], [7]]


def test_noise_is_lent_by_equally_bright_stars():
    m = load_script("56_sector_ranking.py")
    pool = pd.DataFrame({"tmag": [10.1, 10.2, 14.1, 14.2], "sigma": [1.0, 1.1, 9.0, 9.1], "frac": [0.9, 0.8, 0.7, 0.6]}, index=[7, 3, 5, 1])
    out = m.lend_noise([10.3, 14.4, 4.0, 19.0], pool, np.random.default_rng(0))
    assert (out["sigma"].iloc[[0, 2]] < 2).all() and (out["sigma"].iloc[[1, 3]] > 8).all()     # outside the range: nearest filled bin
    pairs = set(zip(pool["sigma"], pool["frac"]))
    assert all(p in pairs for p in zip(out["sigma"], out["frac"]))     # both values from the same light curve


def test_bright_stars_promise_more_planets_than_faint_ones():
    m = load_script("56_sector_ranking.py")
    pool = pd.DataFrame({"tmag": [10.0, 15.0], "sigma": [5e-4, 2e-2], "frac": [0.9, 0.9]})
    rep = pd.DataFrame({"snr": np.tile([1, 3, 5, 6, 8, 12, 20, 40], 30), "duration": 0.1})
    hit = (rep["snr"] >= 7).to_numpy()
    stars = pd.DataFrame({"tic": range(300), "sector": 5, "radius": 0.3, "mass": 0.3, "tmag": 10.0})
    job = lambda s: (s, pool, rep, hit, np.ones(8), 1.0, 5, 0)
    bright, faint = m.expect(job(stars)), m.expect(job(stars.assign(tmag=15.0)))
    assert bright["expected"] > 3 * faint["expected"] and bright["expected"] > 0
    assert bright["bright"] == 300 and faint["bright"] == 0 and bright["stars"] == bright["light_curves"] == 300


def test_the_sample_is_fixed_and_has_the_right_size():
    m = load_script("56_sector_ranking.py")
    tic = np.arange(100_000, 300_000)
    a = m.in_sample(tic, 0.15)
    assert abs(a.mean() - 0.15) < 0.01 and (a == m.in_sample(tic, 0.15)).all()
    assert m.in_sample(tic, 1.0).all() and not (a & ~m.in_sample(tic, 0.3)).any()     # a larger share keeps the smaller one
