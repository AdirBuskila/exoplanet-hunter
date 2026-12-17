# AI-assisted (Claude): tests for the context test and the analysis of missed dips (17 Dec 2026).
import numpy as np
import pytest

from transit_hunter.context_use import dip_features, effects, reverse_far, shuffle_far, strongest_dip


def test_shuffle_far_keeps_the_neighbourhood_and_the_gaps_and_every_value():
    rng = np.random.default_rng(0)
    x = rng.normal(size=1000).astype(np.float32)
    valid = np.ones(1000, np.float32)
    valid[100:130] = 0
    x[valid == 0] = 0
    out = shuffle_far(x, valid, centre=500, half=50, rng=rng)
    assert np.array_equal(out[450:551], x[450:551])
    assert np.all(out[100:130] == 0)
    assert np.array_equal(np.sort(out), np.sort(x))
    assert (out[:450] != x[:450]).mean() > 0.8
    assert out.dtype == x.dtype


def test_shuffle_far_destroys_slow_waves():
    rng = np.random.default_rng(1)
    x = np.sin(np.arange(1024) / 20)
    out = shuffle_far(x, np.ones(1024), centre=512, half=30, rng=rng)
    far = np.r_[0:482, 543:1024]
    assert np.corrcoef(x[far][:-1], x[far][1:])[0, 1] > 0.9
    assert abs(np.corrcoef(out[far][:-1], out[far][1:])[0, 1]) < 0.2


def test_shuffle_far_without_a_limit_changes_nothing():
    x = np.arange(10.0)
    assert np.array_equal(shuffle_far(x, np.ones(10), 5, None, np.random.default_rng(0)), x)


def test_strongest_dip_finds_the_box():
    x = np.random.default_rng(2).normal(size=1024)
    x[300:330] -= 3
    assert abs(strongest_dip(x, 1 / 144) - 315) <= 3


def test_dip_features_measure_slow_noise_depth_left_gaps_and_edge():
    rng = np.random.default_rng(3)
    n, mask = 1024, np.zeros(1024)
    mask[500:524] = 1
    white = rng.normal(size=n)
    dip = white - 2.0 * mask
    valid = np.ones(n)
    f = dip_features(dip, valid, mask, depth_sigma=2.0)
    assert f["slow_noise"] == pytest.approx(1, abs=0.3)
    assert f["depth_left"] == pytest.approx(1, abs=0.3)
    assert f["missing"] == 0 and f["edge"] == 500
    slow = white + 1.5 * np.sin(np.arange(n) / 25) - 2.0 * mask
    valid[512:524] = 0
    g = dip_features(slow, valid, mask, depth_sigma=2.0)
    assert g["slow_noise"] > 2
    assert g["missing"] == pytest.approx(0.5)


def test_effects_finds_the_feature_that_matters_and_not_the_other():
    rng = np.random.default_rng(4)
    n = 3000
    X = rng.normal(size=(n, 2))
    found = rng.random(n) < 1 / (1 + np.exp(-(1 + 1.0 * X[:, 0])))
    e = effects(X, found, tic=np.arange(n) // 3, n_boot=100)
    assert e[0][0] == pytest.approx(1.0, abs=0.25) and e[0][1] > 0.5
    assert e[1][1] < 0 < e[1][2]


def test_context_table_sees_which_network_needs_the_context():
    from conftest import load_script
    script = load_script("41_context_use.py")
    rng = np.random.default_rng(5)
    n = 3000
    y, tic, snr = (np.arange(n) % 2).astype(float), np.arange(n) // 10, np.full(n, 8.0)
    good, poor = 3 * y + rng.normal(size=n), 1.5 * y + rng.normal(size=n)
    base, draws = script.context_table({"needs": np.stack([[good, poor]]), "ignores": np.stack([[good, good]])}, y, snr, tic, n_boot=50)
    assert base["needs"][0] - base["needs"][1] > 0.3
    assert base["ignores"][0] == base["ignores"][1]
    assert draws["needs"].shape == (50, 2) and np.all(draws["needs"][:, 0] > draws["needs"][:, 1])


def test_reverse_far_makes_the_same_seams_but_keeps_the_waves():
    x = np.sin(np.arange(1024) / 20)
    valid = np.ones(1024)
    valid[10:20] = 0
    x[10:20] = 0
    out = reverse_far(x, valid, centre=400, half=30)
    assert np.array_equal(out[370:431], x[370:431]) and np.all(out[10:20] == 0)
    assert np.array_equal(out[431:], x[431:][::-1])
    assert np.array_equal(np.sort(out), np.sort(x))
    assert np.corrcoef(out[431:-1], out[432:])[0, 1] > 0.9


def test_surviving_depth_is_the_share_of_the_dip_that_cleaning_leaves():
    from transit_hunter.context_use import surviving_depth
    put_in = np.array([0, 0, 0.01, 0.02, 0.01, 0])
    without = np.array([0.5, -0.2, 0.1, np.nan, 0.3, 0.0])      # the star's own light; one missing point
    cleaned = without - 0.75 * put_in
    assert surviving_depth(cleaned, without, put_in, put_in > 0) == pytest.approx(0.75)
    assert np.isnan(surviving_depth(np.full(6, np.nan), without, put_in, put_in > 0))
