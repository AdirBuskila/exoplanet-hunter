# AI-assisted (Claude): tests for the whole-sector search geometry (windows, stitching, inversion, injection).
import numpy as np
import pytest

from transit_hunter.config import PipelineConfig
from transit_hunter.dataset import InjectionDataset, load_binned
from transit_hunter.preprocess import detrend, robust_sigma
from transit_hunter.search import (invert, inject_full, render_window, searched_fraction, stitch,
                                   window_starts)

CFG = PipelineConfig()


def binned(path):
    return load_binned(path, CFG)


def test_render_matches_training(lc_files):
    ds = InjectionDataset([lc_files[0]], CFG, p_inject=0.0, deterministic=True)
    _, flux = binned(lc_files[0])
    for i, (_, start) in enumerate(ds.index):
        d = ds.get_numpy(i)
        x, sigma = render_window(flux, start, CFG)
        assert x.shape == (2, CFG.window) and x.dtype == np.float32
        assert np.allclose(x[0], d["x"], atol=1e-5)
        assert np.array_equal(x[1], d["valid"])
        assert np.isclose(sigma, d["sigma"])


def test_short_light_curve_is_unsearched():
    flux = np.ones(1000)
    starts = window_starts(flux, CFG)
    assert len(starts) == 0
    assert searched_fraction(flux, starts, CFG) == 0.0


def test_tail_is_covered(lc_files):
    _, flux = binned(lc_files[0])
    n = len(flux)
    assert n == 1872
    starts = window_starts(flux, CFG)
    assert starts[-1] == n - CFG.context
    assert list(starts[:-1]) == list(range(0, n - CFG.context + 1, CFG.stride))
    _, cov = stitch(n, starts, np.full((len(starts), CFG.window), 0.3), CFG)
    assert (cov[CFG.pad:n - CFG.pad] > 0).all()
    assert (cov[:CFG.pad] == 0).all() and (cov[n - CFG.pad:] == 0).all()


def test_nan_window_skipped(lc_files):
    _, flux = binned(lc_files[0])
    flux = flux.copy()
    flux[1500:1500 + 140] = np.nan          # > 5% of a 1312-point context
    starts = window_starts(flux, CFG)
    assert 0 in starts                      # context 0..1311 untouched
    assert 512 not in starts and 560 not in starts


def test_stitch_weights():
    n = 2000
    starts = np.array([0, 256])
    probs = np.stack([np.full(CFG.window, 0.2), np.full(CFG.window, 0.8)])
    p, cov = stitch(n, starts, probs, CFG, edge=64)
    mid = CFG.pad + 600                     # interior of both windows
    assert np.isclose(p[mid], 0.5)
    # last 64 steps of window 0 (its edge), interior of window 1
    i = CFG.pad + CFG.window - 10
    assert np.isclose(p[i], (0.5 * 0.2 + 1.0 * 0.8) / 1.5)
    assert np.isnan(p[0]) and cov[0] == 0


def test_invert_removes_dip():
    rng = np.random.default_rng(1)
    flux = 1 + rng.normal(0, 1e-3, 2000)
    flux[1000:1024] -= 5e-3                 # 5-sigma box dip
    flux[50] = np.nan
    inv = invert(flux)
    assert np.isnan(inv[50])
    rel = detrend(inv, 289)
    sig = robust_sigma(rel)
    assert np.nanmin(rel[1000:1024]) / sig > 2       # the dip is now a bump
    assert np.nanmax(rel[1000:1024]) / sig > 4
    assert np.isclose(np.nanstd(inv), np.nanstd(flux), rtol=0.01)
    assert np.isclose(np.nanmedian(inv), np.nanmedian(flux))


def test_inject_full_in_covered_data(lc_files):
    time, flux = binned(lc_files[1])
    starts = window_starts(flux, CFG)
    _, cov = stitch(len(flux), starts, np.zeros((len(starts), CFG.window)), CFG)
    for seed in range(20):
        f, info = inject_full(time, flux, starts, (0.4, 6.0), np.random.default_rng(seed), CFG)
        i = int(np.argmin(np.abs(time - info["t0"])))
        assert cov[i] > 0 and np.isfinite(flux[i])
        assert info["depth"] > 0 and info["snr"] > 0 and not info["fallback"]
        assert np.nanmin(f / flux) < 1
    a = inject_full(time, flux, starts, (0.4, 6.0), np.random.default_rng(3), CFG)[1]
    b = inject_full(time, flux, starts, (0.4, 6.0), np.random.default_rng(3), CFG)[1]
    assert a["t0"] == b["t0"]


def test_inject_full_fallback_star(lc_files):
    time, flux = binned(lc_files[1])
    starts = window_starts(flux, CFG)
    _, info = inject_full(time, flux, starts, None, np.random.default_rng(0), CFG)
    assert info["fallback"] is True


def test_inject_full_nothing_searchable():
    time = np.arange(1000) * CFG.cadence_days
    with pytest.raises(ValueError):
        inject_full(time, np.ones(1000), np.array([], int), None, np.random.default_rng(0), CFG)
