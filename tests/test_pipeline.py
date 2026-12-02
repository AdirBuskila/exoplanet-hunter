# AI-assisted (Claude): offline tests on synthetic light curves (no network needed).
import numpy as np
import pandas as pd
import pytest

from transit_hunter.baseline import box_search, default_durations, recall_at_fpr, roc_auc
from transit_hunter.catalog import known_transit_mask
from transit_hunter.config import PipelineConfig
from transit_hunter.dataset import InjectionDataset, split_by_star
from transit_hunter.inject import TransitParams, inject, sample_transit_params, transit_model
from transit_hunter.preprocess import bin_to_grid, clean, detrend, fill_small_gaps, normalize, robust_sigma

from conftest import CAD2, fake_lc


def test_robust_sigma_matches_std_for_gaussian():
    x = np.random.default_rng(0).normal(0, 2.0, 200_000)
    assert robust_sigma(x) == pytest.approx(2.0, rel=0.02)


def test_clean_keeps_dips_and_removes_flares():
    rng = np.random.default_rng(1)
    t, f = fake_lc(rng, trend=False)
    f[100] = 1.05          # flare-like spike
    f[200:260] -= 0.01     # transit-like dip
    t2, f2 = clean(t, f)
    assert t[100] not in t2
    assert np.isin(t[200:260], t2).all()


def test_bin_to_grid_uniform_and_gap_is_nan():
    t = np.concatenate([np.arange(0, 1, CAD2), np.arange(2, 3, CAD2)])
    grid, b = bin_to_grid(t, np.ones_like(t), 10 / 1440)
    assert np.allclose(np.diff(grid), 10 / 1440)
    assert np.isnan(b).sum() == pytest.approx(144, abs=2)   # the missing day
    assert np.nanmax(np.abs(b - 1)) < 1e-12


def test_fill_small_gaps_only_fills_short_runs():
    f = np.ones(100)
    f[10:13] = np.nan
    f[50:70] = np.nan
    out = fill_small_gaps(f, max_gap=6)
    assert np.isfinite(out[10:13]).all() and np.isnan(out[50:70]).all()


def test_transit_depth_and_duration():
    p = TransitParams(t0=5.0, rp=0.1, a_rs=50.0, b=0.2, period=100.0, u1=0.0, u2=0.0)
    t = np.linspace(4, 6, 4001)
    m = transit_model(t, p)
    assert 1 - m.min() == pytest.approx(0.01, rel=1e-3)            # no limb darkening: depth = rp^2
    measured = (m < 1 - 1e-9).sum() * (t[1] - t[0])
    assert measured == pytest.approx(p.duration, rel=0.02)


def test_sampled_params_are_physical():
    rng = np.random.default_rng(2)
    for _ in range(500):
        p = sample_transit_params(rng, 0.0, 1.0)
        assert 0 <= p.t0 <= 1 and p.b < p.a_rs
        assert 1.0 / 24 < p.duration < 2.0                          # between 1 hour and 2 days


def test_detrend_removes_trend_but_keeps_transit():
    rng = np.random.default_rng(3)
    t, f = fake_lc(rng, noise=2e-4)
    p = TransitParams(t0=t[t.size // 2], rp=0.1, a_rs=60.0, b=0.1, period=80.0, u1=0.3, u2=0.2)
    f, mask = inject(t, f, p)
    t, f = bin_to_grid(t, f, 10 / 1440)
    rel = detrend(f, round(2.0 / (10 / 1440)))
    in_tr = np.abs(t - p.t0) < p.duration / 4
    assert np.median(rel[in_tr]) == pytest.approx(-0.011, abs=0.003)   # dip preserved
    assert abs(np.median(rel[~in_tr])) < 3e-4                           # trend gone


def test_box_search_finds_injected_transit():
    rng = np.random.default_rng(4)
    x = rng.normal(0, 1, 1024)
    x[500:540] -= 2.0
    snr, centre, dur = box_search(x, default_durations(10 / 1440))
    assert snr > 8 and abs(centre - 520) < 15 and 25 <= dur <= 60
    assert box_search(rng.normal(0, 1, 1024), default_durations(10 / 1440))[0] < 6


def test_known_transit_mask_periodic_and_single():
    t = np.arange(0, 30, 0.01)
    rows = pd.DataFrame(dict(epoch_btjd=[1.0, 20.0], period=[5.0, np.nan], duration_days=[0.2, 0.3]))
    m = known_transit_mask(t, rows)
    assert m[np.argmin(np.abs(t - 6.0))] and m[np.argmin(np.abs(t - 11.0))] and m[np.argmin(np.abs(t - 20.0))]
    assert not m[np.argmin(np.abs(t - 8.5))]


def test_metrics():
    assert roc_auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert roc_auc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5
    rng = np.random.default_rng(5)
    s = np.concatenate([rng.normal(0, 1, 5000), rng.normal(5, 1, 5000)])
    y = np.concatenate([np.zeros(5000), np.ones(5000)])
    assert recall_at_fpr(s, y, 0.01) > 0.98


def test_split_by_star_has_no_overlap(lc_files):
    s = split_by_star(lc_files, 0.25, 0.25)
    names = [{p.name for p in s[k]} for k in ("train", "val", "test")]
    assert sum(map(len, names)) == len(lc_files) and not (names[0] & names[1]) and not (names[0] & names[2])
    assert len(names[1]) == 2 and len(names[2]) == 2


def test_dataset_items(lc_files):
    cfg = PipelineConfig()
    ds = InjectionDataset(lc_files, cfg, deterministic=True, seed=1)
    assert len(ds) > 0
    item = ds[0]
    assert item["x"].shape == (2, cfg.window) and item["mask"].shape == (cfg.window,)   # flux + valid channel
    assert str(item["x"].dtype) == "torch.float32"
    ys = np.array([float(ds[i]["y"]) for i in range(len(ds))])
    assert 0.3 < ys.mean() < 0.7                                    # about half injected
    a, b = ds.get_numpy(3), ds.get_numpy(3)
    assert np.array_equal(a["x"], b["x"])                           # deterministic
    for i in range(len(ds)):
        d = ds.get_numpy(i)
        assert np.isfinite(d["x"]).all()
        assert robust_sigma(d["x"]) == pytest.approx(1.0, rel=0.05)  # unit noise
        if d["y"] == 0:
            assert d["mask"].sum() == 0 and d["snr"] == 0
        else:
            assert d["mask"].sum() > 0 and d["snr"] > 0 and 0 <= d["params"][2] <= 1


def test_training_dataset_changes_between_epochs(lc_files):
    ds = InjectionDataset(lc_files, deterministic=False, seed=1, p_inject=1.0)
    a = ds.get_numpy(0)["x"].copy()
    ds.set_epoch(1)
    assert not np.array_equal(a, ds.get_numpy(0)["x"])


def test_known_tois_are_excluded(lc_files):
    toi = pd.DataFrame(dict(tic=[1], epoch_btjd=[2000.5], period=[1.0], duration_days=[0.1]))
    full = InjectionDataset(lc_files[:1])
    masked = InjectionDataset(lc_files[:1], toi_table=toi)
    assert len(full) > 0 and len(masked) == 0                       # a transit every day blocks every window


def test_box_baseline_recovers_clear_transits(lc_files):
    ds = InjectionDataset(lc_files, deterministic=True, seed=2)
    durs = default_durations(ds.cfg.cadence_days)
    items = [ds.get_numpy(i) for i in range(len(ds))]
    scores = np.array([box_search(d["x"], durs)[0] for d in items])
    y = np.array([d["y"] for d in items])
    snr = np.array([d["snr"] for d in items])
    clear = (y == 0) | (snr > 10)                                   # empty windows + high-SNR transits
    assert (y[clear] == 1).sum() >= 3
    assert roc_auc(scores[clear], y[clear]) > 0.97
    # the box score should track the expected SNR for clear transits
    assert np.all(scores[(y == 1) & (snr > 10)] > 0.5 * snr[(y == 1) & (snr > 10)])
