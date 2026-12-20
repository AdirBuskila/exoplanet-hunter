# AI-assisted (Claude): tests for the check of the physics head against a simple fit (17 Dec 2026).
import numpy as np
import pytest

from transit_hunter.baseline import default_durations
from transit_hunter.physics_check import compare, head_depth, refine_fit, rel_error, simple_fit
from transit_hunter.vetting import trapezoid

CAD = 10 / 1440


def dip(t0=3.0, dur=0.15, depth=8.0, noise=1.0, seed=0):
    t = np.arange(1024) * CAD
    return np.random.default_rng(seed).normal(0, noise, 1024) + trapezoid(t, t0, depth, dur, 0.02)


def test_simple_fit_recovers_a_strong_dip():
    f = simple_fit(dip(), np.ones(1024), CAD, default_durations(CAD))
    assert f["t0"] == pytest.approx(3.0, abs=0.01)
    assert f["dur"] == pytest.approx(0.15, rel=0.15)
    assert f["depth"] == pytest.approx(8.0, rel=0.15)


def test_simple_fit_can_find_a_dip_shorter_than_every_box():
    f = simple_fit(dip(dur=0.045, depth=15), np.ones(1024), CAD, default_durations(CAD))
    assert f["dur"] == pytest.approx(0.045, rel=0.25)


def test_refine_fit_corrects_a_rough_start_and_ignores_missing_points():
    x, valid = dip(), np.ones(1024)
    valid[425:430] = 0
    x[valid == 0] = 0                                   # missing points are zero in the model's input
    f = refine_fit(x, valid, CAD, 3.03, 0.1)
    assert f["t0"] == pytest.approx(3.0, abs=0.01)
    assert f["dur"] == pytest.approx(0.15, rel=0.15)


def test_fit_without_enough_points_returns_the_guess():
    f = refine_fit(np.zeros(1024), np.zeros(1024), CAD, 2.0, 0.1)
    assert f == dict(t0=2.0, dur=0.1, depth=0.0)


def test_head_depth_is_near_the_area_ratio_and_grows_with_the_planet():
    d = head_depth(dict(rp=np.array([0.05, 0.1]), b=np.array([0.0, 0.0]), dur=np.array([0.2, 0.2])), CAD)
    assert d[0] == pytest.approx(0.05 ** 2 * 1.2, rel=0.1)   # limb darkening: the centre of the star is brighter
    assert d[1] > 3.5 * d[0]


def test_compare_gives_negative_difference_when_the_reference_is_better():
    rng = np.random.default_rng(1)
    good, bad = rng.uniform(0, 0.1, (5, 200)), rng.uniform(0.2, 0.4, (1, 200))
    r = compare({"head": good, "fit": bad}, np.arange(200) // 2, n_boot=200)
    assert r["fit"]["diff"] < 0 and r["fit"]["diff_hi"] < 0
    assert r["head"]["lo"] <= r["head"]["error"] <= r["head"]["hi"]
    assert r["head"]["diff"] == 0


def test_rel_error():
    assert rel_error([1.1, 0.5], [1.0, 1.0]) == pytest.approx([0.1, 0.5])


# AI-assisted (Claude), 20 Dec: script 42 on other networks (run 20's repaired head needs the noise level)
def test_script42_cache_per_model_set():
    from conftest import load_script
    s42 = load_script("42_physics_head_check.py", "s42")
    assert s42.cache_for(None) == s42.CACHE
    c = s42.cache_for("results/kaggle/2026-12-19/outputs/unet_detloc_noise_s*")
    assert c.name == "physics_check_unet_detloc_noise_s.npz" and c != s42.CACHE


def test_script42_hands_the_noise_to_a_depth_in_noise_head():
    import torch
    from conftest import load_script
    from transit_hunter.model import build_model
    s42 = load_script("42_physics_head_check.py", "s42")
    torch.manual_seed(0)
    new = build_model("unet", depth_in_noise=True).eval()
    old = build_model("unet").eval()
    x = np.random.default_rng(0).normal(size=(3, 2, 1024)).astype(np.float32)
    x[:, 1] = 1.0
    ph, win = s42.read_heads([("new", new), ("old", old)], x, np.array([1e-3, 2e-3, 4e-3]))
    assert win.shape == (2, 3) and ph["rp"].shape == (2, 3)
    assert np.isfinite(ph["rp"]).all()                 # without the noise, the repaired head would give NaN
    raw = ph["rp"][0] ** 2 / np.array([1e-3, 2e-3, 4e-3])   # rp^2 / sigma: the same network output in noise units
    assert np.all(raw > 0)
