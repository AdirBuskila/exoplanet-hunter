# AI-assisted (Claude): tests of the synthetic flares/spots and the training-time dataset options.
import numpy as np

from transit_hunter.augment import davenport_flare, point_noise, random_spots
from transit_hunter.config import PipelineConfig
from transit_hunter.dataset import InjectionDataset


def test_flare_shape():
    t = np.linspace(-0.1, 0.3, 4000)
    f = davenport_flare(t, 0.0, 0.01, 2.0)
    assert np.isclose(f.max(), 2.0, rtol=2e-2) and abs(t[np.argmax(f)]) < 1e-3
    assert (f >= 0).all() and f[t < -0.01].max() == 0          # nothing before the rise
    assert f[t > 0].sum() > 3 * f[t < 0].sum()                  # fast rise, slow decay


def test_point_noise_ignores_trends():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 10, 3000)
    f = 1 + 0.01 * np.sin(t) + rng.normal(0, 1e-3, t.size)
    assert abs(point_noise(f) - 1e-3) < 1e-4
    s = random_spots(rng, t, 1e-3)
    assert s.shape == t.shape and np.all(s > 0.9)


def test_augmented_dataset(lc_files):
    cfg = PipelineConfig(p_flare=1.0, p_spot=1.0)
    ds = InjectionDataset(lc_files, cfg, seed=2, augment=True)
    items = [ds.get_numpy(i) for i in range(len(ds))]
    assert all(d["flare"] and d["spots"] for d in items)
    assert all(np.isfinite(d["x"]).all() for d in items)
    for d in items:   # flares never create in-transit labels
        if d["y"] == 0:
            assert d["mask"].sum() == 0


def test_snr_curriculum_raises_faint_transits(lc_files):
    cfg = PipelineConfig(p_inject=1.0)
    ds = InjectionDataset(lc_files, cfg, seed=3, deterministic=True)
    base = np.array([ds.get_numpy(i)["snr"] for i in range(len(ds))])
    ds.snr_floor = 20.0
    raised = np.array([ds.get_numpy(i)["snr"] for i in range(len(ds))])
    capped = np.array([ds.get_numpy(i)["params"][3] >= cfg.max_rp_rs * 0.999 for i in range(len(ds))])
    assert (raised >= base - 1e-3).all()
    assert ((raised >= 20.0 * 0.95) | capped | (base >= 20)).all()


def test_flip_moves_t0(lc_files):
    cfg = PipelineConfig(p_inject=1.0, p_flip=1.0, p_flare=0.0, p_spot=0.0)
    a = InjectionDataset(lc_files, cfg, seed=4, deterministic=True).get_numpy(0)
    b = InjectionDataset(lc_files, cfg, seed=4, deterministic=True, augment=True).get_numpy(0)
    assert np.allclose(a["x"][::-1], b["x"]) and np.isclose(a["params"][2], 1 - b["params"][2])


def test_spots_and_flares_stay_physical_on_very_noisy_stars():
    # Faint stars can have 25% relative noise; spot and flare sizes must not scale without limit
    # (an amplitude > 1 made 1 + A sin() cross zero and the detrended flux blow up, 29 Nov 2026).
    from transit_hunter.augment import random_flares
    rng = np.random.default_rng(5)
    t = np.linspace(0, 9, 1300)
    for _ in range(200):
        s = random_spots(rng, t, noise=0.25)
        assert s.min() > 0.85 and s.max() < 1.15
        assert random_flares(rng, t, noise=0.25).max() <= 1.0 + 1e-9
