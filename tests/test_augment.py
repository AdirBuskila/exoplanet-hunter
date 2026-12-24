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


# AI-assisted (Claude), 13 Dec: flipped light curves as training negatives and as the per-window false-alarm test.
def test_invert_all_turns_a_dip_into_a_bump(make_lc_file):
    path = make_lc_file(11, depth=0.02)
    cfg = PipelineConfig(p_inject=0.0)
    up = [InjectionDataset([path], cfg, seed=1, deterministic=True).get_numpy(i) for i in range(3)]
    inv = [InjectionDataset([path], cfg, seed=1, deterministic=True, invert_all=True).get_numpy(i) for i in range(3)]
    for a, b in zip(up, inv):
        assert b["y"] == 0 and b["mask"].sum() == 0
        ok = np.isfinite(a["x"]) & np.isfinite(b["x"])
        assert np.corrcoef(a["x"][ok], b["x"][ok])[0, 1] < -0.9
    assert min(a["x"].min() for a in up) < -5 and max(b["x"].max() for b in inv) > 5   # the dip is now a bump


def test_neg_invert_never_touches_injected_windows(lc_files):
    base = PipelineConfig(p_inject=1.0, p_flare=0.0, p_spot=0.0)
    a = InjectionDataset(lc_files, base, seed=8, augment=True).get_numpy(0)
    b = InjectionDataset(lc_files, PipelineConfig(p_inject=1.0, p_flare=0.0, p_spot=0.0, p_neg_invert=1.0),
                         seed=8, augment=True).get_numpy(0)
    assert np.array_equal(a["x"], b["x"], equal_nan=True) and a["y"] == b["y"] == 1


def test_neg_invert_matches_the_eval_flip(lc_files):
    cfg = PipelineConfig(p_inject=0.0, p_flare=0.0, p_spot=0.0, p_flip=0.0, p_neg_invert=1.0)
    for i in range(4):
        a = InjectionDataset(lc_files, cfg, seed=9, deterministic=True, augment=True).get_numpy(i)
        b = InjectionDataset(lc_files, cfg, seed=9, deterministic=True, invert_all=True).get_numpy(i)
        assert np.allclose(a["x"], b["x"], equal_nan=True) and a["y"] == 0


def test_inverted_fpr():
    from transit_hunter.train import inverted_fpr
    rng = np.random.default_rng(0)
    test = rng.normal(size=10000)
    y = np.zeros(10000)
    assert abs(inverted_fpr(rng.normal(size=10000), test, y) - 0.01) < 0.004   # same noise -> ~1%
    assert inverted_fpr(rng.normal(size=10000) + 3, test, y) > 0.4             # flipped noise looks like transits


# AI-assisted (Claude), 16 Dec: longer training transits (p_wide_rho)
def test_wide_rho_gives_long_transits_in_training_only(lc_files):
    import pandas as pd
    from transit_hunter.dataset import tic_of
    stars = pd.DataFrame([dict(tic=tic_of(p), radius=0.3, mass=0.3) for p in lc_files])     # density 11 x solar

    def hours(p_wide, augment=True):
        cfg = PipelineConfig(p_inject=1.0, p_flare=0.0, p_spot=0.0, p_flip=0.0, p_wide_rho=p_wide)
        ds = InjectionDataset(lc_files, cfg, seed=3, star_table=stars, augment=augment, deterministic=not augment)
        out = []
        for epoch in range(1 if not augment else 12):
            ds.set_epoch(epoch)
            out += [ds.get_numpy(i)["params"][1] * 24 for i in range(len(ds))]
        return np.array(out)

    narrow, wide = hours(0.0), hours(1.0)
    assert np.median(wide) > 1.8 * np.median(narrow) and wide.max() > 12 > narrow.max()
    assert np.array_equal(hours(0.0, augment=False), hours(1.0, augment=False))      # validation and test sets do not change


# AI-assisted (Claude), 24 Dec: two transits in one training window (p_second_transit)
def _second_ds(lc_files, p_second, augment=True, **kw):
    import pandas as pd
    from transit_hunter.dataset import tic_of
    stars = pd.DataFrame([dict(tic=tic_of(p), radius=0.3, mass=0.3) for p in lc_files])
    cfg = PipelineConfig(p_inject=1.0, p_flare=0.0, p_spot=0.0, p_second_transit=p_second, **kw)
    return InjectionDataset(lc_files, cfg, seed=3, star_table=stars, augment=augment, deterministic=not augment)


def _runs(mask):
    return int((np.diff(np.concatenate(([0], mask))) > 0).sum())


def test_second_transit_is_marked_and_the_first_one_keeps_its_numbers(lc_files):
    ds = _second_ds(lc_files, 1.0, p_flip=0.5)
    for i in range(len(ds)):
        d = ds.get_numpy(i)
        assert _runs(d["mask"]) == 2 and _runs(d["mask_main"]) == 1 and (d["mask"] >= d["mask_main"]).all()
        x = np.arange(len(d["mask"]))
        main, other = d["mask_main"] > 0, (d["mask"] > 0) & (d["mask_main"] == 0)
        assert abs(x[main].mean() / (len(x) - 1) - d["params"][2]) < 0.01                 # t0 belongs to the first
        assert abs(x[main].mean() - x[other].mean()) * ds.cfg.cadence_days > 0.99         # at least a day apart


def test_second_transit_is_really_in_the_light_curve(lc_files):
    ds = _second_ds(lc_files, 1.0, p_flip=0.0)
    ds.snr_floor = 60.0                                   # both dips grow together
    deep = [d for d in (ds.get_numpy(i) for i in range(len(ds))) if d["snr"] > 40]
    assert deep
    for d in deep:
        other = (d["mask"] > 0) & (d["mask_main"] == 0) & (d["valid"] > 0)
        assert np.median(d["x"][other]) < -0.5


def test_second_transit_off_or_in_evaluation_changes_nothing(lc_files):
    for a, b in ((_second_ds(lc_files, 0.0), _second_ds(lc_files, 0.0, second_min_gap_d=3.0)),
                 (_second_ds(lc_files, 0.0, augment=False), _second_ds(lc_files, 1.0, augment=False))):
        for i in range(len(a)):
            u, v = a.get_numpy(i), b.get_numpy(i)
            assert np.array_equal(u["x"], v["x"]) and np.array_equal(u["mask"], v["mask"])
            assert np.array_equal(u["mask"], u["mask_main"])
