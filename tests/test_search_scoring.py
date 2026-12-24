# AI-assisted (Claude): tests for scoring light curves with the cross-fitted models (leakage guard included).
import json

import numpy as np
import pytest
import torch
from torch import nn

from transit_hunter.config import PipelineConfig
from transit_hunter.dataset import load_binned
from transit_hunter.model import build_model
from transit_hunter.search import Member, allowed_members, load_members, score_windows, search_light_curve

CFG = PipelineConfig()
CPU = torch.device("cpu")


def save_member(models_dir, name, fold, temperature=1.5, seed=0):
    torch.manual_seed(seed)
    m = build_model("unet", detach_locator=True)
    d = models_dir / name
    d.mkdir(parents=True)
    torch.save({"model": "unet", "model_kw": {"detach_locator": True}, "state_dict": m.state_dict()}, d / "model.pt")
    (d / "config.json").write_text(json.dumps({"model": "unet", "crossfit_fold": fold}))
    (d / "metrics.json").write_text(json.dumps({"temperature": temperature}))
    return d


class Stub(nn.Module):
    """Returns a fixed window logit and per-step logit, no physics head."""

    def __init__(self, logit):
        super().__init__()
        self.logit = logit

    def forward(self, x):
        b, _, t = x.shape
        return dict(seg=torch.full((b, t), self.logit), window=torch.full((b,), self.logit), phys=None)


def stub_members(folds):
    return [Member(f"cf_f{k}_s0", k, 1.0, Stub(0.0)) for k in folds]


def test_allowed_members_by_fold():
    members = stub_members(range(5))
    folds = {11: 0, 12: 3}
    assert [m.fold for m in allowed_members(11, folds, members)] == [0]
    assert [m.fold for m in allowed_members(12, folds, members)] == [3]
    assert len(allowed_members(99, folds, members)) == 5


def test_allowed_members_refuses_empty_fold():
    members = stub_members([0, 1, 3, 4])
    with pytest.raises(RuntimeError):
        allowed_members(5, {5: 2}, members)


def test_load_members(tmp_path):
    save_member(tmp_path, "cf_f0_s0", 0, 1.5)
    save_member(tmp_path, "cf_f3_s1", 3, 2.0)
    ms = load_members(tmp_path, CPU)
    assert [(m.name, m.fold, m.temperature) for m in ms] == [("cf_f0_s0", 0, 1.5), ("cf_f3_s1", 3, 2.0)]
    assert not ms[0].model.training


@pytest.mark.parametrize("name", ["cf_f1_s0", "cf_inv_f1_s0"])   # 15 Dec: the cf_inv names too
def test_load_members_name_mismatch(tmp_path, name):
    save_member(tmp_path, name, 2)
    with pytest.raises(ValueError):
        load_members(tmp_path, CPU)


def test_score_windows_temperature():
    xs = np.zeros((3, 2, CFG.window), np.float32)
    r = score_windows(xs, [Member("a", 0, 2.0, Stub(2.0))], CPU)
    assert np.allclose(r["prob_mean"], 1 / (1 + np.exp(-1.0)))
    assert np.allclose(r["seg_mean"], 1 / (1 + np.exp(-2.0)))      # per-step: no temperature
    assert r["phys"] is None
    r2 = score_windows(xs, [Member("a", 0, 1.0, Stub(0.0)), Member("b", 0, 1.0, Stub(4.0))], CPU)
    assert np.all(r2["prob_std"] > 0)
    assert r2["seg_mean"].shape == (3, CFG.window)


def test_search_light_curve_shapes(tmp_path, make_lc_file):
    save_member(tmp_path / "m", "cf_f0_s0", 0)
    members = load_members(tmp_path / "m", CPU)
    time, flux = load_binned(make_lc_file(5, depth=0.01), CFG)
    r = search_light_curve(time, flux, members, CPU, CFG)
    assert len(r["step_prob"]) == len(flux) and r["step_prob"].dtype == np.float16
    assert 0 < r["searched_frac"] <= 1
    assert len(r["starts"]) == len(r["prob_mean"]) == len(r["t_start"]) == len(r["phys"]["rp"])
    assert np.isclose(r["t_start"][0], time[r["starts"][0] + CFG.pad])
    assert r["n_models"] == 1


def test_search_light_curve_unsearchable():
    members = [Member("a", 0, 1.0, Stub(0.0))]
    flux = np.ones(500)
    r = search_light_curve(np.arange(500.0), flux, members, CPU, CFG)
    assert r["searched_frac"] == 0 and len(r["starts"]) == 0 and np.isnan(r["step_prob"].astype(float)).all()


# ---------------------------------------------------------------- the search job (run_search)
import pandas as pd

from transit_hunter.dataset import FOLD_CSV_NAME, write_folds
from transit_hunter.search import run_search
from transit_hunter.targets import COLUMNS


def search_fixture(tmp_path, make_lc_file):
    lcs = [make_lc_file(t, depth=0.02 if t == 2 else 0.0) for t in range(1, 7)]
    cat = tmp_path / "cat"
    cat.mkdir()
    rows = [dict(tic=t, sector=99, teff=3300, radius=0.3 if t != 6 else np.nan, logg=4.9, mass=0.3, tmag=12,
                 is_toi=False, is_ctoi=False, is_known_planet=False, is_eb=t == 5, has_deep_dip=t == 6)
            for t in range(1, 7)]
    pd.DataFrame(rows, columns=COLUMNS).to_csv(cat / "mdwarf_targets.csv", index=False)
    write_folds({1: 0, 2: 1, 3: 2, 4: 3}, cat / FOLD_CSV_NAME)
    models = tmp_path / "models"
    for k in range(5):
        save_member(models, f"cf_f{k}_s0", k, seed=k)
    return lcs[0].parent, cat, models


def run_search_ok(lc_dir, cat, models, out, **kw):
    """run_search with the fold table's own hash as the expected one (fixture models record none)."""
    from transit_hunter.dataset import file_sha256
    return run_search(lc_dir, cat, models, out, expected_fold_sha=file_sha256(cat / FOLD_CSV_NAME),
                      log=lambda *_: None, **kw)


def test_run_search_writes_outputs(tmp_path, make_lc_file):
    lc_dir, cat, models = search_fixture(tmp_path, make_lc_file)
    out = tmp_path / "out"
    summ = run_search_ok(lc_dir, cat, models, out)
    assert summ["light_curves"] == 6
    st = json.loads((out / "settings.json").read_text())
    assert st["seed"] == 2026 and st["pipeline"] == {}
    for v in ("real", "inverted", "injected"):
        lcs = pd.read_csv(out / v / "lightcurves.csv")
        assert len(lcs) == 6
        other = lcs[lcs["tic"].isin([5, 6])]
        assert (other["n_models"] == 5).all() and (other["group"] == "all15").all()
        clean = lcs[lcs["tic"].isin([1, 2, 3, 4])]
        assert (clean["n_models"] == 1).all() and (clean["group"] == "clean").all()
        steps = np.load(out / v / "steps.npz")
        assert steps["offset"][-1] + steps["n"][-1] == len(steps["prob"])
        assert steps["prob"].dtype == np.float16
        win = pd.read_csv(out / v / "windows.csv.gz")
        assert {"lc_id", "tic", "sector", "start", "t_start", "prob_mean", "prob_std", "rp", "b", "dur",
                "t0"} <= set(win.columns)
        assert len(win) > 0
    inj = pd.read_csv(out / "injected" / "injections.csv")
    assert len(inj) == 6 and bool(inj.loc[inj["tic"] == 6, "fallback"].iloc[0])
    run_search_ok(lc_dir, cat, models, tmp_path / "out2", variants=("injected",))
    pd.testing.assert_frame_equal(inj, pd.read_csv(tmp_path / "out2" / "injected" / "injections.csv"))


def test_run_search_refuses_leak(tmp_path, make_lc_file):
    lc_dir, cat, models = search_fixture(tmp_path, make_lc_file)
    cfg = models / "cf_f0_s0" / "config.json"
    cfg.write_text(json.dumps({"model": "unet", "crossfit_fold": 1}))
    with pytest.raises(ValueError):
        run_search_ok(lc_dir, cat, models, tmp_path / "out")
    assert not (tmp_path / "out" / "real").exists()


def test_run_search_refuses_missing_fold(tmp_path, make_lc_file):
    lc_dir, cat, models = search_fixture(tmp_path, make_lc_file)
    import shutil
    shutil.rmtree(models / "cf_f2_s0")
    with pytest.raises(RuntimeError, match="no model"):
        run_search_ok(lc_dir, cat, models, tmp_path / "out")
    assert not (tmp_path / "out" / "real").exists()


def test_members_pipeline_settings(tmp_path):
    from transit_hunter.search import members_pipeline
    for k in range(2):
        d = save_member(tmp_path, f"cf_f{k}_s0", k)
        (d / "config.json").write_text(json.dumps({"crossfit_fold": k, "pipeline": {"max_nan_frac": 0.25}}))
    cfg = members_pipeline(load_members(tmp_path, CPU))
    assert cfg.max_nan_frac == 0.25 and cfg.window == CFG.window
    (tmp_path / "cf_f1_s0" / "config.json").write_text(json.dumps({"crossfit_fold": 1}))
    with pytest.raises(ValueError):
        members_pipeline(load_members(tmp_path, CPU))


def test_run_search_uses_models_pipeline(tmp_path, make_lc_file):
    lc_dir, cat, models = search_fixture(tmp_path, make_lc_file)
    gappy = make_lc_file(7)
    d = np.load(gappy)
    t, f = d["time"], d["flux"].copy()
    keep = ((t - t[0]) % 1.0) > 0.1               # a 2.4 h gap every day (~10% missing)
    np.savez_compressed(gappy, **{**{k: d[k] for k in d.files}, "time": t[keep], "flux": f[keep]})
    tg = pd.read_csv(cat / "mdwarf_targets.csv")
    tg = pd.concat([tg, tg.iloc[[0]].assign(tic=7)], ignore_index=True)
    tg.to_csv(cat / "mdwarf_targets.csv", index=False)
    run_search_ok(lc_dir, cat, models, tmp_path / "a", variants=("real",))
    for k in range(5):
        (models / f"cf_f{k}_s0" / "config.json").write_text(
            json.dumps({"crossfit_fold": k, "pipeline": {"max_nan_frac": 0.25}}))
    run_search_ok(lc_dir, cat, models, tmp_path / "b", variants=("real",))
    frac = lambda p: pd.read_csv(p / "real" / "lightcurves.csv").set_index("tic").loc[7, "searched_frac"]
    assert frac(tmp_path / "a") == 0 and frac(tmp_path / "b") > 0.5


def test_run_search_refuses_changed_fold_table(tmp_path, make_lc_file):
    from transit_hunter.dataset import file_sha256
    lc_dir, cat, models = search_fixture(tmp_path, make_lc_file)
    good = file_sha256(cat / FOLD_CSV_NAME)
    for k in range(5):        # models that recorded the table they trained with
        p = models / f"cf_f{k}_s0" / "config.json"
        p.write_text(json.dumps({**json.loads(p.read_text()), "fold_sha256": good}))
    run_search(lc_dir, cat, models, tmp_path / "ok", variants=("real",), log=lambda *_: None)
    write_folds({1: 1, 2: 0, 3: 2, 4: 3}, cat / FOLD_CSV_NAME)        # stars 1 and 2 swapped folds
    with pytest.raises(RuntimeError):
        run_search(lc_dir, cat, models, tmp_path / "bad", variants=("real",), log=lambda *_: None)
    assert not (tmp_path / "bad" / "real").exists()


def test_run_search_expected_hash_for_old_models(tmp_path, make_lc_file):
    from transit_hunter.dataset import file_sha256
    lc_dir, cat, models = search_fixture(tmp_path, make_lc_file)      # members have no fold_sha256
    with pytest.raises(RuntimeError):
        run_search(lc_dir, cat, models, tmp_path / "a", variants=("real",), log=lambda *_: None)
    run_search(lc_dir, cat, models, tmp_path / "b", variants=("real",), log=lambda *_: None,
               expected_fold_sha=file_sha256(cat / FOLD_CSV_NAME))
    with pytest.raises(RuntimeError):
        run_search(lc_dir, cat, models, tmp_path / "c", variants=("real",), log=lambda *_: None,
                   expected_fold_sha="0" * 64)


def test_windows_keep_full_time_precision(tmp_path, make_lc_file):
    from transit_hunter.dataset import file_sha256
    lc_dir, cat, models = search_fixture(tmp_path, make_lc_file)
    for f in lc_dir.glob("TIC*_SPOC.npz"):                     # move the data to BTJD ~4183
        d = dict(np.load(f))
        d["time"] = d["time"] + 2183.4567891
        np.savez_compressed(f, **d)
    run_search(lc_dir, cat, models, tmp_path / "o", variants=("real",), log=lambda *_: None,
               expected_fold_sha=file_sha256(cat / FOLD_CSV_NAME))
    win = pd.read_csv(tmp_path / "o" / "real" / "windows.csv.gz")
    lcs = pd.read_csv(tmp_path / "o" / "real" / "lightcurves.csv")
    r = win.iloc[0]
    time, _ = load_binned(lc_dir / lcs.set_index("lc_id").loc[r["lc_id"], "file"], CFG)
    assert abs(r["t_start"] - time[int(r["start"]) + CFG.pad]) < 1e-6


# AI-assisted (Claude), 17 Dec: a stopped CPU search continues inside a variant
def test_stopped_search_continues_and_gives_the_same_result(tmp_path, make_lc_file, monkeypatch):
    import transit_hunter.search as S
    lc_dir, cat, models = search_fixture(tmp_path, make_lc_file)[:3]
    kw = dict(variants=("real", "injected"), chunk=1)
    run_search_ok(lc_dir, cat, models, tmp_path / "whole", **kw)
    real_many, calls = S.search_many, []

    def stops(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt                      # the run ended here
        return real_many(*a, **k)

    monkeypatch.setattr(S, "search_many", stops)
    parts = dict(parts_dir=tmp_path / "parts", **kw)
    with pytest.raises(KeyboardInterrupt):
        run_search_ok(lc_dir, cat, models, tmp_path / "split", **parts)
    assert len(list((tmp_path / "parts").glob("*.pkl"))) == 2
    run_search_ok(lc_dir, cat, models, tmp_path / "split", **parts)
    total = len(calls) - 1                               # the interrupted call is done again, the two finished ones are not
    assert total == len(list((tmp_path / "parts").glob("*.pkl")))
    for v in ("real", "injected"):
        a, b = (np.load(tmp_path / o / v / "steps.npz")["prob"] for o in ("whole", "split"))
        assert np.array_equal(a, b, equal_nan=True)
        a, b = ((tmp_path / o / v / "lightcurves.csv").read_text() for o in ("whole", "split"))
        assert a == b


def test_saved_parts_are_not_mixed_up(tmp_path):
    from transit_hunter.search import saved_part
    assert saved_part(tmp_path, dict(variant="real"), lambda: 1) == 1
    assert saved_part(tmp_path, dict(variant="real"), lambda: 2) == 1
    assert saved_part(tmp_path, dict(variant="inverted"), lambda: 3) == 3
    assert saved_part(None, dict(variant="real"), lambda: 4) == 4


# AI-assisted (Claude), 24 Dec: the networks of run 25 (cf_two10_*) need the noise of each window for the planet size
def test_search_hands_the_noise_to_models_with_depth_in_noise(tmp_path, lc_files):
    kw = {"detach_locator": True, "depth_in_noise": True}
    d = save_member(tmp_path, "cf_two10_f0_s0", 0)
    torch.manual_seed(0)
    torch.save({"model": "unet", "model_kw": kw, "state_dict": build_model("unet", **kw).state_dict()}, d / "model.pt")
    members = load_members(tmp_path, CPU)
    assert members[0].fold == 0
    r = search_light_curve(*load_binned(lc_files[0], CFG), members, CPU, CFG)
    assert len(r["prob_mean"]) and np.isfinite(r["phys"]["rp"]).all()      # NaN when the noise does not arrive
    xs = np.random.default_rng(0).normal(size=(2, 2, CFG.window)).astype(np.float32)
    a, b = (score_windows(xs, members, CPU, sigmas=np.full(2, s)) for s in (1e-3, 4e-3))
    assert np.allclose(b["phys"]["rp"], 2 * a["phys"]["rp"], rtol=1e-4) and np.allclose(a["prob_mean"], b["prob_mean"])
