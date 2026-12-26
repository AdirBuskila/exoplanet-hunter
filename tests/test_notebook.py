# AI-assisted (Claude), 14 Dec: offline tests of the course notebook and its helpers (transit_hunter.demo).
import ast
import json

import numpy as np
import pandas as pd
import pytest

from conftest import REPO, fake_lc, load_script, write_lc
from transit_hunter import demo
from transit_hunter.config import PipelineConfig
from transit_hunter.dataset import InjectionDataset


def test_pick_demo_stars_stops_when_enough(monkeypatch):
    calls = []

    def targets_fn(sectors):
        return pd.DataFrame({"tic": np.arange(1, 2001), "sector": sectors[0]})

    def params_fn(tics):
        calls.append(len(tics))
        tics = np.asarray(tics)
        cool = tics % 2 == 0                     # every second star is an M dwarf
        return pd.DataFrame({"tic": tics, "teff": np.where(cool, 3300.0, 5800.0), "logg": 4.8,
                             "radius": np.where(cool, 0.3, 1.0), "mass": 0.3, "tmag": 12.0})

    df = demo.pick_demo_stars(108, 300, batch=500, targets_fn=targets_fn, params_fn=params_fn)
    assert len(df) == 300 and (df["teff"] <= 3900).all()
    assert set(df["sector"]) == {108}
    assert calls == [500, 500]                   # 250 + 250 M dwarfs: stops after the second batch
    assert df["tic"].is_unique


def test_pick_demo_stars_runs_out_gracefully():
    df = demo.pick_demo_stars(1, 50, batch=10,
                              targets_fn=lambda s: pd.DataFrame({"tic": [1, 2, 3], "sector": 1}),
                              params_fn=lambda t: pd.DataFrame({"tic": t, "teff": 3000.0, "logg": 5.0,
                                                                "radius": 0.2, "mass": 0.2, "tmag": 10.0}))
    assert len(df) == 3


def test_download_demo_skips_existing_and_missing(tmp_path):
    out = tmp_path / "lc"
    out.mkdir()
    rng = np.random.default_rng(0)
    write_lc(out / "TIC1_S108_SPOC.npz", *fake_lc(rng), 1, 108)          # already there
    fetched = []

    def fetch_fn(url, tic):
        fetched.append((url, tic))
        return write_lc(out / f"TIC{tic}_S108_SPOC.npz", *fake_lc(rng), tic, 108)

    stars = pd.DataFrame({"tic": [1, 2, 3], "sector": 108})
    paths = demo.download_demo(stars, out, workers=2, urls_fn=lambda s: {(1, 108): "u1", (2, 108): "u2"},
                               fetch_fn=fetch_fn)
    assert fetched == [("u2", 2)]                 # 1 exists, 3 has no light curve on MAST
    assert [p.name for p in paths] == ["TIC1_S108_SPOC.npz", "TIC2_S108_SPOC.npz"]


def test_box_scores_and_summary_row(lc_files):
    ds = InjectionDataset(lc_files, PipelineConfig(), deterministic=True, seed=3)
    box = demo.box_scores(ds)
    assert len(box["score"]) == len(ds) > 0
    assert set(np.unique(box["y"])) <= {0.0, 1.0}
    assert (box["snr"][box["y"] == 0] == 0).all()
    row = demo.summary_row("Box", box["score"], box["y"], box["snr"])
    assert row["method"] == "Box" and set(row) >= {"roc_auc", "recall_at_1pct_fpr_findable"}
    assert len(demo.box_scores(ds, max_windows=2)["score"]) == 2


def test_metrics_row_reads_test_split():
    m = {"test": dict(roc_auc=0.6, recall_at_1pct_fpr=0.2, roc_auc_findable=0.98,
                      recall_at_1pct_fpr_findable=0.9, ece=0.01)}
    assert demo.metrics_row("U", m) == dict(method="U", roc_auc=0.6, recall_at_1pct_fpr=0.2,
                                            roc_auc_findable=0.98, recall_at_1pct_fpr_findable=0.9)


def test_full_scale_numbers_match_results_file():
    if not (REPO / "results" / "model_results_2026-11-29.md").exists():   # AI-assisted (Claude), 15 Dec
        pytest.skip("results/ is not shipped here (e.g. the Kaggle health check)")
    text = (REPO / "results" / "model_results_2026-11-29.md").read_text(encoding="utf-8")
    table = text[text.index("## Update 2 Dec 2026"):]
    for row in demo.FULL_SCALE.itertuples():
        if "Box" in row.method:
            res = json.loads((REPO / "results" / "baseline_mdwarf.json").read_text())
            assert round(res["recall_at_1pct_fpr"], 3) == row.all_recall_at_1pct
        else:
            assert f"{row.findable_recall_at_1pct:.3f}" in table and f"{row.all_recall_at_1pct:.3f}" in table


def test_ablation_numbers_match_results_file():   # AI-assisted (Claude), 15 Dec
    if not (REPO / "results" / "model_results_2026-11-29.md").exists():
        pytest.skip("results/ is not shipped here (e.g. the Kaggle health check)")
    text = (REPO / "results" / "model_results_2026-11-29.md").read_text(encoding="utf-8")
    part = text[text.index("## Update 15 Dec 2026: ablations"):]
    for row in demo.ABLATIONS.itertuples():
        assert f"{row.findable_recall_at_1pct:.3f}" in part and f"{row.dice:.3f}" in part
        if row.diff_low == row.diff_low:   # run 12's table gives the range in points
            assert (f"{row.diff_low:+.3f} to {row.diff_high:+.3f}" in part
                    or f"{100 * row.diff_low:+.1f} to {100 * row.diff_high:+.1f} points" in part)


def test_equal_terms_numbers_match_results_file():   # AI-assisted (Claude), 15 Dec
    if not (REPO / "results" / "model_results_2026-11-29.md").exists():
        pytest.skip("results/ is not shipped here (e.g. the Kaggle health check)")
    text = (REPO / "results" / "model_results_2026-11-29.md").read_text(encoding="utf-8")
    part = text[text.index("## Update 15 Dec 2026 (evening)"):text.index("## Update 15 Dec 2026 (night)")]
    cells = {ln.split("|")[1].strip(): [c.strip() for c in ln.split("|")[2:6]] for ln in part.splitlines() if ln.startswith("| ")}
    for k, r in enumerate(demo.EQUAL_TERMS.iloc[:4].itertuples()):       # same order as the table's columns
        assert cells["Findable R@1%"][k].startswith(f"{r.findable_recall_at_1pct:.3f}")
        assert cells["Flipped noise windows that pass"][k].startswith(f"{100 * r.flipped_windows_pass:.1f}%")
        assert cells["Flare windows that pass"][k] == f"{100 * r.flare_windows_pass:.2f}%"


def test_stronger_baseline_numbers_match_results_file():   # AI-assisted (Claude), 16 Dec (run 17)
    if not (REPO / "results" / "model_results_2026-11-29.md").exists():
        pytest.skip("results/ is not shipped here (e.g. the Kaggle health check)")
    text = (REPO / "results" / "model_results_2026-11-29.md").read_text(encoding="utf-8")
    part = text[text.index("## Update 16 Dec 2026 (run 17)"):]
    cells = {}
    for ln in part.splitlines():
        if ln.startswith("| "):
            cells.setdefault(ln.split("|")[1].strip(), [c.strip() for c in ln.split("|")[2:-1]])
    for k, r in zip((2, 3), demo.EQUAL_TERMS.iloc[4:].itertuples()):      # columns: detector, standard, He, batch norm
        assert cells["Findable R@1% (test)"][k].startswith(f"{r.findable_recall_at_1pct:.3f}")
        assert cells["Flipped noise windows that pass"][k].startswith(f"{100 * r.flipped_windows_pass:.1f}%")
        assert cells["Flare windows that pass"][k].startswith(f"{100 * r.flare_windows_pass:.2f}%")
    for r in demo.RECOVERY_BY_SNR.itertuples():
        assert cells[f"SNR {r.snr}"][:3] == [f"{100 * v:.1f}%" for v in (r.transit_unet, r.astronet_best, r.box_search)]


def test_recovery_plot_has_the_three_methods():   # AI-assisted (Claude), 16 Dec
    import matplotlib
    matplotlib.use("Agg")
    ax = demo.plot_recovery_by_snr()
    assert len(ax.lines) == 3 and len(ax.lines[0].get_ydata()) == 7


def _notebook():
    mod = load_script("19_build_notebook.py", "build_notebook")
    return mod, mod.build()


def test_notebook_cells_parse_and_names_exist():
    mod, nb = _notebook()
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 10
    code = [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]
    import transit_hunter
    import importlib
    for src in code:
        tree = ast.parse(src)                     # every code cell is valid Python
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("transit_hunter"):
                m = importlib.import_module(node.module)
                for a in node.names:
                    assert hasattr(m, a.name), f"{node.module}.{a.name} used by the notebook does not exist"
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                    and node.value.id == "demo"):
                assert hasattr(demo, node.attr), f"demo.{node.attr} used by the notebook does not exist"
    assert transit_hunter


def test_committed_notebook_is_up_to_date():
    mod, nb = _notebook()
    path = REPO / "notebooks" / "transit_hunter.ipynb"
    if not path.exists():
        pytest.skip("notebook not shipped here")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert [c["source"] for c in saved["cells"]] == [c["source"] for c in nb["cells"]], \
        "run scripts/19_build_notebook.py after editing its cells"


def test_outputs_only_go_to_cells_with_the_same_code():   # AI-assisted (Claude), 26 Dec
    mod, nb = _notebook()
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    ran = {"cells": [dict(code[0], execution_count=1, outputs=["A"]),
                     dict(code[1], source=code[1]["source"] + ["\n# changed"], execution_count=2, outputs=["B"])]}
    empty = mod.add_outputs(nb, ran)
    assert code[0]["outputs"] == ["A"] and code[1]["outputs"] == []
    assert len(empty) == len(code) - 1


def test_notebook_shows_and_justifies_the_network():   # AI-assisted (Claude), 26 Dec: the course brief asks for both
    text = "".join("".join(c["source"]) for c in _notebook()[1]["cells"])
    for word in ("inspect.getsource", "GELU", "kernel 7", "learning rate 0.001", "did not tune"):
        assert word in text, word


def test_notebook_training_configs_are_valid():
    from transit_hunter.train import TrainConfig, pipeline_config
    mod, nb = _notebook()
    src = next("".join(c["source"]) for c in nb["cells"] if "from transit_hunter.train import run" in "".join(c["source"]))
    assert "detach_locator=True, depth_in_noise=True" in src and "amp=False" in src
    TrainConfig.from_dict(dict(model="unet", model_kw=dict(detach_locator=True, depth_in_noise=True), epochs=40, epoch_windows=8000,
                               val_windows=1000, batch_size=64, num_workers=2, time_budget_h=0.4, seed=0,
                               pipeline=dict(max_nan_frac=0.25)))
    assert pipeline_config(TrainConfig(pipeline=dict(max_nan_frac=0.25))).max_nan_frac == 0.25


# ---------------------------------------------------------------- part 2 (AI-assisted (Claude), 15 Dec)
class _DipNet(__import__("torch").nn.Module):
    """A stand-in for the trained network: a step is "in transit" where the flux is 4 sigma low over 5 steps."""

    def forward(self, x):
        import torch
        import torch.nn.functional as F
        m = F.avg_pool1d(x[:, :1], 5, stride=1, padding=2)[:, 0]
        seg = torch.where(m < -2.5, 5.0, -5.0)
        return dict(seg=seg, window=seg.max(dim=1).values, phys=None)


def _demo_search(tmp_path, n=6):
    from transit_hunter.search import Member
    rng = np.random.default_rng(5)
    paths = [write_lc(tmp_path / f"TIC{k}_S108_SPOC.npz", *fake_lc(rng), k, 108) for k in range(1, n + 1)]
    stars = pd.DataFrame(dict(tic=range(1, n + 1), sector=108, radius=0.3, mass=0.3))
    cfg = PipelineConfig(max_nan_frac=0.25)
    return paths, stars, demo.search_demo(paths, Member("demo", -1, 1.0, _DipNet(), {}), cfg, stars, "cpu", seed=1)


def test_search_demo_variants_and_recovery(tmp_path):
    paths, stars, found = _demo_search(tmp_path)
    assert set(found) == {"real", "flipped", "injected", "injections"}
    inj = found["injections"]
    assert len(inj) == len(paths) and inj["snr"].gt(0).all()
    strong = inj[inj["snr"] >= 20]
    assert len(strong) and strong["recovered"].mean() >= 0.5
    # an event counted as recovered really contains the injected mid-time
    ev = found["injected"]["events"]
    r = inj[inj["recovered"]].iloc[0]
    g = ev[ev["lc"] == r.lc]
    assert ((g["t_start"] <= r.t0) & (g["t_end"] >= r.t0)).any()
    # flipped = the real light curve upside down
    a, b = found["real"]["flux"][0], found["flipped"]["flux"][0]
    ok = np.isfinite(a)
    assert np.allclose(a[ok] + b[ok], 2 * np.nanmedian(a))
    tab = demo.false_alarm_table(found, len(paths))
    assert (tab["flipped_per_lc"].diff().dropna() <= 0).all()


def test_vet_events_keeps_columns_even_when_empty(tmp_path):
    paths, stars, found = _demo_search(tmp_path)
    v = demo.vet_events(found["injected"]["events"], found["injected"], paths, stars)
    assert len(v) == len(found["injected"]["events"]) and v["passes"].any()
    empty = demo.vet_events(found["injected"]["events"].head(0), found["injected"], paths, stars)
    assert len(empty) == 0 and empty["passes"].sum() == 0
