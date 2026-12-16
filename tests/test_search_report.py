# AI-assisted (Claude): tests for the search report (tuning split, recovery, false alarms, TOI recovery, privacy).

import numpy as np
import pandas as pd
import pytest

from transit_hunter.search import EventRules, false_alarm_curve, recovered, toi_recovery, tune_rules, tuning_mask


def test_tuning_mask():
    lcs = pd.DataFrame(dict(tic=[1, 2, 3, 4, 10, 11, 12, 13, 14, 14], group=["clean"] * 4 + ["all15"] * 6))
    folds = {1: 0, 2: 0, 3: 1, 4: 4}
    m = tuning_mask(lcs, folds)
    assert m[:4].tolist() == [True, True, False, False]
    tuned15 = set(lcs.loc[m & (lcs["group"] == "all15"), "tic"])
    assert len(tuned15) == 2                       # 5 all15 stars -> floor(5/2)
    assert m[8] == m[9]                            # same star, same half
    assert (tuning_mask(lcs, folds) == m).all()


def test_recovered():
    inj = pd.DataFrame(dict(lc_id=[0, 1, 2], t0=[10.0, 10.0, 50.0]))
    ev = pd.DataFrame(dict(lc_id=[0, 2], t_start=[9.9, 30.0], t_end=[10.2, 31.0]))
    assert recovered(inj, ev).tolist() == [True, False, False]
    assert recovered(inj, ev.iloc[:0]).tolist() == [False, False, False]


def test_false_alarm_curve_monotone():
    lcs = pd.DataFrame(dict(lc_id=range(10), group=["clean"] * 6 + ["all15"] * 4))
    ev = pd.DataFrame(dict(lc_id=[0, 0, 1, 7], score=[0.2, 0.8, 0.95, 0.5]))
    fa = false_alarm_curve(ev, lcs, [0.1, 0.5, 0.9])
    c = fa[fa["group"] == "clean"].sort_values("score")
    assert c["events_per_lc"].tolist() == pytest.approx([3 / 6, 2 / 6, 1 / 6])
    a = fa[fa["group"] == "all15"].sort_values("score")
    assert a["events_per_lc"].tolist() == pytest.approx([1 / 4, 1 / 4, 0])


def test_tune_rules_respects_false_alarm_cap():
    # evaluate(rules) -> (recovery of findable tuning injections, inverted events per light curve)
    table = {0.3: (0.95, 0.20), 0.4: (0.90, 0.09), 0.5: (0.85, 0.10), 0.6: (0.80, 0.05), 0.7: (0.70, 0.02)}
    best, rows = tune_rules(lambda r: table[r.step_thr], step_thrs=(0.3, 0.4, 0.5, 0.6, 0.7), min_durs=(30,))
    assert best.step_thr == 0.4          # 0.3 recovers more but makes more false alarms than the start (0.5)
    assert len(rows) == 5
    assert isinstance(best, EventRules)


def test_toi_recovery_single_and_periodic():
    time = np.arange(0, 20, 10 / 1440)
    searched = np.ones(time.size, bool)
    searched[(time > 4) & (time < 6)] = False           # a gap at t=5
    toi = pd.DataFrame(dict(toi=[100.01, 200.01], tic=[7, 7], epoch_btjd=[5.0, 3.0], period=[np.nan, 10.0],
                            duration_days=[0.1, 0.1], depth_ppm=[2000, 5000]))
    ev = pd.DataFrame(dict(lc_id=[0], t_start=[2.95], t_end=[3.05]))
    r = toi_recovery(ev, {0: (7, time, searched)}, toi)
    assert set(r["toi"]) == {200.01}                     # the single TOI's epoch falls in the gap
    assert sorted(r["t_pred"]) == [3.0, 13.0]
    assert r["recovered"].sum() == 1


def load_report_script():
    from conftest import load_script   # AI-assisted (Claude), 9 Dec: skips where scripts/ is not shipped
    return load_script("10_search_report.py", "search_report")


def test_report_end_to_end_keeps_new_tics_private(tmp_path, make_lc_file):
    from test_search_scoring import run_search_ok, search_fixture
    lc_dir, cat, models = search_fixture(tmp_path, make_lc_file)
    toi = pd.DataFrame({"TIC ID": [5], "TOI": [999.01], "TFOPWG Disposition": ["PC"], "TESS Mag": [11],
                        "Epoch (BJD)": [2457000 + 2003.0], "Period (days)": [np.nan], "Duration (hours)": [3],
                        "Depth (ppm)": [3000], "Planet Radius (R_Earth)": [2], "Stellar Radius (R_Sun)": [0.3],
                        "Stellar Eff Temp (K)": [3300], "Sectors": ["99"]})
    toi.to_csv(cat / "exofop_toi.csv", index=False)
    out = tmp_path / "search"
    run_search_ok(lc_dir, cat, models, out)
    rep = load_report_script()
    md, private = tmp_path / "search_test.md", tmp_path / "candidates"
    rep.main(["--outputs", str(out), "--date", "test", "--lc-dir", str(lc_dir), "--catalog-dir", str(cat),
              "--md", str(md), "--private", str(private), "--plots", "3", "--no-tune"])
    text = md.read_text(encoding="utf-8")
    assert "False alarms" in text and "Completeness" in text and "Known TOI" in text
    assert "Suggested cut" in text and "by depth" in text
    assert "999.01" in text                                     # review fix 5: planet number kept
    events = pd.read_csv(private / "events.csv")
    for tic in set(events.loc[~events["known_toi"], "tic"]):
        assert f"TIC {tic}" not in text and f"TIC{tic}" not in text
    assert (private / "stars.csv").exists() and (private / "inverted_events.csv").exists()
    assert (private / "injected_events.csv").exists()


def test_report_events_only_while_injected_run_is_going(tmp_path, make_lc_file):
    # AI-assisted (Claude), 16 Dec: same events as the full report, without reading the half-finished injected folder
    import shutil
    from test_search_scoring import run_search_ok, search_fixture
    lc_dir, cat, models = search_fixture(tmp_path, make_lc_file)
    out = tmp_path / "search"
    run_search_ok(lc_dir, cat, models, out)
    rep = load_report_script()
    common = ["--outputs", str(out), "--date", "t", "--lc-dir", str(lc_dir), "--catalog-dir", str(cat), "--plots", "0",
              "--rules", "0.5", "45"]
    rep.main(common + ["--md", str(tmp_path / "full.md"), "--private", str(tmp_path / "full")])
    shutil.rmtree(out / "injected")
    (out / "injected").mkdir()                  # what a running search looks like: folder there, files not yet
    md = tmp_path / "early.md"
    rep.main(common + ["--md", str(md), "--private", str(tmp_path / "early"), "--events-only"])
    for f in ("events.csv", "inverted_events.csv"):
        assert (tmp_path / "early" / f).read_bytes() == (tmp_path / "full" / f).read_bytes()
    assert not md.exists() and not (tmp_path / "early" / "injected_events.csv").exists()
    with pytest.raises(SystemExit):             # no rules given: tuning would need the injected run
        rep.main(common[:-3] + ["--events-only"])


def test_tune_rules_keeps_start_on_ties():
    best, _ = tune_rules(lambda r: (0.5, 0.1))
    assert (best.step_thr, best.min_dur_min) == (0.5, 30.0)



def test_report_refuses_mismatched_reinjection(tmp_path, make_lc_file):
    # review fix 7: the local re-injection must match Kaggle's in every parameter, not only t0
    from test_search_scoring import run_search_ok, search_fixture
    lc_dir, cat, models = search_fixture(tmp_path, make_lc_file)
    out = tmp_path / "search"
    run_search_ok(lc_dir, cat, models, out)
    inj = pd.read_csv(out / "injected" / "injections.csv")
    inj.loc[0, "depth"] *= 1.5
    inj.to_csv(out / "injected" / "injections.csv", index=False)
    rep = load_report_script()
    with pytest.raises(ValueError, match="injection"):
        rep.main(["--outputs", str(out), "--date", "t", "--lc-dir", str(lc_dir), "--catalog-dir", str(cat),
                  "--md", str(tmp_path / "x.md"), "--private", str(tmp_path / "p"), "--plots", "0", "--no-tune"])


def test_star_flags_are_star_level():
    # review fix 2: deep-dip / EB / known-object flags hold for the whole star, any sector
    from transit_hunter.search import star_flags
    tg = pd.DataFrame(dict(tic=[1, 1, 2, 3], sector=[100, 104, 100, 101], is_toi=[False, False, False, False],
                           is_ctoi=[False, False, True, False], is_known_planet=[False] * 4,
                           is_eb=[False, True, False, False], has_deep_dip=[True, False, False, False]))
    f = star_flags(tg)
    assert bool(f.loc[1, "deep_dip"]) and bool(f.loc[1, "is_eb"]) and not bool(f.loc[1, "known_object"])
    assert bool(f.loc[2, "known_object"]) and not bool(f.loc[2, "deep_dip"])
    assert not f.loc[3].any()


def test_fold_of_and_cut_grid():
    # AI-assisted (Claude), 15 Dec: search 2's models are called cf_inv_f{k}_s{seed}
    m = load_report_script()
    assert [m.fold_of(n) for n in ("cf_f0_s1", "cf_inv_f3_s2")] == ["f0", "f3"]
    assert list(m.CUT_GRID) == sorted(set(m.CUT_GRID)) and max(m.CUT_GRID) > 0.99
