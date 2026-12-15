# AI-assisted (Claude): tests of scripts/26_compare_runs.py, 15 Dec 2026.
import json

import pytest

from conftest import load_script


def write(tmp_path, name, r, params=True):
    d = tmp_path / name
    d.mkdir()
    test = dict(recall_at_1pct_fpr_findable=r, recall_at_1pct_fpr=r / 4, roc_auc_findable=.98, ece=.02, dice_findable=.9)
    if params:
        test["param_errors"] = dict(rp_rel_err_median=.3, b_abs_err_median=.2, dur_rel_err_median=.07, t0_abs_err_hours_median=.1)
    (d / "metrics.json").write_text(json.dumps(dict(n_params=10, epochs_run=30, test=test)))


def test_groups_are_compared_with_the_first_one(tmp_path):
    mod = load_script("26_compare_runs.py")
    for s, (a, b) in enumerate([(.90, .80), (.91, .82), (.92, .81)]):
        write(tmp_path, f"a_s{s}", a)
        write(tmp_path, f"b_s{s}", b, params=False)
    (tmp_path / "a_s9").mkdir()                          # a run that was cut off: no metrics.json, not counted
    t = mod.compare({"a": mod.load_group(str(tmp_path / "a_s*")), "b": mod.load_group(str(tmp_path / "b_s*"))})
    r = t[(t["group"] == "b") & (t["metric"] == "findable R@1%")].iloc[0]
    assert r["n"] == 3 and r["diff"] == pytest.approx(-.10) and r["p"] < 0.01
    assert not ((t["group"] == "b") & (t["metric"] == "t0 error (h)")).any()
    md = mod.markdown(t)
    assert "a (n=3)" in md and "| t0 error (h) | 0.100 (0.100-0.100) | - |" in md
