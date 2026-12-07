# AI-assisted (Claude): offline tests for the Kaggle run bookkeeping (weekly GPU budget, skip-if-unchanged).
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from transit_hunter.kaggle_ops import decide, fingerprint, hours_this_week, load_kaggle_env, week_start_utc

UTC = timezone.utc


def test_week_start_is_saturday_midnight_utc():
    assert week_start_utc(datetime(2026, 11, 25, 9, tzinfo=UTC)) == datetime(2026, 11, 21, tzinfo=UTC)  # Wed -> Sat
    assert week_start_utc(datetime(2026, 11, 28, 0, 0, tzinfo=UTC)) == datetime(2026, 11, 28, tzinfo=UTC)
    israel = timezone(timedelta(hours=2))
    assert week_start_utc(datetime(2026, 11, 28, 1, 0, tzinfo=israel)) == datetime(2026, 11, 21, tzinfo=UTC)


def _log(rows):
    return pd.DataFrame(rows, columns=["start_utc", "end_utc", "hours", "status", "fingerprint"])


def test_failed_runs_count_hours_but_are_retried():
    now = datetime(2026, 11, 25, 9, tzinfo=UTC)
    log = _log([[pd.Timestamp("2026-11-24T07:00Z"), pd.Timestamp("2026-11-24T10:00Z"), 3.0, "error", "abc"]])
    assert hours_this_week(log, now) == 3.0
    assert decide(log, now, "abc", 2.0) == (True, "run")


def test_skip_when_nothing_new_or_over_budget():
    now = datetime(2026, 11, 25, 9, tzinfo=UTC)
    log = _log([[pd.Timestamp("2026-11-22T07:00Z"), pd.Timestamp("2026-11-22T07:10Z"), 0.2, "complete", "abc"],
                [pd.Timestamp("2026-11-23T07:00Z"), pd.Timestamp("2026-11-24T05:00Z"), 22.0, "complete", "def"]])
    assert decide(log, now, "def", 1.0) == (False, "nothing new")
    ok, why = decide(log, now, "new", 3.0)
    assert not ok and why.startswith("over budget")


def test_empty_log_runs():
    assert decide(_log([]), datetime(2026, 11, 25, tzinfo=UTC), "x", 1.0) == (True, "run")


def test_fingerprint_changes_with_content(tmp_path):
    f = tmp_path / "job.yaml"
    f.write_text("job: smoke")
    a = fingerprint([f])
    f.write_text("job: train")
    assert fingerprint([f]) != a


def test_load_kaggle_env_maps_new_style_key(tmp_path, monkeypatch):
    for k in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
        monkeypatch.setenv(k, "x")          # registers the original value so it is restored afterwards
        monkeypatch.delenv(k)
    env = tmp_path / ".env"
    env.write_text("KAGGLE_USERNAME=someone\nKAGGLE_KEY=KGAT_abc\n")
    import os
    assert load_kaggle_env(env) == "someone"
    assert os.environ["KAGGLE_API_TOKEN"] == "KGAT_abc" and "KAGGLE_KEY" not in os.environ


def test_py_to_ipynb_splits_cells_and_fills_job():
    from transit_hunter.kaggle_ops import py_to_ipynb
    src = "# header: one cell per \"# %%\" marker\n\n# %%\nJOB = {}  # filled in\nx = 1\n\n# %%\nprint(x)\n"
    nb = py_to_ipynb(src, {"job": "smoke", "time_limit_h": 1})
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) == 2 and nb["nbformat"] == 4
    assert "".join(code[0]["source"]).startswith("JOB = {'job': 'smoke', 'time_limit_h': 1}")
    assert "".join(code[1]["source"]).strip() == "print(x)"


def test_job_error_inside_notebook_is_not_complete():
    from transit_hunter.kaggle_ops import run_status
    assert run_status("complete", {"job": "smoke", "gpu_ms_per_step": 3.0}) == "complete"
    assert run_status("complete", {"job": "smoke", "error": "FileNotFoundError: x"}) == "job_error"
    assert run_status("complete", None) == "no_summary"
    assert run_status("error", {"job": "smoke"}) == "error"


def test_gpu_hours_use_session_time_not_queue_time():
    from transit_hunter.kaggle_ops import gpu_hours
    s = {"started": "2026-11-25 10:58:59 UTC", "finished": "2026-11-25 10:59:21 UTC"}
    assert gpu_hours(s, wall_hours=0.81) == pytest.approx((22 + 300) / 3600)   # + 5 min startup margin
    assert gpu_hours(None, wall_hours=0.81) == 0.81                              # no summary: wall time


# --- final-review fixes ---
def test_stale_summary_from_previous_run_is_ignored():
    from transit_hunter.kaggle_ops import fresh_summary
    start = datetime(2026, 11, 25, 11, 0, tzinfo=UTC)
    assert fresh_summary({"started": "2026-11-25 10:58:59 UTC"}, start) is None
    s = {"started": "2026-11-25 11:20:00 UTC"}
    assert fresh_summary(s, start) is s
    assert fresh_summary(None, start) is None and fresh_summary({"job": "x"}, start) is None


def test_timeout_counts_at_least_the_time_limit():
    from transit_hunter.kaggle_ops import STARTUP_MARGIN_H, gpu_hours
    assert gpu_hours(None, wall_hours=0.4, timed_out=True, limit_h=1.0) == pytest.approx(1.0 + STARTUP_MARGIN_H)
    assert gpu_hours(None, wall_hours=2.0, timed_out=True, limit_h=1.0) == 2.0


def test_timeout_with_finished_summary_counts_session_time():
    # AI-assisted (Claude), 7 Dec: search 1 stopped after 1 s on Kaggle but the waiting script timed out 13 h
    # later; the notebook's own start/finish times must win over the wall time since the push.
    from transit_hunter.kaggle_ops import STARTUP_MARGIN_H, gpu_hours
    s = {"started": "2026-12-06 20:58:35 UTC", "finished": "2026-12-06 20:58:36 UTC"}
    assert gpu_hours(s, wall_hours=23.2, timed_out=True, limit_h=5.0) == pytest.approx(1 / 3600 + STARTUP_MARGIN_H)
    # started but never finished (killed at the limit): still at least the limit
    assert gpu_hours({"started": "2026-12-06 20:58:35 UTC"}, wall_hours=0.5, timed_out=True,
                     limit_h=5.0) == pytest.approx(5.0 + STARTUP_MARGIN_H)


def test_failed_tests_are_a_job_error():
    from transit_hunter.kaggle_ops import run_status
    assert run_status("complete", {"job": "smoke", "tests_ok": False}) == "job_error"


def test_stale_dataset_detected():
    # AI-assisted (Claude): the notebook's check_data_version error is recognised, other errors are not
    from transit_hunter.kaggle_ops import stale_dataset
    assert stale_dataset({"error": "RuntimeError: stale dataset: attached version abc, expected def"})
    assert not stale_dataset({"error": "RuntimeError: at least one training run failed (see runs)"})
    assert not stale_dataset({"job": "train"}) and not stale_dataset(None)


def test_notebook_checks_data_version_first():
    # the version check must run before pip installs the (possibly old) wheel
    from pathlib import Path

    import pytest
    nb = Path(__file__).parents[1] / "kaggle" / "job" / "job_notebook.py"
    if not nb.exists():   # on Kaggle the tests run from /kaggle/working/tests, without the repo around them
        pytest.skip("job_notebook.py is only in the repo")
    src = nb.read_text(encoding="utf-8")
    setup = src[src.index("def setup():"):]
    assert setup.index("check_data_version()") < setup.index("pip")


def test_copy_models(tmp_path):
    # AI-assisted (Claude): trained runs are copied into the Kaggle dataset for the search job.
    from transit_hunter.kaggle_ops import copy_models
    runs = []
    for name in ("cf_f0_s0", "cf_f1_s0"):
        d = tmp_path / "runs" / name
        d.mkdir(parents=True)
        for f in ("model.pt", "config.json", "metrics.json", "history.csv"):
            (d / f).write_text(name)
        runs.append(d)
    copy_models(runs, tmp_path / "dest")
    for name in ("cf_f0_s0", "cf_f1_s0"):
        assert sorted(p.name for p in (tmp_path / "dest" / name).iterdir()) == ["config.json", "metrics.json",
                                                                                   "model.pt"]
    (runs[0] / "metrics.json").unlink()
    with pytest.raises(FileNotFoundError):
        copy_models(runs, tmp_path / "dest2")


def test_search_job_needs_models_in_sync():
    # review fix 4: a plain sync while job.yaml says "search" would upload a dataset without the models
    from transit_hunter.kaggle_ops import check_sync_models
    check_sync_models({"job": "train"}, [])
    check_sync_models({"job": "search"}, ["results/x/cf_f0_s0"])
    with pytest.raises(SystemExit):
        check_sync_models({"job": "search"}, [])
