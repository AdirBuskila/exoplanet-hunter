# AI-assisted (Claude): offline tests for the Kaggle run bookkeeping (weekly GPU budget, skip-if-unchanged).
import json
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


def test_fingerprint_ignores_line_ends_of_text_files(tmp_path):   # AI-assisted (Claude), 15 Dec
    f, g = tmp_path / "job.yaml", tmp_path / "lc.zip"
    f.write_bytes(b"a: 1\nb: 2\n")
    g.write_bytes(b"1\n2")
    a = fingerprint([f, g])
    f.write_bytes(b"a: 1\r\nb: 2\r\n")
    assert fingerprint([f, g]) == a
    g.write_bytes(b"1\r\n2")                      # data files: every byte counts
    assert fingerprint([f, g]) != a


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


def _find_models_dir():
    """AI-assisted (Claude), 15 Dec: the notebook's own find_models_dir, taken out of job_notebook.py."""
    import ast
    import glob
    import os
    from pathlib import Path
    nb = Path(__file__).parents[1] / "kaggle" / "job" / "job_notebook.py"
    if not nb.exists():
        pytest.skip("job_notebook.py is only in the repo")
    fn = [n for n in ast.parse(nb.read_text(encoding="utf-8")).body
          if isinstance(n, ast.FunctionDef) and n.name == "find_models_dir"]
    ns = {"glob": glob, "os": os}
    exec(compile(ast.Module(fn, []), str(nb), "exec"), ns)
    return ns["find_models_dir"]


@pytest.mark.parametrize("names", [("cf_f0_s0", "cf_f1_s0"), ("cf_inv_f0_s0", "cf_inv_f1_s0")])
def test_notebook_finds_models_of_any_name(tmp_path, names):
    # search 2 stopped because the notebook only knew the name cf_f0_s0
    for n in names:
        (tmp_path / "datasets" / "models" / n).mkdir(parents=True)
        (tmp_path / "datasets" / "models" / n / "model.pt").write_text("x")
    from pathlib import Path
    assert Path(_find_models_dir()(str(tmp_path))) == tmp_path / "datasets" / "models"
    (tmp_path / "old" / "cf_f0_s0").mkdir(parents=True)
    (tmp_path / "old" / "cf_f0_s0" / "model.pt").write_text("x")
    with pytest.raises(RuntimeError):   # two model folders: refuse to guess
        _find_models_dir()(str(tmp_path))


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


# --- 7 Dec: the search job ran and failed at 20:58 but Kaggle's status said "queued" for 13 more hours ---
def test_finished_summary_needs_this_run_and_a_finish_time():
    from transit_hunter.kaggle_ops import finished_summary
    push = datetime(2026, 12, 6, 10, 46, tzinfo=UTC)
    done = {"started": "2026-12-06 20:58:35 UTC", "finished": "2026-12-06 20:58:36 UTC"}
    assert finished_summary(done, push) is done
    assert finished_summary({"started": "2026-12-06 20:58:35 UTC"}, push) is None        # still running
    assert finished_summary({"started": "2026-12-05 20:58:35 UTC", "finished": "x"}, push) is None  # old run
    assert finished_summary(None, push) is None


def _load_kaggle_run(monkeypatch, tmp_path):
    from conftest import load_script   # AI-assisted (Claude), 9 Dec: skips where scripts/ is not shipped
    mod = load_script("kaggle_run.py", "kaggle_run_under_test")
    monkeypatch.setattr(mod, "POLL_S", 0)
    monkeypatch.setattr(mod, "SUMMARY_CHECK_EVERY", 2)
    monkeypatch.setattr(mod, "KAGGLE_RESULTS", tmp_path / "kaggle")
    monkeypatch.setattr(mod, "append_log", lambda row: rows.append(row))
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    # AI-assisted (Claude), 13 Dec: the pushed-job marker lives in results/kaggle; without this the test cleared
    # the REAL marker of a job queued on Kaggle (found the same day). Keep it in tmp_path.
    marker = tmp_path / "pushed_job.json"
    from transit_hunter import kaggle_ops as ko
    monkeypatch.setattr(mod, "clear_push_marker", lambda: ko.clear_push_marker(marker))
    monkeypatch.setattr(mod, "write_push_marker", lambda t, fp: ko.write_push_marker(t, fp, marker))
    monkeypatch.setattr(mod, "read_push_marker", lambda: ko.read_push_marker(marker))
    monkeypatch.setattr(mod, "hold_lock", lambda: (lambda: None))
    monkeypatch.setattr(mod, "lock_held", lambda: False)
    rows = []
    return mod, rows


class _StuckQueueApi:
    """Kaggle says "queued" forever, but the job already finished and its summary.json is there."""
    def __init__(self, summary):
        self.summary, self.status_calls = summary, 0

    def kernels_status(self, kernel):
        self.status_calls += 1
        if self.status_calls > 50:
            raise AssertionError("kept polling a finished job")
        import types
        return types.SimpleNamespace(status="queued")

    def kernels_output(self, kernel, path, file_pattern=None, force=False):
        import os
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "summary.json"), "w") as f:
            json.dump(self.summary, f)


def test_wait_stops_when_the_summary_says_finished_despite_queued_status(monkeypatch, tmp_path):
    mod, rows = _load_kaggle_run(monkeypatch, tmp_path)
    summ = {"job": "search", "started": "2026-12-06 20:58:35 UTC", "finished": "2026-12-06 20:58:36 UTC",
            "error": "RuntimeError: stale dataset: attached version a, expected b"}
    api = _StuckQueueApi(summ)
    status, summary = mod.wait_and_collect(api, "u/k", 5.0, "fp", datetime(2026, 12, 6, 10, 46, tzinfo=UTC))
    assert summary == summ
    assert status == "job_error"
    assert rows[0]["hours"] < 0.1


def test_job_that_stops_within_seconds_is_noticed_at_once(monkeypatch, tmp_path):
    # AI-assisted (Claude), 16 Dec: never seen queued or running, Kaggle says "complete" from the first look
    import types
    mod, rows = _load_kaggle_run(monkeypatch, tmp_path)
    monkeypatch.setattr(mod, "SUMMARY_CHECK_EVERY", 1000)
    summ = {"job": "train", "started": "2026-12-16 00:01:53 UTC", "finished": "2026-12-16 00:01:55 UTC", "error": "stale dataset"}
    old = {**summ, "started": "2026-12-15 20:20:00 UTC", "finished": "2026-12-15 20:39:00 UTC"}
    api = _StuckQueueApi(old)

    def status(kernel):      # the first three looks still show the previous run and its summary
        api.status_calls += 1
        if api.status_calls == 4:
            api.summary = summ
        assert api.status_calls < 10, "kept polling a finished job"
        return types.SimpleNamespace(status="complete")
    api.kernels_status = status
    got, summary = mod.wait_and_collect(api, "u/k", 4.0, "fp", datetime(2026, 12, 16, 0, 1, 37, tzinfo=UTC))
    assert api.status_calls == 4 and summary == summ and got == "job_error"


def test_wait_for_dataset_ready(monkeypatch, tmp_path):
    mod, _ = _load_kaggle_run(monkeypatch, tmp_path)
    answers = iter(["pending", "pending", "ready"])

    class Api:
        def dataset_status(self, ds):
            return next(answers)
    assert mod.wait_dataset_ready(Api(), "u/d") is True


def test_attached_job_is_newer_than_the_last_collected_run():
    # AI-assisted (Claude), 7 Dec: the daily task re-pushed search 1 after collecting the failed one (row end
    # 7 Dec 09:58). A watcher attaching to the new job must not take the old run's summary as the new one's.
    from transit_hunter.kaggle_ops import attached_job_since
    log = _log([["2026-12-06T10:46:24+00:00", "2026-12-07T09:58:30+00:00", 0.084, "job_error", "f"]])
    assert attached_job_since(log, datetime(2026, 12, 7, 12, tzinfo=UTC)) == datetime(2026, 12, 7, 9, 58, 30, tzinfo=UTC)
    # still queued when we gave up: that same job may start later, so its push time counts
    log = _log([["2026-12-06T10:46:24+00:00", "2026-12-06T14:47:40+00:00", 0.0, "queue_timeout", "f"]])
    assert attached_job_since(log, datetime(2026, 12, 7, 12, tzinfo=UTC)) == datetime(2026, 12, 6, 10, 46, 24, tzinfo=UTC)
    now = datetime(2026, 12, 7, 12, tzinfo=UTC)
    assert attached_job_since(_log([]), now) == now


def test_job_that_ran_after_a_queue_timeout_is_collected_not_pushed_again(monkeypatch, tmp_path):
    # AI-assisted (Claude), 9 Dec: search 1 was logged as queue_timeout (pushed 8 Dec 07:08), then ran at 16:43
    # while nobody watched. Its finished summary must be found, so the next call collects instead of pushing.
    mod, _ = _load_kaggle_run(monkeypatch, tmp_path)
    log = _log([["2026-12-08T07:08:50+00:00", "2026-12-08T11:09:23+00:00", 0.0, "queue_timeout", "f"]])
    summ = {"job": "search", "started": "2026-12-08 16:43:11 UTC", "finished": "2026-12-08 16:44:53 UTC"}
    now = datetime(2026, 12, 9, 9, tzinfo=UTC)
    assert mod.finished_after_queue_timeout(_StuckQueueApi(summ), "u/k", log, now) == \
        datetime(2026, 12, 8, 7, 8, 50, tzinfo=UTC)
    # not finished yet (no "finished"), an older run's summary, or a last row that is not a queue timeout: push
    running = {k: v for k, v in summ.items() if k != "finished"}
    assert mod.finished_after_queue_timeout(_StuckQueueApi(running), "u/k", log, now) is None
    old = {**summ, "started": "2026-12-07 10:00:00 UTC"}
    assert mod.finished_after_queue_timeout(_StuckQueueApi(old), "u/k", log, now) is None
    done = _log([["2026-12-08T07:08:50+00:00", "2026-12-09T09:15:00+00:00", 0.1, "job_error", "f"]])
    assert mod.finished_after_queue_timeout(_StuckQueueApi(summ), "u/k", done, now) is None


# AI-assisted (Claude), 13 Dec: heartbeat lock so two watchers never collect (and log) the same Kaggle job.
def test_watcher_lock(tmp_path):
    import os, time
    from transit_hunter.kaggle_ops import hold_lock, lock_held
    lock = tmp_path / "watcher.lock"
    assert not lock_held(lock)
    release = hold_lock(lock, every_s=0.05)
    assert lock_held(lock)
    old = time.time() - 3600
    os.utime(lock, (old, old))
    time.sleep(0.2)                       # the heartbeat refreshes it
    assert lock_held(lock, stale_s=60)
    release()
    assert not lock.exists() and not lock_held(lock)


def test_stale_lock_does_not_block(tmp_path):
    import os, time
    from transit_hunter.kaggle_ops import lock_held
    lock = tmp_path / "watcher.lock"
    lock.write_text("pid 1\n")
    old = time.time() - 20 * 60          # a watcher that died 20 min ago (PC asleep)
    os.utime(lock, (old, old))
    assert not lock_held(lock)


def test_push_marker_roundtrip(tmp_path):
    from datetime import datetime, timezone
    from transit_hunter.kaggle_ops import clear_push_marker, read_push_marker, write_push_marker
    m = tmp_path / "pushed_job.json"
    assert read_push_marker(m) is None
    t = datetime(2026, 12, 13, 10, 50, tzinfo=timezone.utc)
    write_push_marker(t, "abc123", m)
    assert read_push_marker(m) == {"push_utc": t, "fp": "abc123"}
    clear_push_marker(m)
    assert read_push_marker(m) is None
    m.write_text("not json")
    assert read_push_marker(m) is None


def test_notebook_report_names_the_first_error():
    """AI-assisted (Claude), 15 Dec: job "notebook" must not call a notebook with a failed cell a success."""
    import ast
    from pathlib import Path
    nb = Path(__file__).parents[1] / "kaggle" / "job" / "job_notebook.py"
    if not nb.exists():
        pytest.skip("job_notebook.py is only in the repo")
    fn = [n for n in ast.parse(nb.read_text(encoding="utf-8")).body
          if isinstance(n, ast.FunctionDef) and n.name == "notebook_report"]
    ns = {}
    exec(compile(ast.Module(fn, []), str(nb), "exec"), ns)
    ok = dict(cell_type="code", execution_count=1, outputs=[dict(output_type="stream", text=["a", "b"])])
    table = dict(cell_type="code", execution_count=2, outputs=[dict(output_type="display_data", data={"text/plain": ["t"]})])
    bad = dict(cell_type="code", execution_count=3, outputs=[dict(output_type="error", ename="E", evalue="x", traceback=["tb"])])
    r = ns["notebook_report"](dict(cells=[dict(cell_type="markdown"), ok, table]))
    assert r["first_error"] is None and r["cells_run"] == r["code_cells"] == 2 and r["text"] == {"1": "ab", "2": "t"}
    assert ns["notebook_report"](dict(cells=[ok, bad, bad]))["first_error"]["cell"] == 1
