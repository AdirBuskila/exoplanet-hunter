# AI-assisted (Claude): bookkeeping for the daily Kaggle GPU job (credentials, weekly hours, skip-if-unchanged).
"""Decides whether today's Kaggle run should happen.

Kaggle's API does not report how much of the weekly GPU quota is left, so every run is logged in
results/kaggle/gpu_hours.csv and we keep our own count. The quota week starts Saturday 00:00 UTC.
A run is skipped when nothing changed since the last successful run, or when it could push the
week over WEEKLY_BUDGET_H. Failed runs count toward the hours but are retried the next day.
"""
from __future__ import annotations

import hashlib
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import RESULTS_DIR, ROOT

KAGGLE_DIR = ROOT / "kaggle"
KAGGLE_RESULTS = RESULTS_DIR / "kaggle"
HOURS_LOG = KAGGLE_RESULTS / "gpu_hours.csv"
LOG_COLUMNS = ["start_utc", "end_utc", "hours", "status", "fingerprint"]
WEEKLY_BUDGET_H = 25.0


def load_kaggle_env(path: Path = ROOT / ".env") -> str:
    """Load Kaggle credentials from .env into the environment and return the username.

    Must run BEFORE `import kaggle` (the package logs in on import). New-style tokens (KGAT_...)
    only work as KAGGLE_API_TOKEN, so one stored as KAGGLE_KEY is moved there.
    """
    from dotenv import load_dotenv

    load_dotenv(path, override=False)
    key = os.environ.get("KAGGLE_KEY", "")
    if key.startswith("KGAT_") and not os.environ.get("KAGGLE_API_TOKEN"):
        os.environ["KAGGLE_API_TOKEN"] = key
    if key.startswith("KGAT_"):
        os.environ.pop("KAGGLE_KEY", None)
    user = os.environ.get("KAGGLE_USERNAME", "")
    if not user or not (os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_KEY")):
        raise RuntimeError("Kaggle credentials missing: fill KAGGLE_USERNAME and KAGGLE_API_TOKEN in .env")
    return user


def week_start_utc(now: datetime) -> datetime:
    """Most recent Saturday 00:00 UTC at or before `now` (tz-aware)."""
    now = now.astimezone(timezone.utc)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight - timedelta(days=(midnight.weekday() - 5) % 7)   # Monday=0 ... Saturday=5


def read_log(path: Path = HOURS_LOG) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    return pd.read_csv(path, parse_dates=["start_utc", "end_utc"])


def append_log(row: dict, path: Path = HOURS_LOG) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row], columns=LOG_COLUMNS).to_csv(path, mode="a", header=not path.exists(), index=False)


def hours_this_week(log: pd.DataFrame, now: datetime) -> float:
    if log.empty:
        return 0.0
    start = pd.to_datetime(log["start_utc"], utc=True)
    return float(log.loc[start >= pd.Timestamp(week_start_utc(now)), "hours"].sum())


def fingerprint(paths: Iterable[Path]) -> str:
    """sha256 over the files' names and bytes (sorted, so order doesn't matter).
    AI-assisted (Claude), 15 Dec: Windows line ends count as Unix ones in our text files. git rewrites them on a checkout,
    and then an unchanged job looked new and would have been pushed (and paid for) a second time."""
    h = hashlib.sha256()
    for p in sorted(Path(p) for p in paths):
        h.update(p.name.encode())
        data = p.read_bytes()
        h.update(data.replace(b"\r\n", b"\n") if p.suffix in (".py", ".yaml", ".toml") else data)
    return h.hexdigest()


def last_success_fingerprint(log: pd.DataFrame) -> str | None:
    ok = log[log["status"] == "complete"]
    return None if ok.empty else str(ok.iloc[-1]["fingerprint"])


def decide(log: pd.DataFrame, now: datetime, fp: str, job_limit_h: float) -> tuple[bool, str]:
    if fp == last_success_fingerprint(log):
        return False, "nothing new"
    used = hours_this_week(log, now)
    if used + job_limit_h > WEEKLY_BUDGET_H:
        return False, f"over budget: {used:.1f} h used of {WEEKLY_BUDGET_H:.0f} h this week"
    return True, "run"


def py_to_ipynb(source: str, job: dict) -> dict:
    """Turn a '# %%'-cell Python file into a notebook. The line starting 'JOB = ' gets the job dict.

    A cell starts at a line that is exactly '# %%'. Text before the first one (the header) is dropped.
    """
    chunks, cur = [], None
    for ln in source.splitlines():
        if ln.strip() == "# %%":
            cur = []
            chunks.append(cur)
        elif cur is not None:
            cur.append(ln)
    cells = []
    for lines in chunks:
        while lines and not lines[-1].strip():
            lines.pop()
        lines = [f"JOB = {job!r}" if ln.startswith("JOB = ") else ln for ln in lines]
        if not any(ln.strip() for ln in lines):
            continue
        src = [ln + "\n" for ln in lines]
        src[-1] = src[-1].rstrip("\n")
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src})
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


STARTUP_MARGIN_H = 5 / 60   # GPU session start-up before the notebook's first line runs


def stale_dataset(summary: dict | None) -> bool:
    """AI-assisted (Claude): True when the notebook stopped because Kaggle attached an older dataset
    version than the one we synced (it is still processing the new one): retry the push later."""
    return bool(summary) and str(summary.get("error", "")).startswith("RuntimeError: stale dataset")


def run_status(kaggle_status: str, summary: dict | None) -> str:
    """Final status of a run. Kaggle says "complete" even when our notebook caught an error, so the
    notebook's summary.json decides: an "error" key -> "job_error"; no summary at all -> "no_summary".
    Only "complete" counts as a success (and stops tomorrow's run as "nothing new")."""
    if kaggle_status != "complete":
        return kaggle_status
    if summary is None:
        return "no_summary"
    if summary.get("error") or summary.get("tests_ok") is False:
        return "job_error"
    return "complete"


_SUMMARY_TIME = "%Y-%m-%d %H:%M:%S UTC"


def fresh_summary(summary: dict | None, push_time: datetime) -> dict | None:
    """The summary only if it belongs to THIS run (its 'started' is at or after the push).
    After a timeout, or when Kaggle still reports the previous session, the downloaded outputs can
    be the previous run's; those must not be counted as this run's result."""
    try:
        started = datetime.strptime(summary["started"], _SUMMARY_TIME).replace(tzinfo=timezone.utc)
    except (TypeError, KeyError, ValueError):
        return None
    return summary if started >= push_time - timedelta(minutes=1) else None


def attached_job_since(log, now: datetime) -> datetime:
    """AI-assisted (Claude), 7 Dec: earliest time a job we find already queued/running on Kaggle can have been
    pushed. Rows are logged when a run is collected, so a job pushed later (e.g. by another session) is newer
    than the last row's end; only a job still queued when we gave up on it (queue_timeout / cancelled_in_queue)
    is the same push, so its start counts. Its outputs older than this are a previous run's."""
    if log.empty:
        return now
    row = log.iloc[-1]
    t = pd.Timestamp(row["start_utc"] if row["status"] in ("queue_timeout", "cancelled_in_queue") else row["end_utc"])
    t = t.tz_convert("UTC") if t.tzinfo else t.tz_localize("UTC")
    return t.to_pydatetime()


def finished_summary(summary: dict | None, push_time: datetime) -> dict | None:
    """AI-assisted (Claude), 7 Dec: the summary only if it is THIS run's and the job has ended (the notebook
    writes "finished" only at the very end or from the watchdog; earlier saves have no "finished")."""
    s = fresh_summary(summary, push_time)
    return s if s is not None and "finished" in s else None


def gpu_hours(summary: dict | None, wall_hours: float, timed_out: bool = False, limit_h: float = 1.0) -> float:
    """GPU time actually used: the notebook's own start/finish times plus a start-up margin.
    Time spent waiting in Kaggle's queue costs no quota. Without a summary, fall back to wall time.
    After a timeout the job may still be running on Kaggle (the notebook stops itself at limit_h),
    so count at least the full time limit."""
    # AI-assisted (Claude), 7 Dec: a summary with both times is trusted even after a timeout. On 6-7 Dec the
    # search job stopped after 1 s (stale dataset), but the waiting script timed out later and logged the
    # whole 23.2 h since the push (queue included), which wrongly used up the weekly budget.
    try:
        t0 = datetime.strptime(summary["started"], _SUMMARY_TIME)
        t1 = datetime.strptime(summary["finished"], _SUMMARY_TIME)
        return (t1 - t0).total_seconds() / 3600 + STARTUP_MARGIN_H
    except (TypeError, KeyError, ValueError):
        pass
    if timed_out:
        return max(wall_hours, limit_h + STARTUP_MARGIN_H)
    return wall_hours


MODEL_FILES = ("model.pt", "config.json", "metrics.json")


def copy_models(run_dirs, dest: Path) -> None:
    """AI-assisted (Claude), 5 Dec: copy trained runs (model.pt, config.json, metrics.json) into
    dest/<run name>/, for the Kaggle dataset's models/ folder used by the search job."""
    import shutil
    run_dirs = [Path(d) for d in run_dirs]
    for d in run_dirs:   # check all first, so a bad run leaves nothing half-copied
        missing = [f for f in MODEL_FILES if not (d / f).exists()]
        if missing:
            raise FileNotFoundError(f"{d} lacks {missing}")
    for d in run_dirs:
        (Path(dest) / d.name).mkdir(parents=True, exist_ok=True)
        for f in MODEL_FILES:
            shutil.copy2(d / f, Path(dest) / d.name / f)


def check_sync_models(job: dict, model_dirs) -> None:
    """AI-assisted (Claude), 5 Dec: job: search needs the models in the dataset. A sync without --models
    would upload a new version without them and the search job would fail, so refuse."""
    if job.get("job") == "search" and not list(model_dirs):
        raise SystemExit("job.yaml says job: search: run kaggle_sync_data.py with --models <cf run folders>, "
                         "otherwise the new dataset version has no models")


# AI-assisted (Claude), 13 Dec: the scheduled task now runs several times a day, so a second kaggle_run.py could
# start while the first still waits for a job; both would collect it and log its GPU hours twice. A heartbeat lock:
# the running watcher touches the file every minute; a file older than LOCK_STALE_S counts as dead (a crashed
# watcher, or the PC asleep), so it never blocks for good. A heartbeat, not a process id, because checking a pid
# on Windows with os.kill(pid, 0) would terminate that process.
WATCHER_LOCK = KAGGLE_RESULTS / "watcher.lock"
LOCK_STALE_S = 15 * 60


def lock_held(path: Path = WATCHER_LOCK, now: float | None = None, stale_s: float = LOCK_STALE_S) -> bool:
    """True when another watcher touched the lock less than stale_s seconds ago."""
    import time
    if not path.exists():
        return False
    return ((time.time() if now is None else now) - path.stat().st_mtime) < stale_s


def hold_lock(path: Path = WATCHER_LOCK, every_s: float = 60.0):
    """Create the lock and keep touching it from a daemon thread. Returns release(), which stops and removes it."""
    import threading
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"pid {os.getpid()} since {datetime.now(timezone.utc).isoformat()}\n")
    stop = threading.Event()

    def beat():
        while not stop.wait(every_s):
            try:
                path.touch()
            except OSError:
                pass

    threading.Thread(target=beat, daemon=True).start()

    def release():
        stop.set()
        try:
            path.unlink()
        except OSError:
            pass
    return release


# AI-assisted (Claude), 13 Dec: a pushed job is remembered on disk until it is collected. Rows of gpu_hours.csv are
# written only when a run is collected, so a watcher that dies mid-wait (session ended, PC asleep) left no trace;
# if that job then finished, the next run saw "complete", found nothing to collect and pushed over it. With the
# marker, the next run collects that job first (with the fingerprint it was pushed with, so a newer job.yaml is
# not mistaken for one that already ran).
PUSH_MARKER = KAGGLE_RESULTS / "pushed_job.json"


def write_push_marker(push_utc: datetime, fp: str, path: Path = PUSH_MARKER) -> None:
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"push_utc": push_utc.isoformat(), "fp": fp}))


def read_push_marker(path: Path = PUSH_MARKER) -> dict | None:
    """{'push_utc': datetime, 'fp': str} of the last pushed job not yet collected, else None."""
    import json
    try:
        d = json.loads(path.read_text())
        return {"push_utc": datetime.fromisoformat(d["push_utc"]), "fp": str(d["fp"])}
    except (OSError, ValueError, KeyError):
        return None


def clear_push_marker(path: Path = PUSH_MARKER) -> None:
    try:
        path.unlink()
    except OSError:
        pass
