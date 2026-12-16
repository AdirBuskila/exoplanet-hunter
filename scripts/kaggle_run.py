# AI-assisted (Claude): push the GPU job to Kaggle, wait for it, fetch the outputs, log the GPU hours.
"""Usage:  python scripts/kaggle_run.py [--force]

Run by the daily scheduled task (09:00). Steps:
  1. fingerprint kaggle/job/* plus the dataset fingerprint; skip if the last successful run had the
     same one ("nothing new") or if this week's logged hours + the job's time limit would pass the
     25 h budget (week starts Saturday 00:00 UTC)
  2. build kaggle/build/kernel/ (notebook from job_notebook.py with job.yaml filled in + metadata), push
  3. poll every 2 minutes until complete / error / cancelled, or time limit + 30 min
  4. download outputs to results/kaggle/<YYYY-MM-DD>/, append a row to results/kaggle/gpu_hours.csv
If a job is already queued or running on Kaggle, no new push: it waits for that job and collects it.
A job still queued after MAX_QUEUE_H is logged as "queue_timeout" with 0 GPU hours.
Exit code 0 when the run completed or was skipped, 1 otherwise. --force ignores the "nothing new" check.
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from transit_hunter.kaggle_ops import (KAGGLE_DIR, KAGGLE_RESULTS, append_log, attached_job_since, decide,
                                       fingerprint, gpu_hours, hold_lock, lock_held,
                                       read_push_marker, write_push_marker, clear_push_marker,
                                       finished_summary, fresh_summary, load_kaggle_env, py_to_ipynb, read_log,
                                       run_status, stale_dataset)

JOB_DIR = KAGGLE_DIR / "job"
KERNEL_DIR = KAGGLE_DIR / "build" / "kernel"
DATA_FP = KAGGLE_DIR / "build" / "data_fingerprint.txt"
# 4 Dec: the old notebook "transit-hunter-job" got stuck in Kaggle's queue (about 30 h, quota fine, no other
# session), so jobs now go to a fresh notebook. Kaggle derives the slug from the title.
KERNEL_SLUG = "transit-hunter-job-v2"
MACHINE_SHAPE = "NvidiaTeslaT4"   # the only GPU shape Kaggle still offers (P100 is retired)
DATASET_SLUG = "transit-hunter-data"
POLL_S = 120
STALE_RETRIES = 3   # 2 Dec: retries when the notebook reports a stale dataset version
STALE_WAIT_MIN = 10
MAX_QUEUE_H = 4      # give up if Kaggle has not started the job after this long in the queue
# AI-assisted (Claude), 7 Dec: Kaggle's status said "queued" for 13 h after the search job had run (1 s) and
# stopped. So every SUMMARY_CHECK_EVERY polls we also download only summary.json: if it is this run's and has a
# "finished" time, the job is over, whatever the status says.
SUMMARY_CHECK_EVERY = 10   # x POLL_S = every 20 min
DATASET_WAIT_MIN = 30      # max wait for Kaggle to finish processing a new dataset version before a push


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    job = yaml.safe_load((JOB_DIR / "job.yaml").read_text())
    limit_h = float(job.get("time_limit_h", 1))
    fp_files = sorted(JOB_DIR.glob("*")) + ([DATA_FP] if DATA_FP.exists() else [])
    fp = fingerprint(p for p in fp_files if p.is_file())
    now = datetime.now(timezone.utc)
    log = read_log()
    ok, why = decide(log, now, "" if args.force else fp, limit_h)
    if not ok:
        print(f"Skipped: {why}")
        return 0
    # AI-assisted (Claude), 13 Dec: one watcher at a time (the task runs several times a day; kaggle_ops.lock_held)
    if lock_held():
        print("Skipped: another kaggle_run.py is already watching Kaggle (watcher.lock is fresh)")
        return 0
    release = hold_lock()
    try:
        return _run(job, limit_h, fp, log, now)
    finally:
        release()


def _run(job, limit_h, fp, log, now):
    user = load_kaggle_env()
    from kaggle.api.kaggle_api_extended import KaggleApi   # after load_kaggle_env: kaggle logs in on import
    api = KaggleApi()
    api.authenticate()
    kernel = f"{user}/{KERNEL_SLUG}"

    # 2 Dec: the daily task may now change job.yaml while an earlier run is still on Kaggle (several hours).
    # Pushing again would start a new version of the kernel on top of it, so never push while one is active.
    try:
        raw = getattr(api.kernels_status(kernel), "status", None)
        current = str(getattr(raw, "name", raw)).lower().replace("kernelworkerstatus.", "")
    except Exception:   # first push ever, or a transient API error: nothing known to be running
        current = "unknown"
    marker = read_push_marker()   # AI-assisted (Claude), 13 Dec: a pushed job not yet collected (kaggle_ops)
    if current in ("queued", "running"):
        # 3 Dec: run 6b sat in Kaggle's queue past MAX_QUEUE_H; the old code then skipped every later
        # call, so nobody would ever fetch its outputs. Now: wait for that job and collect it.
        # AI-assisted (Claude), 7 Dec: its push time was the last logged start, but rows are logged when a run is
        # collected, so a job pushed after that (the daily task re-pushed search 1) looked like the old run and
        # its old summary.json would count as the new one's. Now: kaggle_ops.attached_job_since.
        push_time = marker["push_utc"] if marker else attached_job_since(log, now)
        print(f"A job is already {current} on Kaggle (pushed after {push_time:%Y-%m-%d %H:%M} UTC); "
              f"waiting for it instead of pushing", flush=True)
        status, summary = wait_and_collect(api, kernel, limit_h, marker["fp"] if marker else fp, push_time,
                                           seen_active=True)
        # AI-assisted (Claude), 7 Dec: the job we waited for can also stop on a stale dataset (search 1 did,
        # 6 Dec); before, nothing retried it. Now it is pushed again like a fresh job (with its retries).
        if not stale_dataset(summary):
            return 0 if status == "complete" else 1
        print("The job we waited for found a stale dataset version; pushing it again", flush=True)
    elif marker and _peek_summary(api, kernel, marker["push_utc"]) is not None:
        # AI-assisted (Claude), 13 Dec: a job we pushed finished while no watcher was running: collect it first.
        print(f"The job pushed {marker['push_utc']:%Y-%m-%d %H:%M} UTC finished while nobody was watching; "
              f"collecting it instead of pushing", flush=True)
        status, summary = wait_and_collect(api, kernel, limit_h, marker["fp"], marker["push_utc"], seen_active=True)
        if not stale_dataset(summary):
            return 0 if status == "complete" else 1
        print("That job found a stale dataset version; pushing it again", flush=True)
    elif (summary_since := finished_after_queue_timeout(api, kernel, log, now)) is not None:
        # AI-assisted (Claude), 9 Dec: search 1 sat queued past MAX_QUEUE_H, its second watcher died with the PC
        # asleep, and the job then ran (8 Dec 16:43 UTC). Kaggle said "complete", so the old code would have
        # pushed again and the new version would have replaced the finished run's outputs. Collect it instead.
        print(f"The job we gave up on in the queue (pushed after {summary_since:%Y-%m-%d %H:%M} UTC) has run "
              f"since; collecting it instead of pushing", flush=True)
        status, summary = wait_and_collect(api, kernel, limit_h, fp, summary_since, seen_active=True)
        if not stale_dataset(summary):
            return 0 if status == "complete" else 1
        print("That job found a stale dataset version; pushing it again", flush=True)

    # AI-assisted (Claude), 7 Dec: the search job was pushed 6 min after an upload and Kaggle attached the
    # previous dataset version (no models). Wait until the dataset is processed before pushing.
    wait_dataset_ready(api, f"{kernel.split('/')[0]}/{DATASET_SLUG}")
    if DATA_FP.exists():   # the notebook stops at once if Kaggle attaches an older dataset version
        job["_data_fp"] = DATA_FP.read_text().strip()
    for attempt in range(1, STALE_RETRIES + 2):
        status, summary = push_and_wait(api, kernel, job, limit_h, fp)
        if not stale_dataset(summary) or attempt > STALE_RETRIES:
            break
        print(f"Kaggle attached an older dataset version (new one still processing); "
              f"retry {attempt}/{STALE_RETRIES} in {STALE_WAIT_MIN} min", flush=True)
        time.sleep(STALE_WAIT_MIN * 60)
    return 0 if status == "complete" else 1


def wait_dataset_ready(api, dataset):
    """Poll Kaggle until the dataset's newest version is processed ("ready"); True if it is."""
    deadline = time.time() + DATASET_WAIT_MIN * 60
    while True:
        try:
            st = str(api.dataset_status(dataset)).lower()
        except Exception as e:   # transient API error: keep trying until the deadline
            st = f"unknown ({type(e).__name__})"
        if st == "ready":
            return True
        if time.time() >= deadline:
            print(f"Dataset {dataset} still {st!r} after {DATASET_WAIT_MIN} min; pushing anyway", flush=True)
            return False
        print(f"  dataset {dataset}: {st}; waiting", flush=True)
        time.sleep(60)


def finished_after_queue_timeout(api, kernel, log, now):
    """AI-assisted (Claude), 9 Dec: push time of the last logged job if we gave up on it while it was still queued
    and its summary.json now says it has finished (it ran after we stopped watching); else None."""
    if log.empty or log.iloc[-1]["status"] != "queue_timeout":
        return None
    since = attached_job_since(log, now)
    return since if _peek_summary(api, kernel, since) is not None else None


def _peek_summary(api, kernel, start):
    """Download only summary.json; return it if this run has finished, else None."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        try:
            api.kernels_output(kernel, tmp, file_pattern=r"summary\.json$", force=True)
        except Exception:
            return None
        p = next(iter(Path(tmp).rglob("summary.json")), None)
        if p is None:
            return None
        try:
            return finished_summary(json.loads(p.read_text()), start)
        except ValueError:
            return None


def push_and_wait(api, kernel, job, limit_h, fp):
    """Push the notebook, wait for it, fetch the outputs, log the GPU hours. Returns (status, summary)."""
    user = kernel.split("/")[0]
    KERNEL_DIR.mkdir(parents=True, exist_ok=True)
    nb = py_to_ipynb((JOB_DIR / "job_notebook.py").read_text(encoding="utf-8"), job)
    (KERNEL_DIR / "transit_hunter_job.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (KERNEL_DIR / "kernel-metadata.json").write_text(json.dumps({
        "id": kernel, "title": KERNEL_SLUG, "code_file": "transit_hunter_job.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "machine_shape": MACHINE_SHAPE,
        "dataset_sources": [f"{user}/{DATASET_SLUG}"], "competition_sources": [], "kernel_sources": [],
    }, indent=1))

    print(f"Pushing {kernel} (job: {job.get('job')}, time limit {limit_h:g} h) ...", flush=True)
    start = datetime.now(timezone.utc)
    api.kernels_push(str(KERNEL_DIR))
    write_push_marker(start, fp)   # AI-assisted (Claude), 13 Dec: remembered until collected
    time.sleep(30)
    return wait_and_collect(api, kernel, limit_h, fp, start)


def wait_and_collect(api, kernel, limit_h, fp, start, seen_active=False):
    """Poll a pushed job until it ends, fetch its outputs, log its GPU hours. Returns (status, summary)."""

    # A terminal status only counts after we've seen this run queued or running: right after the push,
    # Kaggle can still report the PREVIOUS session's "complete".
    # Queue time must not eat the job's time: on 30 Nov a job queued for 2 h 22 min and the old single
    # deadline (push + limit + 30 min) gave up 8 minutes after it started. Now: up to MAX_QUEUE_H in the
    # queue, and limit + 30 min counted from the first "running".
    status, running_since, polls = "unknown", None, 0
    deadline = time.time() + MAX_QUEUE_H * 3600
    while time.time() < deadline:
        polls += 1
        if polls % SUMMARY_CHECK_EVERY == 0 and _peek_summary(api, kernel, start) is not None:
            print("  summary.json says the job has finished (Kaggle's status is lagging)", flush=True)
            status = "complete"
            break
        try:
            st = api.kernels_status(kernel)
            raw = getattr(st, "status", st)
            status = str(getattr(raw, "name", raw)).lower().replace("kernelworkerstatus.", "")
        except Exception as e:   # transient API errors: keep polling
            print(f"  status check failed ({type(e).__name__}); retrying")
        print(f"  {datetime.now().strftime('%H:%M')} status: {status}", flush=True)
        if status in ("queued", "running"):
            seen_active = True
            if status == "running" and running_since is None:
                running_since = time.time()
                deadline = running_since + (limit_h + 0.5) * 3600
        elif status in ("complete", "error", "cancel_acknowledged", "cancelacknowledged", "cancelled"):
            # AI-assisted (Claude), 16 Dec: a job that stops within seconds (old dataset copy) is never seen running. Its
            # own summary.json says at once whether this "complete" belongs to this push or to the previous one.
            if seen_active or _peek_summary(api, kernel, start) is not None:
                break
        time.sleep(POLL_S)
    else:
        status = "timeout"
    end = datetime.now(timezone.utc)

    out_dir = KAGGLE_RESULTS / end.astimezone().strftime("%Y-%m-%d")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.rglob("summary.json"):   # an earlier run today must not be mistaken for this one
        old.unlink()
    try:
        api.kernels_output(kernel, str(out_dir), force=True)
    except Exception as e:
        print(f"Could not download outputs: {type(e).__name__}: {e}")
    summ_path = next(iter(out_dir.rglob("summary.json")), None)
    summary = json.loads(summ_path.read_text()) if summ_path else None
    if summary is not None and fresh_summary(summary, start) is None:
        print("The downloaded summary.json is from an earlier run; ignoring it.")
        summary = None

    wall_h = (end - start).total_seconds() / 3600
    # AI-assisted (Claude), 7 Dec: without the notebook's own times, count GPU from the first "running" we saw,
    # not from the push (queue time costs no quota).
    gpu_wall_h = (time.time() - running_since) / 3600 if running_since is not None else wall_h
    # A job that timed out still in the queue used no GPU (it is logged as "queue_timeout"); if it starts
    # later, the next call attaches to it and logs its real hours.
    # Same for a job cancelled while still queued (no summary, never seen running): count 0 h, not wall time.
    never_ran = running_since is None and summary is None and status in (
        "timeout", "cancel_acknowledged", "cancelacknowledged", "cancelled")
    hours = 0.0 if never_ran else gpu_hours(summary, gpu_wall_h, timed_out=(status == "timeout"), limit_h=limit_h)
    if never_ran:
        status = "queue_timeout" if status == "timeout" else "cancelled_in_queue"
    status = run_status(status, summary)
    append_log(dict(start_utc=start.isoformat(), end_utc=end.isoformat(), hours=round(hours, 3),
                    status=status, fingerprint=fp))
    if status not in ("queue_timeout",):   # a job still queued may run later: keep the marker for it
        clear_push_marker()
    print(f"Finished with status {status!r}: {wall_h * 60:.0f} min wall time (queue included), "
          f"{hours * 60:.0f} min of GPU counted. Outputs in {out_dir}")
    print(json.dumps(summary, indent=1) if summary else "No summary.json in the outputs.")
    return status, summary


if __name__ == "__main__":
    sys.exit(main())
