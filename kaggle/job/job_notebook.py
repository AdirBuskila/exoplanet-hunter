# AI-assisted (Claude): the notebook that runs on Kaggle's GPU. scripts/kaggle_run.py turns this file into
# a .ipynb (one cell per "# %%" marker) and puts the contents of job.yaml in the JOB variable below.
# Every job writes /kaggle/working/outputs/summary.json, which kaggle_run.py downloads.

# %%
JOB = {}  # filled in by kaggle_run.py from kaggle/job/job.yaml

import glob
import json
import os
import subprocess
import sys
import time
import traceback
import zipfile

OUT = "/kaggle/working/outputs"
os.makedirs(OUT, exist_ok=True)
summary = {"job": JOB.get("job"), "started": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}


def _watchdog():
    """Stop the whole session at the job's time limit, so a hung job can't burn the weekly GPU quota."""
    summary["error"] = f"time limit of {JOB.get('time_limit_h', 1)} h reached; stopped by the watchdog"
    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    save()
    os._exit(1)


import threading
_timer = threading.Timer(float(JOB.get("time_limit_h", 1)) * 3600, _watchdog)
_timer.daemon = True
_timer.start()


def save():
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(summary, f, indent=1)


def find(pattern):
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under /kaggle/input (is the dataset attached?)")
    return hits[0]

# %%
def check_data_version():
    """Stop at once if Kaggle attached an older dataset version than the one kaggle_run.py expects.
    AI-assisted (Claude), 2 Dec: run 6 trained on the previous version's wheel for 3 h before this check."""
    expected = JOB.get("_data_fp")
    if not expected:
        return
    hits = glob.glob("/kaggle/input/**/data_version.txt", recursive=True)
    found = open(hits[0]).read().strip() if hits else "none"
    summary["data_version"] = found[:12]
    if found != expected:
        raise RuntimeError(f"stale dataset: attached version {found[:12]}, expected {expected[:12]}")


def setup():
    """Install our package from the dataset and report the GPU."""
    check_data_version()
    import torch
    summary["torch_version"] = torch.__version__
    summary["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    wheel = find("transit_hunter-*.whl")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", wheel, "pytest"],
                       capture_output=True, text=True)
    summary["install_ok"] = r.returncode == 0
    if r.returncode:
        summary["install_log"] = r.stderr[-2000:]
        raise RuntimeError("pip install failed")


def run_tests():
    """Run our offline tests against the installed package (health check)."""
    import shutil
    dest = "/kaggle/working/tests"
    # Kaggle unzips .zip files when it builds a dataset, so look for the unzipped tests first.
    unzipped = glob.glob("/kaggle/input/**/test_pipeline.py", recursive=True)
    if unzipped:
        shutil.copytree(os.path.dirname(unzipped[0]), dest, dirs_exist_ok=True)
    else:
        with zipfile.ZipFile(find("tests.zip")) as z:
            z.extractall(dest)
    # AI-assisted (Claude), 15 Dec: job.yaml can name tests to leave out (skip_tests: [file.py::test_name]), and a
    # failure now says which tests failed (run 10 stopped with only "1 failed" in the summary).
    skip = [a for t in JOB.get("skip_tests", []) for a in ("--deselect", f"tests/{t}")]
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests", *skip],
                       capture_output=True, text=True, cwd="/kaggle/working")
    summary["tests_ok"] = r.returncode == 0
    summary["tests_tail"] = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-500:]
    if r.returncode != 0:
        summary["tests_failed"] = [ln for ln in r.stdout.splitlines() if ln.startswith(("FAILED", "ERROR"))][:20]
        raise RuntimeError(f"tests failed: {summary['tests_tail']}")


def benchmark(steps=50):
    """Time forward+backward passes of a tiny 1D CNN on GPU and CPU (batch 256, length 1024)."""
    import torch
    import torch.nn as nn

    def model():
        return nn.Sequential(nn.Conv1d(1, 32, 9, padding=4), nn.ReLU(), nn.Conv1d(32, 64, 9, padding=4, stride=2),
                             nn.ReLU(), nn.Conv1d(64, 64, 9, padding=4, stride=2), nn.ReLU(),
                             nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, 1))

    for dev in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        m = model().to(dev)
        opt = torch.optim.Adam(m.parameters())
        x = torch.randn(256, 1, 1024, device=dev)
        y = torch.rand(256, 1, device=dev)
        n = steps if dev == "cuda" else max(steps // 5, 5)
        for k in range(n + 3):
            if k == 3:   # warm-up done
                if dev == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
            opt.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(m(x), y).backward()
            opt.step()
        if dev == "cuda":
            torch.cuda.synchronize()
        summary[f"{'gpu' if dev == 'cuda' else 'cpu'}_ms_per_step"] = round(1000 * (time.perf_counter() - t0) / n, 2)

def find_lc_dir():
    """The light curves: unzipped by Kaggle, or extracted here from lc.zip."""
    hits = glob.glob("/kaggle/input/**/TIC*_SPOC.npz", recursive=True)
    if hits:                      # Kaggle unzipped lc.zip for us
        return os.path.dirname(hits[0])
    lc_dir = "/kaggle/working/lc"
    with zipfile.ZipFile(find("lc.zip")) as z:
        z.extractall(lc_dir)
    return lc_dir


def find_models_dir(root="/kaggle/input"):
    """The folder of synced models (kaggle_sync_data.py --models): <dir>/<run name>/model.pt.
    AI-assisted (Claude), 15 Dec: any run name. It looked for "cf_f0_s0" only, so search 2 (runs named
    cf_inv_f0_s0 ...) stopped here although Kaggle had unzipped the models."""
    dirs = {os.path.dirname(os.path.dirname(p)) for p in glob.glob(f"{root}/**/model.pt", recursive=True)}
    if len(dirs) > 1:
        raise RuntimeError(f"models in more than one folder: {sorted(dirs)}")
    if dirs:
        return dirs.pop()
    dest = "/kaggle/working/models"
    with zipfile.ZipFile(find("models.zip")) as z:
        z.extractall(dest)
    return dest


def search_job():
    """job: search (AI-assisted, Claude, 5 Dec; design docs/superpowers/specs/2026-12-05-sector-search-design.md).
    Searches every light curve with the models it is allowed (cross-fitting), for the real, inverted and
    injected variants; outputs in outputs/search/<variant>/. Events are extracted locally afterwards."""
    from transit_hunter.search import VARIANTS, run_search
    catalog_dir = os.path.dirname(find("crossfit_folds.csv"))
    summary["search"] = run_search(find_lc_dir(), catalog_dir, find_models_dir(), f"{OUT}/search",
                                   variants=tuple(JOB.get("variants", VARIANTS)),
                                   max_files=int(JOB.get("max_files", 0)), log=lambda m: print(m, flush=True),
                                   expected_fold_sha=JOB.get("fold_sha256"))   # run 7 models predate the record
    save()


def train_runs():
    """job: train. Runs each entry of JOB["runs"] one after the other with transit_hunter.train.run.
    Each run writes model.pt, history.csv, metrics.json into outputs/<name>/."""
    import torch
    from transit_hunter.train import run

    lc_dir = find_lc_dir()
    catalog_dir = os.path.dirname(find("mdwarf_targets.csv"))
    summary["runs"] = {}
    for r in JOB.get("runs", []):
        r = dict(r)
        name = r.pop("name")
        log_path = f"{OUT}/{name}/train.log"
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

        def log(msg, _p=log_path):
            print(msg, flush=True)
            with open(_p, "a") as f:
                f.write(msg + "\n")
        try:
            m = run(r, lc_dir, catalog_dir, f"{OUT}/{name}", log=log)
            t = m["test"]
            summary["runs"][name] = dict(
                n_params=m["n_params"], epochs_run=m["epochs_run"], best_epoch=m["best_epoch"],
                hours=round(m["hours"], 2), test_roc_auc=t["roc_auc"], test_recall_at_1pct_fpr=t["recall_at_1pct_fpr"],
                test_roc_auc_findable=t["roc_auc_findable"],
                test_recall_at_1pct_fpr_findable=t["recall_at_1pct_fpr_findable"],
                test_ece=t["ece"], temperature=m["temperature"],
                flare_windows_fpr=m["flare_windows_false_positive_rate"])
        except Exception as e:    # one failed run must not lose the others
            summary["runs"][name] = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:]}
        save()
        torch.cuda.empty_cache()
    if any("error" in v for v in summary["runs"].values()):
        raise RuntimeError("at least one training run failed (see runs)")

def notebook_report(nb):
    """What happened in an executed notebook: code cells run, the first error (cell number, message) and the printed text."""
    code = [(k, c) for k, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
    err, texts = None, {}
    for k, c in code:
        for o in c.get("outputs", []):
            if o["output_type"] == "error" and err is None:
                err = dict(cell=k, error=f"{o['ename']}: {o['evalue']}"[:500], traceback="\n".join(o["traceback"])[-3000:])
            t = o.get("text") or o.get("data", {}).get("text/plain")
            if t:
                texts[str(k)] = (texts.get(str(k), "") + "".join(t))[-1500:]
    return dict(code_cells=len(code), cells_run=sum(c.get("execution_count") is not None for _, c in code),
                first_error=err, text=texts)


def notebook_job():
    """job: notebook (AI-assisted, Claude, 15 Dec). Runs the course notebook as a stranger would: only the .ipynb file in an
    empty folder, so its own first cell clones the public repository and installs the package. Our private dataset is
    not used. Everything happens in /tmp, because Kaggle keeps (and we download) all of /kaggle/working."""
    import shutil
    import torch
    summary["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    src, run_dir, dest = "/tmp/repo_for_notebook", "/tmp/stranger", f"{OUT}/notebook"
    for d in (run_dir, dest):
        os.makedirs(d, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", JOB["repo"], src], check=True)
    summary["commit"] = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(f"{src}/notebooks/transit_hunter.ipynb") as f:
        nb = json.load(f)
    for old, new in JOB.get("replace", {}).items():   # try other settings without changing the public notebook
        hits = [c for c in nb["cells"] if old in "".join(c["source"])]
        if len(hits) != 1:
            raise RuntimeError(f"replace: {old!r} is in {len(hits)} cells, expected 1")
        hits[0]["source"] = "".join(hits[0]["source"]).replace(old, new)
    with open(f"{run_dir}/transit_hunter.ipynb", "w") as f:
        json.dump(nb, f)
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--allow-errors",
                        "--ExecutePreprocessor.timeout=-1", "--output", "executed.ipynb", "transit_hunter.ipynb"],
                       cwd=run_dir, capture_output=True, text=True)
    summary["notebook_minutes"] = round((time.time() - t0) / 60, 1)
    if r.returncode:
        summary["nbconvert_log"] = r.stderr[-3000:]
        raise RuntimeError("nbconvert failed")
    shutil.copy(f"{run_dir}/executed.ipynb", dest)
    for m in glob.glob(f"{run_dir}/exoplanet-hunter/data/demo/runs/*/metrics.json"):
        shutil.copy(m, f"{dest}/metrics_{os.path.basename(os.path.dirname(m))}.json")
    with open(f"{run_dir}/executed.ipynb") as f:
        summary["notebook"] = notebook_report(json.load(f))
    save()
    if summary["notebook"]["first_error"]:
        raise RuntimeError(f"the notebook failed in cell {summary['notebook']['first_error']['cell']}")

# %%
try:
    if JOB.get("job") == "smoke":
        setup()
        run_tests()
        benchmark()
    elif JOB.get("job") == "train":
        setup()
        run_tests()
        train_runs()
    elif JOB.get("job") == "search":
        setup()
        run_tests()
        search_job()
    elif JOB.get("job") == "notebook":
        notebook_job()
    else:
        summary["error"] = f"unknown job {JOB.get('job')!r} in job.yaml"
except Exception as e:
    summary["error"] = f"{type(e).__name__}: {e}"
    summary["traceback"] = traceback.format_exc()[-3000:]
finally:
    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    _timer.cancel()
    save()
    print(json.dumps(summary, indent=1))
