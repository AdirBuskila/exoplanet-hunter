# AI-assisted (Claude), 14 Dec: helpers for the course notebook (notebooks/transit_hunter.ipynb).
"""Small, self-contained steps that let a person rerun the project at demo scale in Colab or Kaggle:
pick a few hundred M dwarfs of one TESS sector, download their light curves, score windows with the
box-search baseline, and put demo and full-scale numbers side by side.

The full project used 17,284 light curves (sectors 99-108) and Kaggle GPU runs; the notebook repeats the
same code on a small sample so that it finishes in well under an hour on one free GPU.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .baseline import box_search, default_durations
from .metrics import window_metrics


def pick_demo_stars(sector: int, n: int, seed: int = 0, batch: int = 500, max_queries: int = 20,
                    targets_fn: Callable | None = None, params_fn: Callable | None = None) -> pd.DataFrame:
    """n random M dwarfs (same cut as the project: targets.select_mdwarfs) among the 2-minute targets of one
    sector. Queries the TESS Input Catalog in batches of `batch` random targets until n are found, so a demo
    never has to look up all ~20,000 targets of a sector. Returns DataFrame[tic, sector, teff, logg, radius,
    mass, tmag]."""
    from .targets import fetch_sector_targets, fetch_tic_params, select_mdwarfs

    targets_fn = targets_fn or fetch_sector_targets
    params_fn = params_fn or (lambda tics: fetch_tic_params(tics, verbose=False))
    tics = targets_fn([sector])["tic"].to_numpy()
    tics = np.random.default_rng(seed).permutation(tics)
    found = []
    for q in range(max_queries):
        chunk = tics[q * batch:(q + 1) * batch]
        if len(chunk) == 0:
            break
        found.append(select_mdwarfs(params_fn(chunk)))
        if sum(len(f) for f in found) >= n:
            break
    if not found:
        return pd.DataFrame(columns=["tic", "sector", "teff", "logg", "radius", "mass", "tmag"])
    df = pd.concat(found, ignore_index=True).drop_duplicates("tic").head(n).reset_index(drop=True)
    df.insert(1, "sector", int(sector))
    return df


def download_demo(stars: pd.DataFrame, out_dir: Path, workers: int = 8, cache_dir: Path | None = None,
                  urls_fn: Callable | None = None, fetch_fn: Callable | None = None) -> list[Path]:
    """Download the SPOC 2-minute light curve of each (tic, sector) row into out_dir as .npz (existing files
    are kept). Uses the per-sector MAST download script (one URL per light curve), as the project does.
    Returns the paths that exist afterwards; stars without a light curve are skipped."""
    from .download import download_lc_url, lc_path, sector_lc_urls

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    urls_fn = urls_fn or (lambda s: sector_lc_urls(s, cache_dir or out_dir.parent))
    fetch_fn = fetch_fn or (lambda url, tic: download_lc_url(url, tic, out_dir=out_dir))
    urls = {}
    for s in sorted(set(int(x) for x in stars["sector"])):
        urls.update(urls_fn(s))
    jobs = []
    for tic, sector in zip(stars["tic"].astype(int), stars["sector"].astype(int)):
        if lc_path(tic, sector, out_dir=out_dir).exists():
            continue
        if (tic, sector) in urls:
            jobs.append((urls[(tic, sector)], tic))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(lambda j: fetch_fn(*j), jobs))
    return sorted(p for p in out_dir.glob("TIC*_SPOC.npz") if ".tmp" not in p.name)


def box_scores(ds, max_windows: int = 0) -> dict:
    """Box-search baseline on every window of an InjectionDataset (deterministic=True for a fixed set).
    Returns arrays score, y, snr (one per window)."""
    n = len(ds) if not max_windows else min(len(ds), max_windows)
    durs = default_durations(ds.cfg.cadence_days)
    score, y, snr = np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        d = ds.get_numpy(i)
        score[i] = box_search(d["x"], durs)[0]
        y[i], snr[i] = float(d["y"]), float(d["snr"])
    return dict(score=score, y=y, snr=snr)


def summary_row(name: str, scores, labels, snr) -> dict:
    """One row of the comparison table: ROC AUC and recall at 1% false alarms, on all windows and on the
    'findable' ones (injected SNR >= 7, the project's definition)."""
    m = window_metrics(scores, labels, snr)
    return dict(method=name, roc_auc=m["roc_auc"], recall_at_1pct_fpr=m["recall_at_1pct_fpr"],
                roc_auc_findable=m["roc_auc_findable"],
                recall_at_1pct_fpr_findable=m["recall_at_1pct_fpr_findable"])


def metrics_row(name: str, metrics: dict) -> dict:
    """The same row from a train.run() metrics dict (its test split)."""
    t = metrics["test"]
    return dict(method=name, roc_auc=t["roc_auc"], recall_at_1pct_fpr=t["recall_at_1pct_fpr"],
                roc_auc_findable=t["roc_auc_findable"],
                recall_at_1pct_fpr_findable=t["recall_at_1pct_fpr_findable"])


# Full-scale results of the project (test split of clean M dwarfs, recall at 1% false alarms on findable
# transits, SNR >= 7; mean of the seeds). Every number is copied from the committed results file named in
# `source`; the notebook shows them next to its own demo-scale numbers.
_RES = "results/model_results_2026-11-29.md (table 'Update 2 Dec')"
FULL_SCALE = pd.DataFrame([
    dict(method="Box search (classical baseline)", seeds=1, findable_recall_at_1pct=np.nan,
         all_recall_at_1pct=0.130, source="results/baseline_mdwarf.json"),
    dict(method="AstroNet-style CNN, 40 epochs (baseline)", seeds=5, findable_recall_at_1pct=0.867,
         all_recall_at_1pct=0.217, source=_RES),
    dict(method="TransitUNet, physics head trained jointly", seeds=5, findable_recall_at_1pct=0.867,
         all_recall_at_1pct=0.214, source=_RES),
    dict(method="TransitUNet, no physics head", seeds=5, findable_recall_at_1pct=0.908,
         all_recall_at_1pct=0.240, source=_RES),
    dict(method="TransitUNet, physics head detached (chosen)", seeds=5, findable_recall_at_1pct=0.906,
         all_recall_at_1pct=0.239, source=_RES),
])
