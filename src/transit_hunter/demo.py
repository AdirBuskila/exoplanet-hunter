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


def pick_demo_stars(sector: int, n: int, seed: int = 0, batch: int = 500, max_queries: int = 40,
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

# AI-assisted (Claude), 15 Dec: one part of the chosen detector removed at a time (run 10). diff_low / diff_high = 95% range
# of the change in findable recall when the test stars (and seeds) are drawn again, results file "Update 15 Dec 2026".
ABLATIONS = pd.DataFrame([
    dict(removed="nothing (chosen detector)", seeds=5, findable_recall_at_1pct=0.906, dice=0.931, diff_low=np.nan, diff_high=np.nan),
    dict(removed="transformer", seeds=5, findable_recall_at_1pct=0.886, dice=0.892, diff_low=-0.039, diff_high=0.002),
    dict(removed="transformer (network widened to the same size)", seeds=5, findable_recall_at_1pct=0.888, dice=0.891,   # run 12
         diff_low=-0.038, diff_high=0.005),
    dict(removed="redraw-the-dip loss", seeds=5, findable_recall_at_1pct=0.913, dice=0.931, diff_low=-0.009, diff_high=0.021),
    dict(removed="synthetic flares, spots, time reversal", seeds=4, findable_recall_at_1pct=0.905, dice=0.928, diff_low=-0.021,
         diff_high=0.021),
])

# AI-assisted (Claude), 15 Dec: detector and baseline with the same training data (run 11). "flipped noise" = a quarter of the
# empty training windows are turned upside down and labelled "no transit". The last two columns are false alarms: the share of
# such windows that pass the threshold of 1% false alarms. Results file, "Update 15 Dec 2026 (evening)".
EQUAL_TERMS = pd.DataFrame([
    dict(model="TransitUNet", flipped_noise_in_training=False, findable_recall_at_1pct=0.906, flipped_windows_pass=0.112,
         flare_windows_pass=0.0088),
    dict(model="AstroNet-style CNN", flipped_noise_in_training=False, findable_recall_at_1pct=0.867, flipped_windows_pass=0.088,
         flare_windows_pass=0.0075),
    dict(model="TransitUNet", flipped_noise_in_training=True, findable_recall_at_1pct=0.897, flipped_windows_pass=0.021,
         flare_windows_pass=0.0132),
    dict(model="AstroNet-style CNN", flipped_noise_in_training=True, findable_recall_at_1pct=0.851, flipped_windows_pass=0.029,
         flare_windows_pass=0.0143),
    # run 17 (16 Dec): two cures for AstroNet's vanishing signal; results file, "Update 16 Dec 2026 (run 17)"
    dict(model="AstroNet, He starting weights", flipped_noise_in_training=True, findable_recall_at_1pct=0.854,
         flipped_windows_pass=0.019, flare_windows_pass=0.0103),
    dict(model="AstroNet, batch normalization (strongest baseline)", flipped_noise_in_training=True, findable_recall_at_1pct=0.862,
         flipped_windows_pass=0.021, flare_windows_pass=0.0108),
])

# AI-assisted (Claude), 16 Dec: share of injected transits found at 1% false alarms, by strength of the dip (SNR). Networks: mean of
# 5 seeds, both trained with flipped noise (runs 11 and 17); box search: results/baseline_mdwarf.json. Same test stars.
RECOVERY_BY_SNR = pd.DataFrame(dict(
    snr=["0-4", "4-6", "6-8", "8-10", "10-15", "15-25", "> 25"],
    box_search=[0.014, 0.007, 0.019, 0.034, 0.108, 0.733, 0.994],
    astronet_best=[0.014, 0.137, 0.447, 0.681, 0.821, 0.956, 0.997],
    transit_unet=[0.023, 0.200, 0.620, 0.742, 0.866, 0.970, 0.997]))


def plot_recovery_by_snr(ax=None):
    """Full-scale recovery against the strength of the dip for the three methods."""
    import matplotlib.pyplot as plt
    ax = ax or plt.subplots(figsize=(8, 4))[1]
    x = np.arange(len(RECOVERY_BY_SNR))
    for col, label, color, marker in (("transit_unet", "TransitUNet (ours)", "#0072B2", "o"),
                                      ("astronet_best", "AstroNet (strongest version)", "#D55E00", "s"),
                                      ("box_search", "Box search", "#666666", "^")):
        ax.plot(x, 100 * RECOVERY_BY_SNR[col], marker=marker, color=color, lw=2, label=label)
    ax.set_xticks(x, RECOVERY_BY_SNR["snr"])
    ax.set(xlabel="strength of the dip (signal-to-noise ratio)", ylabel="injected transits found [%]", ylim=(0, 102),
           title="Found at 1% false alarms (project scale)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", frameon=False)
    return ax


# ---------------------------------------------------------------- part 2 (AI-assisted (Claude), 15 Dec): search + vetting
def load_demo_member(run_dir: Path, device):
    """The model a demo training run saved (train.run's out_dir), ready for the search code. fold = -1: the demo
    has no cross-fitting, so search only stars of the test split."""
    from .search import load_members
    run_dir = Path(run_dir)
    return next(m for m in load_members(run_dir.parent, device) if m.name == run_dir.name)


def star_table(stars: pd.DataFrame) -> dict[int, tuple[float, float]]:
    """TIC -> (radius, mass) in solar units, from pick_demo_stars' table."""
    return {int(r.tic): (float(r.radius), float(r.mass)) for r in stars.itertuples()}


def search_demo(paths, member, cfg, stars: pd.DataFrame, device, seed: int = 0, rules=None) -> dict:
    """The project's whole-light-curve search on a few light curves, three times each: as observed ("real"),
    upside down ("flipped": whatever is found there cannot be a planet, so it measures false alarms) and with one
    injected transit ("injected": measures how many are found). Returns a dict with one entry per variant:
    events (table, with lc = index in paths), flux (list of light curves), step_prob (list); and injections
    (one row per light curve: t0, snr, depth, recovered ...)."""
    from .dataset import load_binned, tic_of
    from .inject import star_density
    from .preprocess import detrend, robust_sigma
    from .search import EventRules, extract_events, inject_full, invert, search_many, window_starts

    device = torch_device(device)
    rules = rules or EventRules()
    info = star_table(stars)
    base = [load_binned(p, cfg) for p in paths]
    out, injections = {}, []
    for variant in ("real", "flipped", "injected"):
        items = []
        for k, (p, (t, f)) in enumerate(zip(paths, base)):
            if variant == "flipped":
                f = invert(f)
            elif variant == "injected":
                st = window_starts(f, cfg)
                if len(st):
                    r, m = info.get(tic_of(p), (np.nan, np.nan))
                    rho = star_density(m, r)
                    star = (r, rho) if np.isfinite(rho) else None
                    f, row = inject_full(t, f, st, star, np.random.default_rng([seed, k]), cfg)
                    injections.append(dict(lc=k, **row))
            items.append((t, f))
        events = []
        res = search_many(items, [member], device, cfg)
        pts = round(cfg.detrend_window_days / cfg.cadence_days)
        for k, ((t, f), r) in enumerate(zip(items, res)):
            if not len(r["starts"]):
                continue
            rel = detrend(np.asarray(f, float), pts)
            win = pd.DataFrame(dict(start=r["starts"], t_start=r["t_start"], prob_mean=r["prob_mean"],
                                    prob_std=r["prob_std"], **r["phys"]))
            ev = extract_events(t, rel, robust_sigma(rel), r["step_prob"], win, cfg, rules)
            ev.insert(0, "lc", k)
            events.append(ev)
        table = pd.concat(events, ignore_index=True) if events else pd.DataFrame(columns=["lc", "score"])
        out[variant] = dict(events=table, time=[t for t, _ in items], flux=[f for _, f in items],
                            step_prob=[r["step_prob"] for r in res])
    inj = pd.DataFrame(injections)
    ev = out["injected"]["events"]
    inj["recovered"] = [bool(len(g := ev[ev["lc"] == r.lc]) and
                             ((g["t_start"] <= r.t0) & (g["t_end"] >= r.t0)).any()) for r in inj.itertuples()]
    out["injections"] = inj
    return out


def torch_device(device):
    import torch
    return torch.device(device)


def false_alarm_table(found: dict, n_lc: int, scores=(0.5, 0.7, 0.9, 0.97)) -> pd.DataFrame:
    """Events per light curve above each score: as observed vs flipped. A cut is usable when the flipped column is
    far below the real one."""
    r, f = found["real"]["events"]["score"], found["flipped"]["events"]["score"]
    return pd.DataFrame([dict(score=s, real_per_lc=(r >= s).sum() / n_lc, flipped_per_lc=(f >= s).sum() / n_lc)
                         for s in scores])


def vet_events(events: pd.DataFrame, found: dict, paths, stars: pd.DataFrame) -> pd.DataFrame:
    """The project's light-curve vetting (vetting.vet_event + flags) on events of one search variant."""
    from .dataset import tic_of
    from .vetting import flags_for, vet_event
    info = star_table(stars)
    rows = []
    for e in events.itertuples():
        r, m = info.get(tic_of(paths[e.lc]), (np.nan, np.nan))
        v = vet_event(found["time"][e.lc], found["flux"][e.lc], e.t_start, e.t_end, r_star=r, m_star=m)
        flags = flags_for(v)
        rows.append(dict(lc=e.lc, t_mid=e.t_mid, score=e.score, local_snr=v["local_snr"],
                         radius_earth=v["radius_earth"], min_period_d=v["min_period_d"], flags=", ".join(flags),
                         passes=not flags))
    return pd.DataFrame(rows, columns=["lc", "t_mid", "score", "local_snr", "radius_earth", "min_period_d", "flags",
                                       "passes"])


# A confirmed planet with short dips the project's search found: TOI-672 b (public, ExoFOP/NASA archive; Neptune-size,
# period 3.63 days, red dwarf). Values from the ExoFOP TOI table of 22 Nov 2026.
KNOWN_PLANET = dict(name="TOI-672 b", tic=151825527, sector=100, period=3.633583,
                    epoch_btjd=1546.478904, radius=0.544, mass=0.54)
