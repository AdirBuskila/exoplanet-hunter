# AI-assisted (Claude): end-to-end check of the pipeline plus the classical baseline numbers.
"""Scores the TEST split (stars never used for training) with the box-search baseline and reports how
well it separates injected transits from empty windows.

Usage:
    python scripts/03_baseline_check.py --targets     # clean M dwarfs, sectors 99-108, per-star transits
    python scripts/03_baseline_check.py               # whatever is in data/processed/lc (smoke-test sample)
Outputs: results/baseline_mdwarf.json + baseline_mdwarf_completeness.png (--targets),
         otherwise results/baseline_check.json; and the matching *_examples.png.

Note: the 22 Nov 2026 numbers (baseline_check.json) scored every window, not only the test split.
"""
import argparse
import json
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from transit_hunter.baseline import box_search, completeness_by_snr, default_durations, recall_at_fpr, roc_auc
from transit_hunter.catalog import TOI_CSV, load_toi_table
from transit_hunter.config import LC_DIR, RESULTS_DIR, PipelineConfig
from transit_hunter.dataset import InjectionDataset, split_by_star, tic_of

_DS = None


def _init(ds):
    global _DS
    _DS = ds


def _score(job):
    rep, i = job
    _DS.set_epoch(rep)
    d = _DS.get_numpy(i)
    s, centre, dur = box_search(d["x"], default_durations(_DS.cfg.cadence_days))
    return rep, i, s, float(d["y"]), float(d["snr"]), centre, dur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", action="store_true", help="use the clean M-dwarf sample from mdwarf_targets.csv")
    ap.add_argument("--repeats", type=int, default=3, help="passes over the windows, each with new injections")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    cfg = PipelineConfig()
    paths = sorted(p for p in LC_DIR.glob("*.npz") if ".tmp" not in p.name)   # skip files being written
    star_table, tag, sample = None, "baseline_check", "all files in data/processed/lc"
    if args.targets:
        from transit_hunter.targets import TARGETS_CSV, clean_paths, load_targets
        if not TARGETS_CSV.exists():
            raise SystemExit("Run scripts/04_build_target_list.py first.")
        targets = load_targets()
        wanted = set(zip(targets["tic"], targets["sector"]))
        paths = [p for p in paths if (tic_of(p), int(p.name.split("_S")[1][:3])) in wanted]
        paths = clean_paths(paths, targets)
        star_table = targets[["tic", "radius", "mass"]].drop_duplicates("tic")
        tag, sample = "baseline_mdwarf", "clean M dwarfs, sectors 99-108"
    if not paths:
        raise SystemExit("No light curves found.")
    toi = load_toi_table() if TOI_CSV.exists() else None
    splits = split_by_star(paths, seed=42)
    print("Light curves per split:", {k: len(v) for k, v in splits.items()})
    test = splits["test"]

    # deterministic=False + set_epoch(rep) gives each repeat new injections; seed fixed for reproducibility
    ds = InjectionDataset(test, cfg, toi_table=toi, deterministic=False, seed=123, star_table=star_table)
    n_stars = len({tic_of(p) for p in test})
    print(f"Test split: {len(test)} light curves of {n_stars} stars -> {len(ds)} usable windows of {cfg.window} "
          f"points ({cfg.window * cfg.cadence_days:.1f} days at {cfg.cadence_min:.0f}-min cadence)")
    if len(ds) == 0:
        raise SystemExit("No usable windows.")

    jobs = [(rep, i) for rep in range(args.repeats) for i in range(len(ds))]
    with Pool(args.workers, initializer=_init, initargs=(ds,)) as pool:
        out = pool.map(_score, jobs, chunksize=64)
    scores = np.array([o[2] for o in out]); labels = np.array([o[3] for o in out]); snrs = np.array([o[4] for o in out])

    report = dict(
        sample=sample, split="test", n_stars=n_stars, n_light_curves=len(test),
        n_fallback_stars=int(ds.n_fallback_stars),
        n_windows=int(len(scores)), n_injected=int(labels.sum()),
        roc_auc=roc_auc(scores, labels),
        recall_at_1pct_fpr=recall_at_fpr(scores, labels, 0.01),
        median_empty_window_score=float(np.median(scores[labels == 0])),
        completeness_by_snr=completeness_by_snr(scores, labels, snrs, 0.01),
    )
    (RESULTS_DIR / f"{tag}.json").write_text(json.dumps(report, indent=1, default=float))
    print(f"\nBox-search baseline on {report['n_windows']} test windows ({report['n_injected']} with a transit):")
    print(f"  ROC AUC              {report['roc_auc']:.3f}")
    print(f"  recall at 1% FPR     {report['recall_at_1pct_fpr']:.3f}")
    print(f"  median score of empty windows  {report['median_empty_window_score']:.1f} sigma (pure white noise gives about 3-4)")
    if star_table is not None:
        print(f"  stars using the fallback M-dwarf size/density: {report['n_fallback_stars']}")
    print("  recovered fraction by expected SNR:")
    for r in report["completeness_by_snr"]:
        print(f"    SNR {r['snr_lo']:>4.0f}-{r['snr_hi']:<4.0f}  n={r['n']:<5d} recovered={r['recovered']:.2f}")

    if args.targets:
        rows = report["completeness_by_snr"]
        fig, ax = plt.subplots(figsize=(7, 4))
        labels_x = [f"{r['snr_lo']:.0f}-{r['snr_hi']:.0f}" if np.isfinite(r["snr_hi"]) else f">{r['snr_lo']:.0f}"
                    for r in rows]
        ax.bar(labels_x, [r["recovered"] for r in rows], color="tab:blue")
        ax.set_xlabel("expected transit SNR"); ax.set_ylabel("recovered at 1% false-positive rate")
        ax.set_ylim(0, 1); ax.set_title("Box-search baseline, clean M dwarfs (test split)")
        fig.tight_layout(); fig.savefig(RESULTS_DIR / f"{tag}_completeness.png", dpi=110)

    # Example figure: 3 injected (strong, medium, weak) and the 3 highest-scoring empty windows
    ds.set_epoch(0)
    first = [o for o in out if o[0] == 0]
    inj = sorted([o for o in first if o[3] == 1], key=lambda o: -o[4])
    emp = sorted([o for o in first if o[3] == 0], key=lambda o: -o[2])
    picks = ([inj[0], inj[len(inj) // 2], inj[-1]] if len(inj) >= 3 else inj) + emp[:3]
    plot_examples([(ds.get_numpy(o[1]), o[2], o[5], o[6]) for o in picks], RESULTS_DIR / f"{tag}_examples.png")
    print(f"\nSaved {RESULTS_DIR / (tag + '.json')} and figures")


def plot_examples(picks, path):
    fig, axes = plt.subplots(len(picks), 1, figsize=(11, 2.1 * len(picks)), sharex=False)
    for ax, (d, s, centre, dur) in zip(np.atleast_1d(axes), picks):
        t = d["time"] - d["time"][0]
        ax.plot(t, d["x"], ".", ms=2, color="0.3")
        if d["y"] == 1:
            ax.plot(t[d["mask"] > 0], d["x"][d["mask"] > 0], ".", ms=3, color="tab:red")
            title = f"INJECTED  depth={d['params'][0] * 1e6:.0f} ppm  duration={d['params'][1] * 24:.1f} h  expected SNR={d['snr']:.1f}"
        else:
            title = "EMPTY window"
        ax.axvline(t[min(centre, len(t) - 1)], color="tab:blue", lw=0.8, alpha=0.6)
        ax.set_title(f"{title}   |   box-search score = {s:.1f} sigma", fontsize=9, loc="left")
        ax.set_ylabel("flux / sigma")
    np.atleast_1d(axes)[-1].set_xlabel("days")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main()
