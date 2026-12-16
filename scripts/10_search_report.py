# AI-assisted (Claude): turn the Kaggle search outputs into events, measure the search, write the report.
"""Usage:
    python scripts/10_search_report.py --outputs results/kaggle/<date>/outputs/search --date <YYYY-MM-DD>
        [--runs "results/kaggle/<date>/outputs/cf_f*_s*"] [--plots 200] [--no-tune]

Reads the per-step probabilities and window scores of job: search (real, inverted, injected light curves),
then on CPU:
  1. tunes the event rules on the TUNING injections only (fold 0 + half of the all-model stars),
  2. extracts events with the chosen rules, adds flags (known TOI, EB, deep dip, near a gap) and duos,
  3. measures false alarms (inverted), completeness (injected, reporting stars only) and known-TOI recovery.
Writes PRIVATE tables and plots to results/candidates/search_<date>/ (git-ignored: TIC numbers of new
events must not go into the public repo) and the committed summary results/search_<date>.md (aggregate
numbers and known-TOI results only). Design: docs/superpowers/specs/2026-12-05-sector-search-design.md.
"""
import argparse
import glob
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.config import CATALOG_DIR, LC_DIR, RESULTS_DIR, PipelineConfig
from transit_hunter.dataset import FOLD_CSV_NAME, load_binned, read_folds
from transit_hunter.preprocess import detrend, robust_sigma
from transit_hunter.search import (EventRules, add_flags, covered_mask, extract_events, false_alarm_curve,
                                   flag_duos, inject_full, invert, recovered, star_flags, toi_recovery,
                                   tune_rules, tuning_mask, window_starts)

SCORES = (0.1, 0.3, 0.5, 0.7, 0.9)
SNR_BINS = (0, 4, 7, 10, 15, 25, np.inf)
FINDABLE_SNR = 7.0


class Variant:
    """One variant's light curves, ready for event extraction (detrended flux, sigma, step probs, windows)."""

    def __init__(self, name, folder: Path, base: dict, cfg: PipelineConfig, seed: int, stars: dict):
        self.name = name
        self.lcs = pd.read_csv(folder / "lightcurves.csv")
        win = pd.read_csv(folder / "windows.csv.gz")
        self.windows = {k: g.reset_index(drop=True) for k, g in win.groupby("lc_id")}
        st = np.load(folder / "steps.npz")
        self.data = {}
        inj = pd.read_csv(folder / "injections.csv") if (folder / "injections.csv").exists() else None
        self.injections = inj
        inj_rows = {int(r["lc_id"]): r for _, r in inj.iterrows()} if inj is not None else {}
        tic_of_lc = dict(zip(self.lcs["lc_id"], self.lcs["tic"]))
        pts = round(cfg.detrend_window_days / cfg.cadence_days)
        # AI-assisted (Claude), 15 Dec: read once; st["prob"] inside the loop unpacked the whole file per light curve
        probs = st["prob"]
        for lc_id, off, n in zip(st["lc_id"], st["offset"], st["n"]):
            time, flux = base[int(lc_id)]
            if len(flux) != n:
                raise ValueError(f"{name}: light curve {lc_id} has {len(flux)} points locally, {n} on Kaggle")
            if name == "inverted":
                flux = invert(flux)
            elif name == "injected" and int(lc_id) in inj_rows:
                flux, info = inject_full(time, flux, window_starts(flux, cfg), stars.get(int(tic_of_lc[lc_id])),
                                         np.random.default_rng([seed, int(lc_id)]), cfg)
                ref = inj_rows[int(lc_id)]   # every parameter must match what the models saw on Kaggle
                bad = [k for k in ("t0", "duration", "depth", "rp_earth", "rp", "b", "snr")
                       if not np.isclose(info[k], ref[k], rtol=1e-6, atol=1e-9)]
                if bad or bool(info["fallback"]) != bool(ref["fallback"]):
                    raise ValueError(f"injection of light curve {lc_id} does not match the Kaggle run "
                                     f"({bad or ['fallback']}); local data or settings differ")
            rel = detrend(np.asarray(flux, float), pts)
            self.data[int(lc_id)] = (rel.astype(np.float32), robust_sigma(rel),
                                     probs[off:off + n].astype(np.float32))

    def events(self, rules: EventRules, cfg, base, lc_ids=None) -> pd.DataFrame:
        parts = []
        for row in self.lcs.itertuples():
            if lc_ids is not None and row.lc_id not in lc_ids:
                continue
            win = self.windows.get(row.lc_id)
            if win is None:
                continue
            rel, sig, prob = self.data[row.lc_id]
            ev = extract_events(base[row.lc_id][0], rel, sig, prob, win, cfg, rules)
            if len(ev):
                parts.append(ev.assign(lc_id=row.lc_id, tic=row.tic, sector=row.sector, group=row.group,
                                       n_models=row.n_models))
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
            columns=["lc_id", "tic", "sector", "group", "n_models", "t_start", "t_end", "score", "depth",
                     "duration_h", "snr"])


def fold_of(run: str) -> str:
    """"f0" from cf_f0_s1 and from cf_inv_f0_s1 (AI-assisted (Claude), 15 Dec: it took the 2nd part, "inv")."""
    return run.split("_")[-2]


def completeness(inj: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for g in sorted(inj["group"].unique()):
        sub = inj[inj["group"] == g]
        for lo, hi in zip(SNR_BINS[:-1], SNR_BINS[1:]):
            b = sub[(sub["snr"] >= lo) & (sub["snr"] < hi)]
            rows.append(dict(group=g, snr=f"{lo:g}-{hi:g}", n=len(b),
                             recovered=float(b["recovered"].mean()) if len(b) else np.nan))
    return pd.DataFrame(rows)


DEPTH_BINS_PPT = (0, 1, 3, 10, np.inf)
# AI-assisted (Claude), 15 Dec: finer above 0.9 (the old grid stopped at 0.95, so a cut above that was "none")
CUT_GRID = tuple(np.round(np.arange(0.1, 0.9, 0.05), 2)) + tuple(np.round(np.arange(0.9, 1.0, 0.01), 2)) + (0.995, 0.999)
CUT_NOISE = 0.01   # suggested cut: at most 1 noise event per 100 light curves (Claude's call; the cut is Adir's)


def completeness_by_depth(inj: pd.DataFrame) -> pd.DataFrame:
    rows = []
    ppt = inj["depth"] * 1e3
    for g in sorted(inj["group"].unique()):
        for lo, hi in zip(DEPTH_BINS_PPT[:-1], DEPTH_BINS_PPT[1:]):
            b = inj[(inj["group"] == g) & (ppt >= lo) & (ppt < hi)]
            rows.append(dict(group=g, depth_ppt=f"{lo:g}-{hi:g}", n=len(b),
                             recovered=float(b["recovered"].mean()) if len(b) else np.nan))
    return pd.DataFrame(rows)


def suggested_cuts(inverted, injected, inj_report, lcs) -> pd.DataFrame:
    """Per group: the lowest score with at most CUT_NOISE noise events per light curve (inverted run), and
    the completeness of findable reporting injections (SNR >= 7) with events at or above that score."""
    rows = []
    fa = false_alarm_curve(inverted, lcs, CUT_GRID)
    for g in sorted(lcs["group"].unique()):
        f = fa[(fa["group"] == g) & (fa["events_per_lc"] <= CUT_NOISE)]
        if not len(f):
            rows.append(dict(group=g, suggested_score=np.nan, noise_events_per_lc=np.nan, findable_completeness=np.nan))
            continue
        s = float(f["score"].min())
        sub = inj_report[(inj_report["group"] == g) & (inj_report["snr"] >= FINDABLE_SNR)]
        ev = injected[injected["score"] >= s] if len(injected) else injected
        rows.append(dict(group=g, suggested_score=s,
                         noise_events_per_lc=float(f.loc[f["score"] == s, "events_per_lc"].iloc[0]),
                         findable_completeness=float(recovered(sub, ev).mean()) if len(sub) else np.nan))
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    cols = list(df.columns)
    fmt = lambda v: (format(v, floatfmt) if isinstance(v, (float, np.floating)) and np.isfinite(v)
                     else "-" if isinstance(v, (float, np.floating)) else str(v))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def plot_events(events, variant, base, cfg, out_dir: Path, n: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, e in enumerate(events.sort_values("score", ascending=False).head(n).itertuples(), 1):
        time = base[e.lc_id][0]
        rel, _, prob = variant.data[e.lc_id]
        m = (time > e.t_mid - 1.5) & (time < e.t_mid + 1.5)
        fig, ax = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True, height_ratios=(2, 1))
        ax[0].plot(time[m], rel[m] * 1e3, ".", ms=2, color="0.3")
        ax[0].axvspan(e.t_start, e.t_end, color="tab:orange", alpha=0.2)
        ax[0].set_ylabel("detrended flux (ppt)")
        ax[0].set_title(f"TIC {e.tic} S{e.sector}  score {e.score:.2f}  depth {e.depth * 1e3:.1f} ppt  "
                        f"{e.duration_h:.1f} h  SNR {e.snr:.0f}", fontsize=9)
        ax[1].plot(time[m], prob[m], color="tab:blue")
        ax[1].set_ylim(-0.02, 1.02)
        ax[1].set_ylabel("p(transit)")
        ax[1].set_xlabel("time (BTJD)")
        fig.tight_layout()
        fig.savefig(out_dir / f"top_{k:03d}_TIC{e.tic}_S{e.sector}.png", dpi=110)
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", required=True, help="the search/ folder downloaded from Kaggle")
    ap.add_argument("--date", required=True)
    ap.add_argument("--lc-dir", default=str(LC_DIR))
    ap.add_argument("--catalog-dir", default=str(CATALOG_DIR))
    ap.add_argument("--md", help="committed summary (default results/search_<date>.md)")
    ap.add_argument("--private", help="private folder (default results/candidates/search_<date>)")
    ap.add_argument("--runs", help="glob of the cf_* run folders (for the cross-validated metrics)")
    ap.add_argument("--plots", type=int, default=200)
    ap.add_argument("--rules", type=float, nargs=2, metavar=("STEP_THR", "MIN_DUR_MIN"),   # AI-assisted (Claude), 16 Dec
                    help="use these event rules (a small new sector uses the ones chosen on the big search)")
    ap.add_argument("--no-tune", action="store_true", help="use the starting event rules")
    ap.add_argument("--events-only", action="store_true",   # AI-assisted (Claude), 16 Dec
                    help="write only the private event tables, from the real and flipped runs; vetting can start while "
                         "the injected run is still going (needs --rules or --no-tune; no committed summary)")
    args = ap.parse_args(argv)
    if args.events_only and not (args.rules or args.no_tune):
        ap.error("--events-only cannot tune the event rules: give --rules or --no-tune")

    outputs, cat = Path(args.outputs), Path(args.catalog_dir)
    md_path = Path(args.md or RESULTS_DIR / f"search_{args.date}.md")
    private = Path(args.private or RESULTS_DIR / "candidates" / f"search_{args.date}")
    settings = json.loads((outputs / "settings.json").read_text())
    cfg = replace(PipelineConfig(), **settings["pipeline"])
    folds = read_folds(cat / FOLD_CSV_NAME)
    targets = pd.read_csv(cat / "mdwarf_targets.csv")
    from transit_hunter.search import _star_lookup
    stars = _star_lookup(targets)
    toi = None
    if (cat / "exofop_toi.csv").exists():
        from transit_hunter.catalog import load_toi_table
        toi = load_toi_table(cat / "exofop_toi.csv")

    lcs = pd.read_csv(outputs / "real" / "lightcurves.csv")
    base = {int(r.lc_id): load_binned(Path(args.lc_dir) / r.file, cfg) for r in lcs.itertuples()}
    print(f"{len(lcs)} light curves loaded; window limit {cfg.max_nan_frac:.0%} missing")
    var = {v: Variant(v, outputs / v, base, cfg, settings["seed"], stars)
           for v in ("real", "inverted", "injected") if (outputs / v).exists()
           and not (args.events_only and v == "injected")}

    tune = np.zeros(len(lcs), bool) if args.rules else tuning_mask(lcs, folds)   # given rules: nothing is tuned here
    tune_ids, report_ids = set(lcs.loc[tune, "lc_id"]), set(lcs.loc[~tune, "lc_id"])
    inj = None if args.events_only else var["injected"].injections.merge(lcs[["lc_id", "group"]], on="lc_id")
    rules, grid = EventRules(), None
    if args.rules:
        rules = EventRules(step_thr=args.rules[0], min_dur_min=args.rules[1])
    elif not args.no_tune:
        inj_t = inj[inj["lc_id"].isin(tune_ids) & (inj["snr"] >= FINDABLE_SNR)]
        n_tune = max(len(tune_ids), 1)

        def evaluate(r):
            ev_i = var["injected"].events(r, cfg, base, set(inj_t["lc_id"]))
            ev_n = var["inverted"].events(r, cfg, base, tune_ids)
            rec = float(recovered(inj_t, ev_i).mean()) if len(inj_t) else 0.0
            return rec, float((ev_n["score"] >= 0.5).sum() / n_tune) if len(ev_n) else 0.0
        rules, grid = tune_rules(evaluate)
        print("chosen rules:", asdict(rules))

    real = var["real"].events(rules, cfg, base)
    sflags = star_flags(targets)   # star level: any flagged sector flags the star (review fix)
    toi_by = {t: g for t, g in toi.groupby("tic")} if toi is not None else {}
    flagged = []
    for (lc_id, tic, sector), g in real.groupby(["lc_id", "tic", "sector"]):
        row = sflags.loc[tic] if tic in sflags.index else pd.Series(dtype=object)
        ev = add_flags(g.drop(columns=["tic", "sector", "n_models"]), tic, sector, base[lc_id][0],
                       base[lc_id][1], row, toi_by.get(tic, pd.DataFrame()), int(g["n_models"].iloc[0]), cfg)
        flagged.append(ev)
    real = flag_duos(pd.concat(flagged, ignore_index=True)) if flagged else real.assign(
        known_toi=False, is_eb=False, deep_dip=False, known_object=False, near_gap=False, duo=False)
    inverted = var["inverted"].events(rules, cfg, base)
    if not args.events_only:
        injected = var["injected"].events(rules, cfg, base)
        inj["recovered"] = recovered(inj, injected)
        inj["tuning"] = inj["lc_id"].isin(tune_ids)

    # private tables and plots
    private.mkdir(parents=True, exist_ok=True)
    real.sort_values("score", ascending=False).to_csv(private / "events.csv", index=False)
    inverted.to_csv(private / "inverted_events.csv", index=False)
    if not args.events_only:
        injected.to_csv(private / "injected_events.csv", index=False)
        inj.to_csv(private / "injections_recovered.csv", index=False)
    per_lc = lcs.merge(real.groupby("lc_id").agg(n_events=("score", "size"), max_score=("score", "max")),
                       on="lc_id", how="left").fillna({"n_events": 0})
    stars_tab = per_lc.groupby("tic").agg(group=("group", "first"), sectors=("sector", lambda s: " ".join(map(str, s))),
                                          searched_frac=("searched_frac", "mean"), n_events=("n_events", "sum"),
                                          max_score=("max_score", "max")).reset_index()
    stars_tab.to_csv(private / "stars.csv", index=False)
    if args.plots and len(real):
        plot_events(real, var["real"], base, cfg, private / "plots", args.plots)

    if args.events_only:
        print(false_alarm_curve(inverted, lcs, CUT_GRID).to_string(index=False))
        print(f"events only: wrote {private}; no committed summary")
        return 0

    # measurements (aggregate only)
    fa = false_alarm_curve(inverted, lcs, SCORES)
    inj_report = inj[inj["lc_id"].isin(report_ids)]
    comp = completeness(inj_report)
    comp_depth = completeness_by_depth(inj_report)
    cuts = suggested_cuts(inverted, injected, inj_report, lcs)
    unflagged = real[~(real["known_toi"] | real["is_eb"] | real["deep_dip"] | real["known_object"])] \
        if len(real) else real
    counts = pd.DataFrame([dict(group=g, score=s, events=int(((real["group"] == g) & (real["score"] >= s)).sum()),
                                new_star_events=int(((unflagged["group"] == g) & (unflagged["score"] >= s)).sum()))
                           for g in sorted(lcs["group"].unique()) for s in SCORES])
    searched = lcs.groupby("group").agg(light_curves=("lc_id", "size"), stars=("tic", "nunique"),
                                        mean_searched_frac=("searched_frac", "mean")).reset_index()
    toi_rec = pd.DataFrame()
    if toi is not None:
        info = {}
        for r in lcs.itertuples():
            w = var["real"].windows.get(r.lc_id)
            t, f = base[r.lc_id]
            st = w["start"].to_numpy() if w is not None else []
            info[r.lc_id] = (r.tic, t, covered_mask(len(f), st, cfg) & np.isfinite(f))
        toi_rec = toi_recovery(real, info, toi)
        if len(toi_rec):   # expected SNR of each predicted transit from the catalogue depth and duration
            sig = {k: v[1] for k, v in var["real"].data.items()}
            toi_rec["snr"] = (toi_rec["depth_ppm"] * 1e-6 / toi_rec["lc_id"].map(sig)
                              * np.sqrt(toi_rec["duration_days"] / cfg.cadence_days))

    lines = [f"# Whole-sector search, {args.date}", "",
             "AI-assisted (Claude), made by `scripts/10_search_report.py`. Aggregate numbers only: the event list "
             "with TIC numbers is private (results/candidates/, git-ignored). These are events and candidates, "
             "not discoveries.", "",
             f"Models: {', '.join(settings['models'])}. Windows with up to {cfg.max_nan_frac:.0%} missing points "
             "are searched. Clean stars are scored only by the 3 models that never trained on them (`clean`); "
             "deep-dip and known-object stars by all models (`all15`).", "",
             "## Light curves searched", "", md_table(searched), "",
             "## Event rules", "",
             f"Chosen: per-step probability > {rules.step_thr}, runs closer than {rules.merge_gap_h} h merged, "
             f"runs shorter than {rules.min_dur_min:g} min dropped, events with score >= {rules.keep_score} kept."
             + ("" if grid is None else " Tuned on the tuning stars only (fold 0 + half of the all15 stars): "
                "the most recovered findable injections (SNR >= 7) without more noise events than the starting "
                "rules (0.5 / 30 min).")]
    if grid is not None:
        lines += ["", md_table(grid)]
    lines += ["", "## False alarms (inverted light curves)", "",
              "Events per light curve with score >= s when every light curve is flipped upside down "
              "(real dips become bumps; noise, flares' leftovers and systematics stay).", "", md_table(fa), "",
              "## Completeness (injected transits, reporting stars only)", "",
              "One batman transit injected per light curve (per-star sizes as in training); recovered = an "
              "event contains the injected mid-time. Stars used for tuning are excluded.", "",
              md_table(comp), "", "Completeness by depth (reporting stars):", "", md_table(comp_depth), "",
              "## Suggested cut", "",
              f"Lowest score with at most {CUT_NOISE} noise events per light curve (one per "
              f"{1 / CUT_NOISE:.0f} light curves), and the completeness for findable (SNR >= {FINDABLE_SNR:g}) "
              "reporting injections at that score. A suggestion only: the vetting cut is Adir's decision.", "",
              md_table(cuts), "", "## Events in the real light curves", "",
              "Counts only. `new_star_events` leaves out events on known TOI transits and on stars that are "
              "known eclipsing binaries, deep-dip flagged (any sector) or known objects (TOI, CTOI, known planet).", "", md_table(counts), "",
              f"Duo flags (2+ similar events on one star): {int(real['duo'].sum()) if len(real) else 0} events "
              f"on {int(real.loc[real['duo'], 'tic'].nunique()) if len(real) else 0} stars.", "",
              "## Known TOI recovery", ""]
    if len(toi_rec):
        tr = toi_rec.assign(depth=pd.cut(toi_rec["depth_ppm"], [0, 1000, 3000, 10000, np.inf],
                                         labels=["<1000 ppm", "1000-3000", "3000-10000", ">10000"]))
        by_depth = tr.groupby("depth", observed=False).agg(predicted_transits=("recovered", "size"),
                                                           recovered=("recovered", "mean")).reset_index()
        by_snr = tr.assign(snr_bin=pd.cut(tr["snr"], list(SNR_BINS))).groupby("snr_bin", observed=False).agg(
            predicted_transits=("recovered", "size"), recovered=("recovered", "mean")).reset_index()
        by_snr["snr_bin"] = by_snr["snr_bin"].astype(str)
        per_toi = tr.groupby("toi").agg(predicted=("recovered", "size"), recovered=("recovered", "sum"),
                                        depth_ppm=("depth_ppm", "first")).reset_index()
        per_toi["toi"] = per_toi["toi"].map(lambda v: f"{v:.2f}")   # keep the planet number (.01, .02)
        lines += [f"{len(toi_rec)} predicted TOI transits fall on searched data; {int(toi_rec['recovered'].sum())} "
                  "became events.", "", "Recovery by depth:", "", md_table(by_depth), "", "Recovery by expected SNR:", "",
                  md_table(by_snr), "", md_table(per_toi, ".0f")]
    else:
        lines += ["No predicted TOI transit falls on searched data."]
    if args.runs:
        mets = []
        for d in sorted(glob.glob(args.runs)):
            p = Path(d) / "metrics.json"
            if p.exists():
                t = json.loads(p.read_text())["test"]
                mets.append(dict(run=Path(d).name, fold=fold_of(Path(d).name),
                                 findable_auc=t["roc_auc_findable"], findable_r1=t["recall_at_1pct_fpr_findable"]))
        if mets:
            m = pd.DataFrame(mets)
            per_fold = m.groupby("fold")[["findable_auc", "findable_r1"]].mean().reset_index()
            lines += ["", "## Cross-validated detection (held-out fold = test)", "",
                      "Mean of each fold's 3 models (single models, not an ensemble).", "", md_table(per_fold),
                      "", f"All {len(m)} models: findable AUC {m['findable_auc'].mean():.3f}, findable recall at "
                      f"1% FPR {m['findable_r1'].mean():.3f} (range {m['findable_r1'].min():.3f}-"
                      f"{m['findable_r1'].max():.3f})."]
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {md_path} and {private}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
