# AI-assisted (Claude): does the cure for "two transits in one window" (run 24) also work on REAL planets? 24 Dec 2026.
"""Usage:
    python scripts/64_real_neighbours.py --date <d> --download        light curves of known planets (safe to stop and start again)
    for i in 0 1 2 3; do python scripts/64_real_neighbours.py --date <d> --part $i/4 --one "<runs>/unet_detloc_noise_s?" --two "<runs>/unet_detloc_noise_two10_s?" & done; wait
    python scripts/64_real_neighbours.py --date <d>      seconds: joins the parts and writes results/real_neighbours_<d>.md (counts only)

Script 63 showed with ARTIFICIAL transits that networks trained with a second transit in 10% of the transit windows ("two") no longer distrust a dip
because an equal one is 1-3 days away; networks trained with at most one ("one") do. Here both groups search real transits of known planets.
Sample: ExoFOP objects not called false, the only listed object of their star, period 1.5-3.5 days, transit 1.5-6 hours, no star of our own training
table. One light curve (2 minutes, random sector) and one transit (random) per star, strength 8-20 from the catalogue depth and the noise of that light curve.
Three versions of each light curve, transits taken out as in script 60:
  alone   only the chosen transit is left;   pair   also its nearest neighbour;   all   nothing is taken out (3-4 transits per window).
Rule, written before any score: the cure WORKS ON REAL TRANSITS if, for "pair", the share above the cut is higher for "two" than for "one" over the whole
95% range (stars resampled). Cuts: those of script 63 (0.96 and 0.95, from upside-down M dwarfs). "alone" and "all" are reported whatever they show.
Check of the cuts: the light curves without any transit, upside down; how often does each group see something there?
Most of these stars are Sun-like, not M dwarfs, and nearly all these planets are larger than the ones we look for.
"""
import argparse
import importlib.util
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.catalog import load_toi_table
from transit_hunter.config import CATALOG_DIR, DATA, RESULTS_DIR, ROOT, PipelineConfig
from transit_hunter.dataset import FOLD_CSV_NAME, load_binned
from transit_hunter.download import download_lc_url, is_valid_npz, lc_path, sector_lc_urls
from transit_hunter.known_transits import expected_snr
from transit_hunter.preprocess import detrend, robust_sigma

FOLDER, LISTS = DATA / "processed" / "real_neighbours", DATA / "processed" / "known_transits" / "lists"
TOI_FILE = CATALOG_DIR / "exofop_toi_2026-12-23.csv"
N_LCS, SNR, CUTS, VERSIONS = 300, (8.0, 20.0), {"one": 0.96, "two": 0.95}, ("alone", "pair", "all")
PRIV = RESULTS_DIR / "candidates"


def _script(name: str):
    spec = importlib.util.spec_from_file_location("s" + name[:2], Path(__file__).with_name(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rough_snr(tmag, depth_ppm, hours) -> np.ndarray:
    """Strength guessed from brightness alone, only to avoid useless downloads. Noise per hour: medians of 383 light curves of known planets' stars."""
    noise = np.exp(np.interp(np.asarray(tmag, float), np.arange(6.5, 15), np.log([64, 79, 102, 169, 259, 479, 945, 1849, 4446])))
    return np.asarray(depth_ppm) * np.sqrt(np.asarray(hours)) / noise


def select(toi: pd.DataFrame, trained) -> pd.DataFrame:
    h = toi["duration_days"] * 24
    ok = (toi.groupby("tic")["toi"].transform("size") == 1) & ~toi["disposition"].isin(["FP", "FA"]) & ~toi["tic"].isin(list(trained))
    ok &= toi["period"].between(1.5, 3.5) & h.between(1.5, 6) & np.isfinite(toi["epoch_btjd"]) & (toi["depth_ppm"] > 0)
    ok &= pd.Series(rough_snr(toi["tmag"], toi["depth_ppm"], h), index=toi.index).between(SNR[0] / 1.5, SNR[1] * 1.5)
    return toi[ok].reset_index(drop=True)


def download() -> None:
    (FOLDER / "lc").mkdir(parents=True, exist_ok=True)
    t = select(load_toi_table(TOI_FILE), pd.read_csv(CATALOG_DIR / FOLD_CSV_NAME)["tic"])
    urls: dict = {}
    for s in sorted(int(p.stem.split("_")[2]) for p in LISTS.glob("tesscurl_sector_*_lc.sh")):
        for (tic, sector), url in sector_lc_urls(s, LISTS).items():
            urls.setdefault(tic, {})[sector] = url
    rows = [dict(tic=int(r.tic), toi=r.toi, sector=int(np.random.default_rng([64, int(r.tic)]).choice(sorted(urls[r.tic])))) for r in t.itertuples() if r.tic in urls]
    jobs = pd.DataFrame(rows).sample(frac=1, random_state=64).head(N_LCS)
    print(f"{len(t)} objects fit, {len(rows)} with 2-minute data, {len(jobs)} to download", flush=True)

    def one(r):
        p = lc_path(r.tic, r.sector, out_dir=FOLDER / "lc")
        return is_valid_npz(p) or download_lc_url(urls[r.tic][r.sector], r.tic, FOLDER / "lc") is not None
    with ThreadPoolExecutor(12) as pool:
        jobs["ok"] = list(pool.map(one, jobs.itertuples()))
    jobs.to_csv(FOLDER / "sample.csv", index=False)
    print(jobs["ok"].value_counts().to_string(), flush=True)


def choose(time, seen, times, dur: float, cadence: float, rng):
    """(chosen transit, its nearest neighbour): both with at least 70% of their points; None if there is no such pair."""
    full = [t for t in times if (seen & (np.abs(time - t) <= dur / 2)).sum() >= 0.7 * dur / cadence]
    # the neighbours before and after a transit are equally far away up to rounding, so both count as nearest
    pairs = [(a, b) for a in full for b in full if 0 < abs(a - b) < 1.01 * min(abs(a - c) for c in times if c != a)]
    return pairs[int(rng.integers(len(pairs)))] if pairs else None


def score_part(i: int, n: int, patterns: dict, folder: Path) -> None:
    import torch
    from transit_hunter.search import covered_mask, invert, members_pipeline, search_many, window_starts
    torch.set_num_threads(max(1, 16 // n))
    device = torch.device("cpu")
    s58, s59, s60, s63 = (_script(x) for x in ("58_real_vs_injected.py", "59_same_star_copies.py", "60_second_dip_in_window.py", "63_two_transit_training.py"))
    groups = {k: s63.load_group(p, device) for k, p in patterns.items()}
    cfgs = {k: replace(members_pipeline(m), max_nan_frac=0.25) for k, m in groups.items()}        # as in the search
    cfg = cfgs["one"]
    pts = round(cfg.detrend_window_days / cfg.cadence_days)
    toi = load_toi_table(TOI_FILE).drop_duplicates("tic").set_index("tic")
    sample, rows = pd.read_csv(FOLDER / "sample.csv"), []
    for r in sample[sample["ok"]].iloc[i::n].itertuples():
        time, flux = load_binned(lc_path(r.tic, r.sector, out_dir=FOLDER / "lc"), cfg)
        p, rng = toi.loc[r.tic], np.random.default_rng([65, int(r.tic)])
        dur = float(p["duration_days"])
        k = np.arange(np.ceil((time[0] - p["epoch_btjd"]) / p["period"]), np.floor((time[-1] - p["epoch_btjd"]) / p["period"]) + 1)
        times = [float(t) for t in p["epoch_btjd"] + k * p["period"]]
        seen = covered_mask(len(flux), window_starts(flux, cfg), cfg) & np.isfinite(flux)
        two = choose(time, seen, times, dur, cfg.cadence_days, rng)
        if two is None:
            rows.append(dict(tic=r.tic, why="no pair of covered transits"))
            continue
        empty = s60.take_out(time, flux, [(t, dur) for t in times], pts, np.random.default_rng([66, int(r.tic)]))
        sigma = robust_sigma(detrend(np.asarray(empty, float), pts))
        n_in = int((np.isfinite(flux) & (np.abs(time - two[0]) <= dur / 2)).sum())
        snr = expected_snr(p["depth_ppm"] * 1e-6, dur, sigma, n_in)
        if not SNR[0] <= snr <= SNR[1]:
            rows.append(dict(tic=r.tic, why="strength outside the range", snr=snr))
            continue
        lcs = {"all": flux}
        for name, keep in (("alone", two[:1]), ("pair", two)):               # the original points around the kept transits, the same filled ones elsewhere
            back = np.zeros(len(time), bool)
            for t in keep:
                back |= np.abs(time - t) <= dur / 2 + 0.02
            lcs[name] = np.where(back, flux, empty)
        lcs["flipped"] = invert(empty)
        row = dict(tic=r.tic, why="used", snr=snr, gap_d=abs(two[0] - two[1]), hours=dur * 24)
        row["depth_ratio"] = s59.measured_depth(time, detrend(np.asarray(lcs["alone"], float), pts), two[0], dur) / (p["depth_ppm"] * 1e-6)
        for g, members in groups.items():
            for (name, x), q in zip(lcs.items(), search_many([(time, x) for x in lcs.values()], members, device, cfgs[g])):
                ev = s59.events_of(time, x, q, cfgs[g]).assign(lc_id=0)
                row[f"{g}_{name}"] = (int((ev["score"] >= CUTS[g]).sum()) if len(ev) else 0) if name == "flipped" else float(s58.best_scores([0], [two[0]], [dur], ev)[0])
        rows.append(row)
    pd.DataFrame(rows).to_csv(folder / f"part_{i}of{n}.csv", index=False)


def report(d: pd.DataFrame, date: str) -> str:
    s63 = _script("63_two_transit_training.py")
    u = d[d["why"] == "used"].sort_values("tic")
    hit = {(g, v): (u[f"{g}_{v}"] >= CUTS[g]).astype(float) for g in CUTS for v in VERSIONS}
    text = {"alone": "alone (all others taken out)", "pair": "with its nearest neighbour", "all": "nothing taken out"}

    def r(x):
        m, lo, hi = s63.share_range(x)
        return f"{m:+.2f} ({lo:+.2f} to {hi:+.2f})"
    L = [f"# Two transits in one window: does the new training also help with REAL planets? - {date}", "",
         "AI-assisted (Claude), daily task. Script: `scripts/64_real_neighbours.py` (method and rule at its top). Counts only.", "",
         f"{len(u)} known planets and planet candidates of other teams, one real transit each (strength {SNR[0]:g}-{SNR[1]:g}, period 1.5-3.5 days). "
         f"Left out: {', '.join(f'{v} {k}' for k, v in d.loc[d['why'] != 'used', 'why'].value_counts().items()) or 'none'}.", "",
         "| the chosen real transit | trained with at most one transit (run 20) | two in 10% of the windows (run 24) | difference (95%) |", "|---|---|---|---|"]
    L += [f"| {text[v]} | {hit['one', v].mean():.2f} | {hit['two', v].mean():.2f} | {r(hit['two', v] - hit['one', v])} |" for v in VERSIONS]
    L += [f"| cost of the neighbour (pair minus alone) | {r(hit['one', 'pair'] - hit['one', 'alone'])} | {r(hit['two', 'pair'] - hit['two', 'alone'])} | |",
          f"| cost of all others (nothing taken out minus alone) | {r(hit['one', 'all'] - hit['one', 'alone'])} | {r(hit['two', 'all'] - hit['two', 'alone'])} | |"]
    lo = s63.share_range(hit["two", "pair"] - hit["one", "pair"])[1]
    L += ["", f"By the fixed rule the cure {'WORKS' if lo > 0 else 'is NOT shown to work'} on real transits.", "",
          f"Events above the cut in the same light curves upside down, without transits: {u['one_flipped'].sum() / len(u):.3f} and {u['two_flipped'].sum() / len(u):.3f} per light curve (0.01 on M dwarfs, by the choice of the cut).",
          f"Depth found / depth in the catalogue, median: {u['depth_ratio'].median():.2f}."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--part", help="i/n: every n-th light curve, starting with the i-th")
    ap.add_argument("--one")
    ap.add_argument("--two")
    a = ap.parse_args(argv)
    if a.download:
        return download()
    folder = PRIV / f"real_neighbours_parts_{a.date}"
    if a.part:
        if not (a.one and a.two):
            ap.error("--part needs --one and --two")
        folder.mkdir(parents=True, exist_ok=True)
        i, n = map(int, a.part.split("/"))
        return score_part(i, n, {"one": a.one, "two": a.two}, folder)
    parts = sorted(folder.glob("part_*of*.csv"))
    if not parts or len(parts) != int(parts[0].stem.split("of")[-1]):
        ap.error("not all parts are finished")
    text = report(pd.concat(map(pd.read_csv, parts), ignore_index=True), a.date)
    (ROOT / "results" / f"real_neighbours_{a.date}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
