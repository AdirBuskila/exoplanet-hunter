# AI-assisted (Claude): is the noise in our light curves symmetric? Dips vs upward bumps, with no model, 14 Dec 2026.
"""Usage:  python scripts/16_dip_bump_symmetry.py --date <YYYY-MM-DD> [--workers 12]
    -> results/dip_bump_symmetry_<date>.md (committed: counts only)
       results/candidates/dip_bump_symmetry_<date>.csv (PRIVATE: per light curve)

Why: our false-alarm test flips every light curve upside down and searches it again. That is a fair noise test
only if noise makes as many upward bumps as dips. Here the plain box search (a sum over a window, exactly
symmetric: the bump score of x is the dip score of -x) measures, for every light curve after the usual cleaning,
its strongest dip and its strongest bump. If light curves with a strong bump clearly outnumber those with an
equally strong dip, the data themselves are lopsided (flares and their leftovers, or the way we pick "clean"
stars), and flipped light curves overstate the noise for dips whatever detector is used.

Two things are lopsided by construction and are reported separately:
  - cleaning clips single points more than 5 sigma ABOVE the light curve (never below);
  - "clean" stars were chosen as stars with no dip above SNR 15, so strong dips were removed from them, strong
    bumps were not.
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.baseline import box_search, default_durations
from transit_hunter.config import LC_DIR, RESULTS_DIR, PipelineConfig
from transit_hunter.dataset import _TIC_RE, load_binned
from transit_hunter.preprocess import detrend, normalize
from transit_hunter.targets import FLAG_COLUMNS, load_targets

THRESHOLDS = (7, 10, 15, 25)
MAX_NAN_FRAC = 0.25


def dip_and_bump(flux, cfg: PipelineConfig) -> tuple[float, float, float, float]:
    """(strongest dip SNR, its duration in hours, strongest bump SNR, its duration in hours) of one binned light
    curve, same detrending and noise scale for both. NaN when the light curve is too short."""
    durs = default_durations(cfg.cadence_days)
    win = round(cfg.detrend_window_days / cfg.cadence_days)
    if np.isfinite(flux).sum() < max(int(durs.max()) * 2, win):
        return (np.nan,) * 4
    x, _ = normalize(detrend(flux, win))
    x = np.where(np.isfinite(x), x, 0.0)   # gaps count as zero signal, as in the deep-dip screen
    dip, _, dd = box_search(x, durs)
    bump, _, bd = box_search(-x, durs)
    h = cfg.cadence_days * 24.0
    return float(dip), dd * h, float(bump), bd * h


def _one(path):
    m = _TIC_RE.search(path.name)
    try:
        r = dip_and_bump(load_binned(path, PipelineConfig(max_nan_frac=MAX_NAN_FRAC))[1],
                         PipelineConfig(max_nan_frac=MAX_NAN_FRAC))
    except Exception as e:   # one unreadable file must not stop the run
        print(f"  {path.name}: {type(e).__name__}: {e}")
        r = (np.nan,) * 4
    return (int(m.group(1)), int(m.group(2)), *r)


def count_table(df: pd.DataFrame) -> pd.DataFrame:
    """Light curves whose strongest dip / bump reaches each threshold, and the ratio bumps / dips."""
    rows = []
    for s in THRESHOLDS:
        d, b = int((df["dip_snr"] >= s).sum()), int((df["bump_snr"] >= s).sum())
        rows.append({"box SNR >=": s, "light curves with such a dip": d, "with such a bump": b,
                     "bumps / dips": f"{b / d:.2f}" if d else "-"})
    return pd.DataFrame(rows)


def _md(df: pd.DataFrame) -> list[str]:
    lines = ["| " + " | ".join(str(c) for c in df.columns) + " |", "|" + "---|" * len(df.columns)]
    return lines + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]


def report(df: pd.DataFrame, date: str) -> str:
    ok = df[df["dip_snr"].notna()]
    lines = [f"# Dips vs bumps in the light curves themselves - {date}", "",
             "AI-assisted (Claude), daily task. Script: `scripts/16_dip_bump_symmetry.py`. No neural network here:",
             "the box search adds up the flux in a sliding window (1.5-18 h) and is exactly symmetric.", "",
             f"{len(ok)} light curves scored ({len(df) - len(ok)} too short or unreadable).", ""]
    groups = [("All stars", ok),
              ("Stars with no catalogue flag (no TOI, CTOI, known planet, eclipsing binary); deep dips kept",
               ok[~ok["catalogued"]]),
              ("'Clean' stars (also no dip above SNR 15: strong dips were removed by this choice)", ok[ok["clean"]])]
    for title, g in groups:
        lines += [f"## {title}: {len(g)} light curves", ""] + _md(count_table(g)) + [""]
        lines += [f"Median strongest dip {g['dip_snr'].median():.2f}, median strongest bump {g['bump_snr'].median():.2f}; "
                  f"the bump is the stronger of the two in {np.mean(g['bump_snr'] > g['dip_snr']):.0%} of light curves. "
                  f"Median length: dips {g['dip_h'].median():.1f} h, bumps {g['bump_h'].median():.1f} h.", ""]
    lines += ["How to read this: with symmetric noise the two columns are equal within counting noise (about the",
              "square root of the count) and 'the bump is stronger' is 50%. Real transits and eclipses add dips, so",
              "they push the ratio BELOW 1; only flares, their leftovers after clipping, and instrument effects push",
              "it above 1.", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--lc-dir", type=Path, default=LC_DIR)
    args = ap.parse_args(argv)
    t = load_targets()
    wanted = set(zip(t["tic"].astype(int), t["sector"].astype(int)))
    paths = [p for p in sorted(args.lc_dir.glob("TIC*_S*_SPOC.npz"))
             if (m := _TIC_RE.search(p.name)) and (int(m.group(1)), int(m.group(2))) in wanted]
    print(f"{len(paths)} light curves, {args.workers} workers ...", flush=True)
    with Pool(args.workers) as pool:
        rows = []
        for k, r in enumerate(pool.imap_unordered(_one, paths, chunksize=16), 1):
            rows.append(r)
            if k % 2000 == 0:
                print(f"  {k}/{len(paths)}", flush=True)
    df = pd.DataFrame(rows, columns=["tic", "sector", "dip_snr", "dip_h", "bump_snr", "bump_h"])
    star = t.groupby("tic")[FLAG_COLUMNS].any()
    df["clean"] = ~df["tic"].map(star.any(axis=1)).fillna(True).astype(bool)
    df["catalogued"] = df["tic"].map(star.drop(columns="has_deep_dip").any(axis=1)).fillna(True).astype(bool)
    priv = RESULTS_DIR / "candidates" / f"dip_bump_symmetry_{args.date}.csv"
    df.to_csv(priv, index=False)
    md = RESULTS_DIR / f"dip_bump_symmetry_{args.date}.md"
    md.write_text(report(df, args.date), encoding="utf-8")
    print(md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
