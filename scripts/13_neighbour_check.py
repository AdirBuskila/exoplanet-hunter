# AI-assisted (Claude): nearby-star (blend) check on vetted events and on the known-object control, 14 Dec 2026.
"""Usage:
    python scripts/13_neighbour_check.py --known results/candidates/vetting_known_<date>.csv --date <YYYY-MM-DD>
        -> results/neighbours_known_<date>.md (committed: aggregate numbers only)
           results/candidates/neighbours_known_<date>.csv (PRIVATE: per-event table)
    python scripts/13_neighbour_check.py --events results/candidates/search_<date>/vetted.csv [--min-score 0.9]
        -> <same folder>/neighbours.csv (PRIVATE)

Neighbours (TIC, via MAST) are cached in results/candidates/tic_neighbours.csv so each star is queried once.
See src/transit_hunter/neighbours.py for the test itself (could a nearby star have made the dip?).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.config import RESULTS_DIR
from transit_hunter.neighbours import TESS_PIXEL_ARCSEC, blend_table, fetch_neighbours

CACHE = RESULTS_DIR / "candidates" / "tic_neighbours.csv"
# (max distance in pixels, max eclipse depth of the neighbour) settings compared in the control
SETTINGS = ((1, 1.0), (2, 1.0), (3, 1.0), (2, 0.5), (3, 0.5))


def add_settings(df: pd.DataFrame, nb: pd.DataFrame, depth_col: str) -> pd.DataFrame:
    """One `blend_<px>px_<D>` column per setting: True if any neighbour could make the dip."""
    out = df.copy()
    for px, dmax in SETTINGS:
        t = blend_table(df, nb, depth_col, px * TESS_PIXEL_ARCSEC, dmax)
        out[f"blend_{px}px_{dmax:g}"] = (t["n_possible"] > 0).where(t["n_possible"].notna())
        if (px, dmax) == (3, 1.0):   # the default reported per event
            out = out.join(t.add_prefix("nb_"))
    return out


def known_report(df: pd.DataFrame, date: str, n_stars: int) -> str:
    cols = [f"blend_{px}px_{d:g}" for px, d in SETTINGS]
    lines = [f"# Nearby-star (blend) check on known objects - {date}", "",
             "AI-assisted (Claude), daily task. Script: `scripts/13_neighbour_check.py --known`; test in",
             "`src/transit_hunter/neighbours.py`.", "",
             "For each real dip of a known object in our light curves (same events as the vetting control, local-detrend",
             "depth), we ask whether a TIC neighbour within N TESS pixels (21\" each) is bright enough to have made it:",
             "it would need to dim by D = depth / flux ratio, and D must be <= the limit (1 = vanish completely; 0.5 =",
             "a typical deep eclipsing-binary eclipse). **Share of events where at least one neighbour COULD be the",
             f"source** ({n_stars} stars, neighbours from TIC v8 via MAST, artifacts/duplicates removed):", "",
             "| Group | events | stars | " + " | ".join(f"{px} px, D<={d:g}" for px, d in SETTINGS) + " |",
             "|---|---|---|" + "---|" * len(cols)]
    groups = [("planet", df["group"] == "planet"), ("eb (all dips)", df["group"] == "eb"),
              ("eb, passed the other checks", (df["group"] == "eb") & df["passed"].astype(bool)),
              ("eb, flagged by the other checks", (df["group"] == "eb") & ~df["passed"].astype(bool)),
              ("false_positive", df["group"] == "false_positive"), ("candidate", df["group"] == "candidate")]
    for name, m in groups:
        b = df[m & df[cols[0]].notna()]
        if not len(b):
            continue
        lines.append(f"| {name} | {len(b)} | {b['tic'].nunique()} | " +
                     " | ".join(f"{b[c].astype(bool).mean():.0%}" for c in cols) + " |")
    star = df.drop_duplicates("tic")
    pl, eb = df[df["group"] == "planet"], df[df["group"] == "eb"]
    lines += ["", f"Per star: median {star['nb_n_neighbours'].median():.0f} TIC neighbours within 3 px; median TIC "
              f"contamination ratio {star['nb_contratio'].median():.3f}. Median local depth: planets "
              f"{pl['local_depth'].median():.2%}, eclipsing-binary dips {eb['local_depth'].median():.2%}.", "",
              "How to read this: the test can only RULE OUT a nearby source (when no neighbour is bright enough).",
              "Shallow dips (most planets) can almost always be explained by some faint neighbour, so a 'possible",
              "blend' is the normal case and cannot be a reason to reject; deep dips often rule all neighbours out.",
              "A higher share for planets than for eclipsing binaries is therefore expected (depth, not nature).",
              "Use: an event with NO possible neighbour is on the target (or an unresolved companion star); one",
              "with possible neighbours needs the centroid test (pixel data) or follow-up imaging.", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--known", type=Path, help="private per-event table of 11_vet_events.py --known-objects")
    ap.add_argument("--events", type=Path, help="vetted.csv (or events.csv) of a search")
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--date", default=pd.Timestamp.now().strftime("%Y-%m-%d"))
    args = ap.parse_args()
    if args.known:
        df = pd.read_csv(args.known)
        df = df[df["local_depth"].notna()].reset_index(drop=True)
        nb = fetch_neighbours(df["tic"].unique(), CACHE)
        df = add_settings(df, nb, "local_depth")
        priv = RESULTS_DIR / "candidates" / f"neighbours_known_{args.date}.csv"
        df.to_csv(priv, index=False)
        md = RESULTS_DIR / f"neighbours_known_{args.date}.md"
        md.write_text(known_report(df, args.date, df["tic"].nunique()), encoding="utf-8")
        print(md.read_text(encoding="utf-8"))
    if args.events:
        df = pd.read_csv(args.events)
        if "score" in df:
            df = df[df["score"] >= args.min_score]
        depth_col = "local_depth" if "local_depth" in df else "depth"
        df = df.reset_index(drop=True)
        nb = fetch_neighbours(df["tic"].unique(), CACHE)
        out = add_settings(df, nb, depth_col)
        dest = args.events.parent / "neighbours.csv"
        out.to_csv(dest, index=False)
        print(f"{len(out)} events of {out['tic'].nunique()} stars -> {dest}; a neighbour could be the source "
              f"(3 px, D <= 1) for {out['blend_3px_1'].astype(float).mean():.0%}")
    if not (args.known or args.events):
        ap.error("give --known and/or --events")


if __name__ == "__main__":
    main()
