# AI-assisted (Claude): the background-jump (asteroid) test for a table of dips. Daily task, 16 Dec 2026.
"""Usage:
    python scripts/36_background_check.py --events <table.csv> --out <PRIVATE csv> [--known-report <YYYY-MM-DD>]
        table.csv: tic, sector, t_start, t_end (and a `group` column for --known-report).
        -> out.csv = the rows + bkg_status, bkg_frac, bkg_sigma, bkg_level (src/transit_hunter/background.py)
        --known-report also writes results/background_known_<date>.md (counts per group, no star names).

Uses the pixel files already in data/processed/tpf (scripts/17_centroid_check.py downloads them); a dip without one is
"no_data". Runs inside scripts/15_candidate_table.py --centroid, right after the centroid test.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.background import BackgroundThresholds, background_test, uneven_sky_test
from transit_hunter.centroid import tpf_path
from transit_hunter.config import DATA, RESULTS_DIR

TPF_DIR = DATA / "processed" / "tpf"


def background_table(events: pd.DataFrame, tpf_dir: Path = TPF_DIR, th: BackgroundThresholds = BackgroundThresholds()) -> pd.DataFrame:
    """events + the bkg_* and (17 Dec) sky_* columns. One pixel movie is loaded once per (star, sector)."""
    events = events.drop(columns=[c for c in events if c.startswith(("bkg_", "sky_"))])
    rows = {}
    for (tic, sector), g in events.groupby(["tic", "sector"]):
        p = tpf_path(tic, sector, tpf_dir)
        movie = None
        if p.exists():
            with np.load(p) as z:
                movie = (z["time"], z["flux"], z["target_xy"], z["aperture"])
        for i, r in g.iterrows():
            args = ((np.zeros(1), np.zeros((1, 1)), 0, 0) if movie is None else
                    (movie[0], movie[1], float(r["t_start"]), float(r["t_end"]), movie[2], movie[3]))
            rows[i] = {**background_test(*args, th=th), **uneven_sky_test(*args, th=th)}
    return events.join(pd.DataFrame.from_dict(rows, orient="index"))


def group_counts(df: pd.DataFrame, by: str = "group") -> pd.DataFrame:
    rows = []
    for g, d in df.groupby(by):
        m = d[d["bkg_status"] != "no_data"]
        bad = m["bkg_status"] == "background"
        rows.append({by: g, "dips tested": len(m), "stars": m["tic"].nunique(), "background jumps": int(bad.sum()),
                     "%": f"{100 * bad.mean():.1f}" if len(m) else "-", "stars with one": m.loc[bad, "tic"].nunique(),
                     "median bkg_frac": f"{m['bkg_frac'].median():.2f}" if len(m) else "-"})
    return pd.DataFrame(rows)


def _md(df: pd.DataFrame) -> list[str]:
    return (["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
            + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--known-report", metavar="DATE")
    args = ap.parse_args(argv)
    df = background_table(pd.read_csv(args.events))
    df.to_csv(args.out, index=False)
    print(df["bkg_status"].value_counts().to_string())
    if args.known_report:
        th = BackgroundThresholds()
        lines = [f"# Background-jump (asteroid) test on known objects - {args.known_report}", "",
                 "AI-assisted (Claude), daily task. Script: `scripts/36_background_check.py`; method and limits: `src/transit_hunter/background.py`.",
                 "", "A passing asteroid lifts the measured sky background; the pipeline then subtracts too much light from the star, which looks like "
                 "a transit. The test asks which part of the dip is also missing in the EMPTY pixels around the star (`bkg_frac`: 0 = none, 1 = all).",
                 f"Flag: bkg_frac >= {th.max_frac:g} and a background change of at least {th.min_sigma:g} sigma.", "",
                 "A real planet's dip must not be flagged, so the planet row shows the test's false alarms.", "",
                 "All dips with pixel data:", ""] + _md(group_counts(df))
        if "local_snr" in df:
            lines += ["", "Only dips with a light-curve SNR of at least 5 (what a candidate needs):", ""] + _md(group_counts(df[df["local_snr"] >= 5]))
        md = RESULTS_DIR / f"background_known_{args.known_report}.md"
        md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
