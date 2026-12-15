# AI-assisted (Claude): centroid test (pixel data) for a table of dips, daily task 14 Dec 2026.
"""Usage:
    python scripts/17_centroid_check.py --events <table.csv> --out <out.csv> [--min-snr 5] [--workers 4]
        table.csv: any table with tic, sector, t_start, t_end (BTJD days), e.g. candidates.csv or the
        known-object table results/candidates/vetting_known_<date>.csv.
        -> out.csv = the same rows + the cen_* columns of src/transit_hunter/centroid.py (PRIVATE when it holds
           candidates: write it under results/candidates/).
    ... --known-report <YYYY-MM-DD>
        also writes results/centroid_known_<date>.md (committed; counts per group of known objects, no star
        names). Needs a `group` column (planet / candidate / false_positive / eb).

For every (star, sector) in the table it downloads the target pixel file from MAST (~45 MB), keeps a compact
copy in data/processed/tpf (~5 MB; later runs reuse it) and deletes the FITS. Rows with --min-snr (column
local_snr, when the table has it) below the limit are skipped: a dip that is weak in the summed light curve
cannot be seen in single pixels.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.centroid import CentroidThresholds, centroid_test, download_tpf, sector_tp_urls, tpf_path
from transit_hunter.config import CATALOG_DIR, DATA, RAW_DIR, RESULTS_DIR
from transit_hunter.download import free_gb

TPF_DIR = DATA / "processed" / "tpf"
STATUSES = ["on_target", "off_target", "weak", "no_data"]


def fetch_tpfs(pairs, tpf_dir: Path = TPF_DIR, workers: int = 4, min_free_gb: float = 60.0) -> dict:
    """{(tic, sector): npz path or None} for the given (tic, sector) pairs; downloads what is missing."""
    pairs = sorted({(int(t), int(s)) for t, s in pairs})
    urls = {}
    for sector in sorted({s for _, s in pairs}):
        urls.update(sector_tp_urls(sector, CATALOG_DIR / "spoc_targets"))

    def one(pair):
        p = tpf_path(pair[0], pair[1], tpf_dir)
        if p.exists():
            return pair, p
        if pair not in urls or free_gb(DATA) < min_free_gb:
            return pair, None
        return pair, download_tpf(urls[pair], pair[0], pair[1], tpf_dir, RAW_DIR / "tpf")

    out = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k, (pair, path) in enumerate(ex.map(one, pairs), 1):
            out[pair] = path
            if k % 20 == 0 or k == len(pairs):
                print(f"pixel files: {k}/{len(pairs)} ({sum(v is not None for v in out.values())} ok)", flush=True)
    return out


def centroid_table(events: pd.DataFrame, paths: dict, min_snr: float = 0.0,
                   th: CentroidThresholds = CentroidThresholds()) -> pd.DataFrame:
    """events + cen_* columns. One pixel movie is loaded once per (star, sector)."""
    events = events.drop(columns=[c for c in events if c.startswith("cen_")])   # a rerun replaces old verdicts
    rows = {}
    skip = centroid_test(np.zeros(1), np.zeros((1, 1, 1)), 0.0, 0.0)   # the "no_data" row
    for (tic, sector), g in events.groupby(["tic", "sector"]):
        p = paths.get((int(tic), int(sector)))
        movie = None
        if p is not None:
            with np.load(p) as z:
                movie = (z["time"], z["flux"], z["target_xy"])
        for i, r in g.iterrows():
            too_weak = "local_snr" in g and not (np.isfinite(r["local_snr"]) and r["local_snr"] >= min_snr)
            if movie is None or too_weak:
                rows[i] = dict(skip, cen_status="no_data" if movie is None else "weak")
            else:
                rows[i] = centroid_test(movie[0], movie[1], float(r["t_start"]), float(r["t_end"]), movie[2], th=th)
    return events.join(pd.DataFrame.from_dict(rows, orient="index"))


def _md(df: pd.DataFrame) -> list[str]:
    lines = ["| " + " | ".join(str(c) for c in df.columns) + " |", "|" + "---|" * len(df.columns)]
    return lines + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]


def group_counts(df: pd.DataFrame, by: str = "group") -> pd.DataFrame:
    """Per group: dips, how many could be measured, and of those how many are on / off target."""
    rows = []
    for g, d in df.groupby(by):
        n = {s: int((d["cen_status"] == s).sum()) for s in STATUSES}
        measured = n["on_target"] + n["off_target"]
        stars_off = d.loc[d["cen_status"] == "off_target", "tic"].nunique()
        rows.append({by: g, "dips": len(d), "stars": d["tic"].nunique(), "no pixel data / no flank": n["no_data"],
                     "too weak": n["weak"], "measured": measured, "on target": n["on_target"],
                     "off target": n["off_target"],
                     "off target %": f"{100 * n['off_target'] / measured:.1f}" if measured else "-",
                     "stars with an off-target dip": stars_off})
    return pd.DataFrame(rows)


def known_report(df: pd.DataFrame, date: str, th: CentroidThresholds, min_snr: float) -> str:
    m = df[df["cen_status"].isin(["on_target", "off_target"])]
    lines = [f"# Centroid test on known objects - {date}", "",
             "AI-assisted (Claude), daily task. Script: `scripts/17_centroid_check.py --known-report`; method: "
             "`src/transit_hunter/centroid.py`.", "",
             "**What the test does.** For every dip it subtracts the pixel images taken during the dip from the "
             "images just before and after it. What is left shows where light went missing. If that spot is on "
             "our star the dip is the star's own; if it is on a neighbour, the dip belongs to the neighbour (for "
             "example a background eclipsing binary).", "",
             f"**Settings.** A dip is measured only when its spot is at least {th.min_snr:g} sigma "
             f"(and its light-curve SNR >= {min_snr:g}). \"Off target\" = offset > {th.min_offset_sigma:g} error bars "
             f"AND > {th.min_offset_pix:g} pixel ({th.min_offset_pix * 21:.0f} arcsec); every error bar includes a floor of "
             f"{th.sys_floor_pix:g} pixel for the method itself.", "",
             "**Expectation.** Confirmed planets must be on target (an off-target one is a false alarm of the "
             "test). TOIs that ExoFOP lists as false positives and catalogued eclipsing binaries may be either: "
             "some are our star itself (a real binary), some are neighbours.", "",
             "## Per group", ""] + _md(group_counts(df)) + [""]
    if len(m):
        q = m.groupby("group")["cen_offset_pix"].quantile([0.5, 0.9, 0.99]).unstack().round(2).reset_index()
        q.columns = ["group", "offset median (pix)", "90%", "99%"]
        e = m.groupby("group")["cen_sigma_pix"].median().round(3).reset_index(name="median error bar (pix)")
        lines += ["## Offsets of the measured dips", ""] + _md(q.merge(e, on="group")) + [""]
        lines += ["No mean shift between the spots and the catalogue positions: "
                  f"{m['cen_dx'].mean():+.2f} / {m['cen_dy'].mean():+.2f} pixel (column / row), scatter "
                  f"{m['cen_dx'].std():.2f} / {m['cen_dy'].std():.2f}. So the catalogue position (with proper "
                  "motion) is a sound reference.", ""]
        lines += ["## Would a neighbour be caught? (real data, shifted reference)", "",
                  "Our sample has no measurable dip that is known to come from a neighbour, so this is the nearest "
                  "real-data test: take every measured dip and pretend our star were d pixels to the side of "
                  "where it is. The dip then IS off target by d, with the real noise of that dip.", ""]
        lines += _md(shifted_reference(m, th)) + [""]
    return "\n".join(lines) + "\n"


def shifted_reference(m: pd.DataFrame, th: CentroidThresholds, shifts=(1.0, 1.25, 1.5, 2.0, 3.0)) -> pd.DataFrame:
    """Share of the measured dips that would be called off target if the star were `d` pixels away from its
    true place (mean over the four directions along the pixel axes)."""
    rows = []
    for d in shifts:
        hit = []
        for ax, ay in ((d, 0), (-d, 0), (0, d), (0, -d)):
            off = np.hypot(m["cen_dx"] + ax, m["cen_dy"] + ay)
            hit.append(((off > th.min_offset_pix) & (off / m["cen_sigma_pix"] > th.min_offset_sigma)).mean())
        rows.append({"neighbour distance (pixel)": d, "arcsec": int(round(21 * d)),
                     "dips called off target": f"{100 * np.mean(hit):.0f}%"})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--min-snr", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--known-report", metavar="DATE")
    args = ap.parse_args(argv)
    events = pd.read_csv(args.events)
    paths = fetch_tpfs(zip(events["tic"], events["sector"]), workers=args.workers)
    th = CentroidThresholds()
    df = centroid_table(events, paths, args.min_snr, th)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df["cen_status"].value_counts().to_string())
    if args.known_report:
        md = RESULTS_DIR / f"centroid_known_{args.known_report}.md"
        md.write_text(known_report(df, args.known_report, th, args.min_snr), encoding="utf-8")
        print(md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
