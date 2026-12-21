# AI-assisted (Claude), 21 Dec 2026: match all saved search tables with ExoFOP again after the "days, not hours" repair.
"""Usage:
    python scripts/54_recheck_exofop.py --date <date of the saved ExoFOP tables>

Reads results/candidates/search_*/candidates.csv (PRIVATE), matches every dip again with the repaired community table
(exofop.durations_in_days) and prints which dips change their status. Changes no file: with --out it writes the changed
rows to a private csv."""
import argparse
from pathlib import Path

import pandas as pd

from transit_hunter.config import CATALOG_DIR, RESULTS_DIR
from transit_hunter.exofop import crossmatch, load_ephemerides


def changes(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Rows (same order in both tables) whose match with ExoFOP is another one now."""
    diff = (old["xm_status"].fillna("").to_numpy() != new["xm_status"].fillna("").to_numpy())
    keep = [c for c in ("tic", "sector", "t_mid", "duration_h", "depth", "score", "tier") if c in old]
    out = old.loc[diff, keep].copy()
    out["was"], out["now"] = old.loc[diff, "xm_status"], new.loc[diff, "xm_status"].to_numpy()
    out["match"], out["offset_h"] = new.loc[diff, "xm_match"].to_numpy(), new.loc[diff, "xm_offset_h"].to_numpy()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    toi, ctoi = (load_ephemerides(CATALOG_DIR / f"exofop_{k}_{a.date}.csv", k) for k in ("toi", "ctoi"))
    raw = pd.read_csv(CATALOG_DIR / f"exofop_ctoi_{a.date}.csv", usecols=["CTOI", "Duration (hrs)"])
    listed = pd.to_numeric(raw["Duration (hrs)"], errors="coerce")
    fixed = (ctoi["duration_days"] * 24 / listed.reindex(ctoi.index) > 20).sum()
    print(f"{len(ctoi)} community entries, {fixed} with a length in days")
    found = []
    for path in sorted((RESULTS_DIR / "candidates").glob("search_*/candidates.csv")):
        old = pd.read_csv(path)
        if "xm_status" not in old:
            print(f"{path.parent.name}: no ExoFOP columns, skipped")
            continue
        new = crossmatch(old, toi, ctoi)
        c = changes(old, new)
        print(f"{path.parent.name}: {len(old)} dips, {len(c)} with another match, {c['tic'].nunique()} stars")
        found.append(c.assign(search=path.parent.name))
    found = pd.concat(found, ignore_index=True)
    print(found.to_string())
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        found.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
