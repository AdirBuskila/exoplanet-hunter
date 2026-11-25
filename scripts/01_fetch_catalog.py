# AI-assisted (Claude): download the ExoFOP TOI table and print a short summary.
"""Usage:  python scripts/01_fetch_catalog.py [--force]"""
import argparse

from transit_hunter.catalog import fetch_toi_table, load_toi_table

ap = argparse.ArgumentParser()
ap.add_argument("--force", action="store_true", help="download again even if a local copy exists")
args = ap.parse_args()

path = fetch_toi_table(force=args.force)
toi = load_toi_table(path)
print(f"Saved {path}")
print(f"{len(toi)} TOIs on {toi['tic'].nunique()} stars")
print("Dispositions:", toi["disposition"].fillna("(none)").value_counts().to_dict())
single = toi["period"].isna() | (toi["period"] <= 0)
print(f"Single-transit TOIs (no period): {int(single.sum())}")
