# AI-assisted (Claude): build data/catalogs/mdwarf_targets.csv (M dwarfs observed at 2-min cadence).
"""Usage:
    python scripts/04_build_target_list.py                 # sectors 99-108
    python scripts/04_build_target_list.py --sectors 99-104 --force

Network: SPOC target lists (tess.mit.edu), TIC (MAST), ExoFOP TOI + CTOI tables,
NASA Exoplanet Archive, VizieR (TESS eclipsing binaries). Takes a few minutes.
"""
import argparse

import pandas as pd

from transit_hunter.catalog import fetch_toi_table, load_toi_table
from transit_hunter.config import CATALOG_DIR
from transit_hunter.targets import (COLUMNS, FLAG_COLUMNS, TARGETS_CSV, add_flags, carry_over_dip_flags, fetch_ctoi_tics, fetch_eb_tics,
                                    fetch_known_planet_tics, fetch_sector_targets, fetch_tic_params, select_mdwarfs)


def sector_range(s: str) -> list[int]:
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


ap = argparse.ArgumentParser()
ap.add_argument("--sectors", default="99-108")
ap.add_argument("--force", action="store_true", help="re-download the TOI table and re-query the TIC")
args = ap.parse_args()
sectors = sector_range(args.sectors)

print(f"1/4  SPOC 2-min target lists, sectors {sectors[0]}-{sectors[-1]}")
pairs = fetch_sector_targets(sectors)
for s, n in pairs.groupby("sector").size().items():
    print(f"     sector {s}: {n} targets")
tics = sorted(pairs["tic"].unique())
print(f"     {len(tics)} unique stars")

tic_cache = CATALOG_DIR / f"tic_params_S{sectors[0]:03d}-S{sectors[-1]:03d}.csv"
if tic_cache.exists() and not args.force:
    params = pd.read_csv(tic_cache)
    missing = sorted(set(tics) - set(params["tic"]))
    if missing:
        params = pd.concat([params, fetch_tic_params(missing)], ignore_index=True)
        params.to_csv(tic_cache, index=False)
else:
    print("2/4  TIC parameters (MAST)")
    params = fetch_tic_params(tics)
    params.to_csv(tic_cache, index=False)

m = select_mdwarfs(params)
print(f"3/4  M dwarfs: {len(m)} of {len(params)} stars")

print("4/4  known-object flags")
fetch_toi_table(force=args.force)
toi_tics = set(load_toi_table()["tic"])
ctoi, planets, ebs = fetch_ctoi_tics(), fetch_known_planet_tics(), fetch_eb_tics()
print(f"     lists: {len(toi_tics)} TOI hosts, {len(ctoi)} CTOI hosts, {len(planets)} planet hosts, {len(ebs)} EBs")

out = pairs.merge(m, on="tic", how="inner")
out = add_flags(out, toi_tics, ctoi, planets, ebs)[COLUMNS].sort_values(["tic", "sector"])
if TARGETS_CSV.exists():   # keep the dip-screen flags from 06_screen_dips.py
    out = carry_over_dip_flags(out, pd.read_csv(TARGETS_CSV))
    print(f"     kept {int(out['has_deep_dip'].sum())} deep-dip flags from the previous list "
          f"(run 06_screen_dips.py for newly added light curves)")
out.to_csv(TARGETS_CSV, index=False)

stars = out.drop_duplicates("tic")
print(f"\nWrote {TARGETS_CSV}")
print(f"  {len(stars)} M dwarfs, {len(out)} (star, sector) light curves")
for c in FLAG_COLUMNS[:-1]:
    print(f"  {c:16s} {int(stars[c].sum())} stars")
clean = ~stars[FLAG_COLUMNS[:-1]].any(axis=1)
print(f"  clean (no flag)  {int(clean.sum())} stars")
print(f"  missing radius or mass: {int(stars[['radius', 'mass']].isna().any(axis=1).sum())} stars")
