# AI-assisted (Claude): download light curves for a list of stars.
"""Usage:
    python scripts/02_download_lightcurves.py --n 20                 # 20 random TOI host stars
    python scripts/02_download_lightcurves.py --tic-file my_tics.txt # one TIC ID per line

Already-downloaded sectors are skipped, so the script can be stopped and restarted.
"""
import argparse
from pathlib import Path

import numpy as np

from transit_hunter.catalog import TOI_CSV, load_toi_table
from transit_hunter.config import LC_DIR
from transit_hunter.download import download_star

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20, help="number of TOI host stars to sample")
ap.add_argument("--tic-file", type=Path, help="text file with one TIC ID per line (overrides --n)")
ap.add_argument("--author", default="SPOC", choices=["SPOC", "QLP", "TESS-SPOC"])
ap.add_argument("--exptime", type=int, default=120, help="exposure time in seconds; 0 = any")
ap.add_argument("--max-sectors", type=int, default=2, help="sectors per star (limits disk use)")
ap.add_argument("--max-tmag", type=float, default=12.0, help="faintest TESS magnitude when sampling")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--keep-raw", action="store_true", help="keep the original FITS files")
args = ap.parse_args()

if args.tic_file:
    tics = [int(x) for x in args.tic_file.read_text().split()]
else:
    if not TOI_CSV.exists():
        raise SystemExit("Run scripts/01_fetch_catalog.py first.")
    toi = load_toi_table()
    pool = toi.loc[toi["tmag"] < args.max_tmag, "tic"].unique()
    tics = np.random.default_rng(args.seed).choice(pool, size=min(args.n, pool.size), replace=False).tolist()

total = 0
for k, tic in enumerate(tics, 1):
    print(f"[{k}/{len(tics)}] ", end="")
    total += len(download_star(tic, author=args.author, exptime=args.exptime or None,
                               max_sectors=args.max_sectors, keep_raw=args.keep_raw))
size_mb = sum(p.stat().st_size for p in LC_DIR.glob("*.npz")) / 1e6
print(f"\n{total} light curves for {len(tics)} stars. {LC_DIR} now holds {size_mb:.1f} MB.")
