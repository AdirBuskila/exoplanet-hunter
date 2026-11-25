# AI-assisted (Claude): download the M-dwarf light curves listed in mdwarf_targets.csv, in parallel.
"""Usage:
    python scripts/05_download_targets.py --limit 20     # trial run
    python scripts/05_download_targets.py                # everything (hours); safe to stop and restart

Each light curve is fetched directly by URL, taken from MAST's per-sector bulk-download scripts
(much faster than a lightkurve search per star). Already-downloaded files are skipped.
Stops cleanly when free disk space drops below --min-free-gb. Failures go to
results/download_failures.csv and are retried on the next run.
"""
import argparse
import csv
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from transit_hunter.config import CATALOG_DIR, LC_DIR, RESULTS_DIR
from transit_hunter.download import download_lc_url, free_gb, is_valid_npz, lc_path, sector_lc_urls
from transit_hunter.targets import FLAG_COLUMNS, TARGETS_CSV, load_targets

NPZ_MB = 0.18   # measured on the 22 Nov sample

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--limit", type=int, default=0, help="only the first N stars still to fetch (0 = all)")
ap.add_argument("--clean-only", action="store_true", help="skip flagged stars (default: download all)")
ap.add_argument("--min-free-gb", type=float, default=20.0)
args = ap.parse_args()

if not TARGETS_CSV.exists():
    raise SystemExit("Run scripts/04_build_target_list.py first.")
t = load_targets()
if args.clean_only:
    t = t[~t[FLAG_COLUMNS].any(axis=1)]
todo = t[[not is_valid_npz(lc_path(r.tic, r.sector)) for r in t.itertuples()]]
if args.limit:
    todo = todo[todo["tic"].isin(todo["tic"].drop_duplicates().iloc[:args.limit])]
print(f"{todo['tic'].nunique()} stars, {len(todo)} light curves still to fetch "
      f"(about {len(todo) * NPZ_MB / 1000:.1f} GB); free disk: {free_gb(LC_DIR):.0f} GB")
if len(todo) == 0:
    raise SystemExit("Nothing to do.")
urls = {}
for s in sorted(todo["sector"].unique()):
    urls.update(sector_lc_urls(int(s), CATALOG_DIR / "spoc_targets"))
jobs = [(int(r.tic), int(r.sector), urls.get((int(r.tic), int(r.sector)))) for r in todo.itertuples()]
print(f"{sum(u is None for *_, u in jobs)} light curves have no URL in MAST's lists (not processed yet?)")

fail_path = RESULTS_DIR / "download_failures.csv"
stop = threading.Event()


def fetch(tic: int, sector: int, url):
    if stop.is_set():
        return tic, sector, False, "stopped"
    if free_gb(LC_DIR) < args.min_free_gb:
        stop.set()
        return tic, sector, False, "stopped: low disk"
    if url is None:
        return tic, sector, False, "no URL in MAST bulk script"
    out = download_lc_url(url, tic)
    return tic, sector, out is not None, "" if out else "download or conversion failed (or < 100 good points)"


t0, done, n_files, n_fail = time.time(), 0, 0, 0
with open(fail_path, "w", newline="") as fh, ThreadPoolExecutor(args.threads) as pool:
    w = csv.writer(fh)
    w.writerow(["tic", "sector", "error"])
    futures = [pool.submit(fetch, *j) for j in jobs]
    for f in as_completed(futures):
        tic, sector, ok, err = f.result()
        done += 1
        n_files += ok
        if not ok and not err.startswith("stopped"):
            n_fail += 1
            w.writerow([tic, sector, err])
        if done % 200 == 0 or done == len(futures):
            rate = done / (time.time() - t0)
            left = (len(futures) - done) / max(rate, 1e-9)
            print(f"  {done}/{len(futures)} light curves, {n_files} saved, {n_fail} failed, "
                  f"{rate * 60:.0f}/min, about {left / 60:.0f} min left, free {free_gb(LC_DIR):.0f} GB", flush=True)

size_gb = sum(p.stat().st_size for p in LC_DIR.glob("*.npz")) / 1e9
print(f"\nDone in {(time.time() - t0) / 60:.1f} min: {n_files} new files, {n_fail} failed "
      f"(see {fail_path.name}). {LC_DIR} holds {size_gb:.2f} GB.")
if stop.is_set():
    print("Stopped early: free disk space fell below the limit.")
