# AI-assisted (Claude): flag light curves with very deep dips (likely eclipsing binaries or big planets).
"""Usage:  python scripts/06_screen_dips.py [--workers 12]

Runs the box search over every downloaded M-dwarf light curve. Any light curve whose strongest dip
is above DEEP_DIP_SNR gets has_deep_dip=True in mdwarf_targets.csv. Flagged light curves are still
searched later; they are only kept out of the "no transit" training examples.
Writes results/dip_screen.csv (tic, sector, max_snr).
"""
import argparse
from multiprocessing import Pool

import pandas as pd

from transit_hunter.config import LC_DIR, RESULTS_DIR
from transit_hunter.dataset import _TIC_RE
from transit_hunter.targets import DEEP_DIP_SNR, TARGETS_CSV, load_targets, max_dip_snr


def score(path):
    m = _TIC_RE.search(path.name)
    try:
        s = max_dip_snr(path)
    except Exception as e:
        print(f"  {path.name}: {type(e).__name__}: {e}")
        s = float("nan")
    return int(m.group(1)), int(m.group(2)), s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    t = load_targets()
    wanted = set(zip(t["tic"], t["sector"]))
    paths = [p for p in sorted(LC_DIR.glob("TIC*_S*_SPOC.npz"))
             if (m := _TIC_RE.search(p.name)) and (int(m.group(1)), int(m.group(2))) in wanted]
    print(f"Screening {len(paths)} light curves with {args.workers} workers ...", flush=True)
    with Pool(args.workers) as pool:
        rows = []
        for k, r in enumerate(pool.imap_unordered(score, paths, chunksize=16), 1):
            rows.append(r)
            if k % 1000 == 0:
                print(f"  {k}/{len(paths)}", flush=True)
    res = pd.DataFrame(rows, columns=["tic", "sector", "max_snr"])
    res.to_csv(RESULTS_DIR / "dip_screen.csv", index=False)

    # A light curve that could not be scored is treated as flagged: never assume it's clean.
    bad = res["max_snr"].isna()
    deep = set(map(tuple, res.loc[(res["max_snr"] > DEEP_DIP_SNR) | bad, ["tic", "sector"]].to_numpy().tolist()))
    if bad.any():
        print(f"  {int(bad.sum())} light curves could not be scored; flagged to be safe.")
    t["has_deep_dip"] = [(a, b) in deep for a, b in zip(t["tic"], t["sector"])]
    t.to_csv(TARGETS_CSV, index=False)
    frac = len(deep) / max(len(res), 1)
    print(f"\n{len(deep)} of {len(res)} light curves ({100 * frac:.1f}%) have a dip above SNR {DEEP_DIP_SNR:.0f}.")
    print(f"Updated {TARGETS_CSV.name}; scores in results/dip_screen.csv")
    if frac > 0.20:
        print("WARNING: more than 20% flagged. Check the threshold and detrending before training (see plan Task 3).")
