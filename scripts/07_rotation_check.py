# AI-assisted (Claude): check whether the deep-dip screen mostly flags fast-rotating / very active M dwarfs.
"""Usage:  python scripts/07_rotation_check.py   (after 06_screen_dips.py)

For every light curve it measures, on the binned but NOT detrended flux:
  amp_ppt   variability amplitude (5th-95th percentile spread, parts per thousand)
  prot_d    strongest Lomb-Scargle period between 0.1 and 12 days
  ls_power  how strong that period is (0-1)
Then compares light curves flagged by the dip screen with unflagged ones.
Writes results/rotation_check.csv and prints a summary table.
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle

from transit_hunter.config import LC_DIR, RESULTS_DIR, PipelineConfig
from transit_hunter.dataset import load_binned
from transit_hunter.targets import DEEP_DIP_SNR

CFG = PipelineConfig()


def measure(row):
    tic, sector = row
    path = LC_DIR / f"TIC{tic}_S{sector:03d}_SPOC.npz"
    try:
        t, f = load_binned(path, CFG)
        ok = np.isfinite(f)
        t, f = t[ok], f[ok]
        if len(f) < 200:
            return tic, sector, np.nan, np.nan, np.nan
        f = f / np.median(f) - 1
        lo, hi = np.percentile(f, [5, 95])
        freq = np.linspace(1 / 12, 1 / 0.1, 5000)
        power = LombScargle(t, f).power(freq)
        k = int(np.argmax(power))
        return tic, sector, 1e3 * (hi - lo), 1 / freq[k], float(power[k])
    except Exception:
        return tic, sector, np.nan, np.nan, np.nan


if __name__ == "__main__":
    screen = pd.read_csv(RESULTS_DIR / "dip_screen.csv")
    with Pool(12) as pool:
        rows = pool.map(measure, list(zip(screen["tic"], screen["sector"])), chunksize=32)
    rot = pd.DataFrame(rows, columns=["tic", "sector", "amp_ppt", "prot_d", "ls_power"])
    df = screen.merge(rot, on=["tic", "sector"])
    df["flagged"] = (df["max_snr"] > DEEP_DIP_SNR) | df["max_snr"].isna()
    df["fast_rotator"] = (df["prot_d"] < 2) & (df["ls_power"] > 0.3)
    df.to_csv(RESULTS_DIR / "rotation_check.csv", index=False)

    print(f"{len(df)} light curves, {int(df['flagged'].sum())} flagged by the dip screen\n")
    g = df.groupby("flagged").agg(n=("tic", "size"), median_amp_ppt=("amp_ppt", "median"),
                                  frac_fast_rotator=("fast_rotator", "mean"),
                                  median_prot_d=("prot_d", "median"))
    print(g.round(3).to_string())
    print("\nFraction flagged, by variability amplitude:")
    bins = [0, 2, 5, 10, 20, 50, np.inf]
    df["amp_bin"] = pd.cut(df["amp_ppt"], bins)
    print(df.groupby("amp_bin", observed=True)["flagged"].agg(["size", "mean"]).round(3).to_string())
    print("\nFraction flagged, fast rotators (P < 2 d, LS power > 0.3) vs the rest:")
    print(df.groupby("fast_rotator")["flagged"].agg(["size", "mean"]).round(3).to_string())
