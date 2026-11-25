# AI-assisted (Claude): ExoFOP TOI catalogue download and known-transit masking.
"""The TOI (TESS Object of Interest) table from ExoFOP.

Used for three things:
  1. picking stars to download,
  2. masking transits of already-known candidates so they never end up in the "no transit" class,
  3. later: cross-matching our own detections against what is already known.
"""
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

from .config import BTJD_OFFSET, CATALOG_DIR

TOI_URL = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"
TOI_CSV = CATALOG_DIR / "exofop_toi.csv"

# ExoFOP column name -> our short name
_COLUMNS = {
    "TIC ID": "tic",
    "TOI": "toi",
    "TFOPWG Disposition": "disposition",   # CP/KP = confirmed/known planet, PC = candidate, FP/FA = false
    "TESS Mag": "tmag",
    "Epoch (BJD)": "epoch_bjd",
    "Period (days)": "period",
    "Duration (hours)": "duration_hours",
    "Depth (ppm)": "depth_ppm",
    "Planet Radius (R_Earth)": "rp_earth",
    "Stellar Radius (R_Sun)": "rs_sun",
    "Stellar Eff Temp (K)": "teff",
    "Sectors": "sectors",
}


def fetch_toi_table(force: bool = False, path: Path = TOI_CSV) -> Path:
    """Download the current TOI table (a few MB). Re-uses the local copy unless force=True."""
    if path.exists() and not force:
        return path
    req = urllib.request.Request(TOI_URL, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    path.write_bytes(data)
    return path


def load_toi_table(path: Path = TOI_CSV) -> pd.DataFrame:
    """Load the TOI table with short column names and times converted to BTJD."""
    raw = pd.read_csv(path, low_memory=False)
    missing = [c for c in _COLUMNS if c not in raw.columns]
    if missing:
        raise KeyError(f"ExoFOP changed its column names; missing: {missing}")
    df = raw[list(_COLUMNS)].rename(columns=_COLUMNS)
    df["tic"] = df["tic"].astype(np.int64)
    df["epoch_btjd"] = df["epoch_bjd"] - BTJD_OFFSET
    df["duration_days"] = df["duration_hours"] / 24.0
    return df


def known_transit_mask(time: np.ndarray, toi_rows: pd.DataFrame, pad_factor: float = 2.0,
                       min_half_width: float = 0.1) -> np.ndarray:
    """True where `time` falls inside a transit of any catalogued TOI of this star.

    The masked half-width is pad_factor x half the catalogue duration (at least min_half_width days),
    because catalogue ephemerides drift and durations are uncertain.
    """
    mask = np.zeros(time.shape, dtype=bool)
    for row in toi_rows.itertuples():
        if not np.isfinite(row.epoch_btjd):
            continue
        dur = row.duration_days if np.isfinite(row.duration_days) else 0.2
        half = max(pad_factor * dur / 2.0, min_half_width)
        if np.isfinite(row.period) and row.period > 0:
            phase = (time - row.epoch_btjd + 0.5 * row.period) % row.period - 0.5 * row.period
        else:  # single-transit TOI: only one known event
            phase = time - row.epoch_btjd
        mask |= np.abs(phase) < half
    return mask
