# AI-assisted (Claude): build the M-dwarf target list (stars, sectors, star parameters, known-object flags).
"""Which stars we search, and what is already known about them.

Pipeline (scripts/04_build_target_list.py):
  1. SPOC 2-minute target lists for each sector -> (tic, sector) pairs
  2. TESS Input Catalog (TIC v8.2) -> Teff, logg, radius, mass, Tmag
  3. keep M dwarfs (select_mdwarfs)
  4. flag stars with known TOIs, community TOIs (CTOIs), confirmed planets or eclipsing binaries
Flagged stars are kept: they are still searched, and used for evaluation, but never as
"no transit" training examples (see clean_paths).
"""
from __future__ import annotations

import io
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .config import CATALOG_DIR

TARGETS_CSV = CATALOG_DIR / "mdwarf_targets.csv"
SPOC_LIST_DIR = CATALOG_DIR / "spoc_targets"
SPOC_LIST_URL = "https://tess.mit.edu/public/target_lists/2m/all_targets_S{sector:03d}_v1.csv"
CTOI_URL = "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv"
EXOARCHIVE_TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
EB_URL = "https://tessebs.villanova.edu/?order_by=tic&page={page}"
EB_VIZIER = "J/ApJS/258/16"     # TESS eclipsing binaries, Prsa et al. 2022 (sectors 1-26 only)

# M-dwarf cut (design doc, approved 25 Nov 2026)
TEFF_MAX = 3900.0
LOGG_MIN = 4.5
RADIUS_MAX = 0.65
RADIUS_MIN = 0.08   # below this: white dwarfs or bad TIC values
LOGG_MAX = 5.5      # above this: white dwarfs

DEEP_DIP_SNR = 15.0   # dip screen: far above what we hope to find; flags eclipses and big known planets

FLAG_COLUMNS = ["is_toi", "is_ctoi", "is_known_planet", "is_eb", "has_deep_dip"]
COLUMNS = ["tic", "sector", "teff", "radius", "logg", "mass", "tmag"] + FLAG_COLUMNS


def _get(url: str, timeout: int = 120, tries: int = 3) -> bytes:
    """HTTP GET with a few retries. Raises a clear error naming the URL."""
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            last = e
        except Exception as e:  # network hiccups
            last = e
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"could not download {url}: {last}")


def parse_target_list(path_or_buffer, sector: int) -> pd.DataFrame:
    """Read one SPOC target-list CSV (comment lines start with '#') -> DataFrame[tic, sector]."""
    df = pd.read_csv(path_or_buffer, comment="#")
    return pd.DataFrame({"tic": df["TICID"].astype(np.int64), "sector": int(sector)})


def fetch_sector_targets(sectors: Iterable[int]) -> pd.DataFrame:
    """All 2-minute targets of the given sectors. Each list is cached in SPOC_LIST_DIR.

    A sector whose list is not posted yet (HTTP 404) is skipped with a warning.
    """
    SPOC_LIST_DIR.mkdir(parents=True, exist_ok=True)
    parts = []
    for s in sectors:
        cache = SPOC_LIST_DIR / f"all_targets_S{s:03d}_v1.csv"
        if not cache.exists():
            try:
                cache.write_bytes(_get(SPOC_LIST_URL.format(sector=s)))
            except urllib.error.HTTPError as e:
                print(f"  warning: no target list for sector {s} yet ({e.code}), skipped")
                continue
        parts.append(parse_target_list(cache, s))
    if not parts:
        return pd.DataFrame(columns=["tic", "sector"])
    return pd.concat(parts, ignore_index=True).drop_duplicates()


def fetch_tic_params(tics: Sequence[int], batch: int = 500, verbose: bool = True) -> pd.DataFrame:
    """Star parameters from the TESS Input Catalog -> DataFrame[tic, teff, logg, radius, mass, tmag]."""
    from astroquery.mast import Catalogs

    tics = [int(t) for t in tics]
    parts = []
    for i in range(0, len(tics), batch):
        ids = tics[i:i + batch]
        for k in range(3):
            try:
                t = Catalogs.query_criteria(catalog="Tic", ID=ids)
                break
            except Exception as e:
                if k == 2:
                    raise RuntimeError(f"TIC query failed for batch starting at {i}: {e}")
                time.sleep(10 * (k + 1))
        d = t.to_pandas()
        parts.append(pd.DataFrame({"tic": d["ID"].astype(np.int64), "teff": d["Teff"], "logg": d["logg"],
                                   "radius": d["rad"], "mass": d["mass"], "tmag": d["Tmag"]}))
        if verbose and (i // batch) % 10 == 0:
            print(f"  TIC parameters: {min(i + batch, len(tics))}/{len(tics)}", flush=True)
    return pd.concat(parts, ignore_index=True).drop_duplicates("tic")


def select_mdwarfs(df: pd.DataFrame) -> pd.DataFrame:
    """Keep M dwarfs: Teff <= 3900 K and (logg >= 4.5 or R* <= 0.65 Rsun). Missing Teff -> dropped."""
    teff = pd.to_numeric(df["teff"], errors="coerce")
    logg = pd.to_numeric(df["logg"], errors="coerce")
    rad = pd.to_numeric(df["radius"], errors="coerce")
    keep = (teff <= TEFF_MAX) & ((logg >= LOGG_MIN) | (rad <= RADIUS_MAX))
    keep &= ~(rad < RADIUS_MIN) & ~(logg > LOGG_MAX)   # NaN radius/logg alone doesn't exclude
    return df.loc[keep.fillna(False).to_numpy()].reset_index(drop=True)


def fetch_ctoi_tics() -> set[int]:
    df = pd.read_csv(io.BytesIO(_get(CTOI_URL)), low_memory=False)
    return set(pd.to_numeric(df["TIC ID"], errors="coerce").dropna().astype(np.int64).tolist())


def fetch_known_planet_tics() -> set[int]:
    q = "select distinct tic_id from pscomppars where tic_id is not null"
    url = EXOARCHIVE_TAP + "?" + urllib.parse.urlencode({"query": q, "format": "csv"})
    df = pd.read_csv(io.BytesIO(_get(url)))
    ids = df["tic_id"].astype(str).str.replace("TIC", "", regex=False).str.strip()
    return set(pd.to_numeric(ids, errors="coerce").dropna().astype(np.int64).tolist())


def parse_eb_page(html: str) -> set[int]:
    """TIC IDs (printed as 10-digit numbers in table cells) from one page of the Villanova EB catalogue."""
    return {int(m) for m in re.findall(r">\s*(\d{10})\s*<", html)}


def fetch_eb_tics(max_pages: int = 200) -> set[int]:
    """TESS eclipsing binaries from the live Villanova catalogue (tessebs.villanova.edu), all pages.

    The live catalogue extends Prsa et al. 2022 (sectors 1-26). Falls back to VizieR J/ApJS/258/16.
    """
    out: set[int] = set()
    try:
        first = _get(EB_URL.format(page=1)).decode("utf-8", "replace")
        m = re.search(r"Page\s+1\s+of\s+(\d+)", first)
        n_pages = min(int(m.group(1)) if m else 1, max_pages)
        out |= parse_eb_page(first)
        for page in range(2, n_pages + 1):
            out |= parse_eb_page(_get(EB_URL.format(page=page)).decode("utf-8", "replace"))
    except Exception as e:
        print(f"  warning: Villanova EB catalogue failed ({e}); trying VizieR")
        from astroquery.vizier import Vizier
        for t in Vizier(row_limit=-1, columns=["TIC"]).get_catalogs(EB_VIZIER):
            if "TIC" in t.colnames:
                out |= set(np.asarray(t["TIC"], dtype=np.int64).tolist())
    if not out:
        raise RuntimeError("no eclipsing binaries found in either source")
    return out


def add_flags(df: pd.DataFrame, toi_tics, ctoi_tics, planet_tics, eb_tics) -> pd.DataFrame:
    """Add the known-object flag columns. has_deep_dip starts False (set by the dip screen)."""
    out = df.copy()
    for col, s in (("is_toi", toi_tics), ("is_ctoi", ctoi_tics),
                   ("is_known_planet", planet_tics), ("is_eb", eb_tics)):
        out[col] = out["tic"].isin(set(s))
    out["has_deep_dip"] = False
    return out


def carry_over_dip_flags(new: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    """Keep has_deep_dip from a previous target list when rebuilding it, so re-running
    04_build_target_list.py doesn't silently let deep-dip light curves back into training."""
    out = new.copy()
    flagged = set(map(tuple, old.loc[old["has_deep_dip"].astype(bool), ["tic", "sector"]].to_numpy().tolist()))
    out["has_deep_dip"] = [(int(a), int(b)) in flagged for a, b in zip(out["tic"], out["sector"])]
    return out


def load_targets(path: Path = TARGETS_CSV) -> pd.DataFrame:
    return pd.read_csv(path)


def max_dip_snr(path: Path, cfg=None) -> float:
    """Strongest box-shaped dip (in sigma) anywhere in one light curve, after the usual cleaning.

    Used by the deep-dip screen: a light curve with a dip above DEEP_DIP_SNR is never used as a
    "no transit" training example (it may hold an eclipsing binary or an uncatalogued planet).
    Gaps count as zero signal. Returns 0.0 for light curves too short to search.
    """
    from .baseline import box_search, default_durations
    from .config import PipelineConfig
    from .dataset import load_binned
    from .preprocess import detrend, normalize

    cfg = cfg or PipelineConfig()
    _, flux = load_binned(Path(path), cfg)
    durs = default_durations(cfg.cadence_days)
    win = round(cfg.detrend_window_days / cfg.cadence_days)
    if np.isfinite(flux).sum() < max(int(durs.max()) * 2, win):
        return 0.0
    x, _ = normalize(detrend(flux, win))
    score = box_search(x, durs)[0]
    return float(max(score, 0.0)) if np.isfinite(score) else 0.0


def clean_paths(paths, targets: pd.DataFrame) -> list[Path]:
    """Light-curve files of stars with no flag at all (safe as "no transit" training examples).

    A star is excluded entirely if ANY of its sectors is flagged: an eclipsing binary that shows a
    deep eclipse in one sector may have a shallower or partial one in the next.
    """
    from .dataset import tic_of

    flagged = set(targets.loc[targets[FLAG_COLUMNS].astype(bool).any(axis=1), "tic"].astype(int))
    known = set(targets["tic"].astype(int))
    return [p for p in paths if tic_of(p) in known and tic_of(p) not in flagged]
