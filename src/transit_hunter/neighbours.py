# AI-assisted (Claude): nearby-star (blend) check for vetting, daily task 14 Dec 2026.
"""Could a NEARBY star have made the dip?

A TESS pixel is 21 arcseconds wide, so the light of stars up to a few pixels away from the target mixes into
its aperture. If one of those neighbours is an eclipsing binary, its eclipse shows up as a shallow dip in the
target's light curve: a "blend", the most common false positive for faint stars.

The SPOC light curves we use (PDCSAP) are already corrected for the neighbours' extra light (the CROWDSAP
correction), so the depth we measure is relative to the TARGET's own flux. If a neighbour with flux ratio
f = F_neighbour / F_target (from the TESS magnitudes: f = 10^(-0.4 * (Tmag_n - Tmag_t))) dimmed by a fraction
D, the target's light curve would show a dip of depth d = D * f (times the part of the neighbour's light that
falls in the aperture, at most 1). So the neighbour must have dimmed by at least

    D_needed = d / f.

A star cannot lose more than all its light (D <= 1), and eclipsing binaries rarely dim by more than ~50-70%.
So a neighbour with D_needed <= max_eclipse_depth COULD be the source; one with D_needed > 1 cannot, however
close it is. Assuming its whole light falls in the aperture makes this test generous to blends: it only rules
neighbours OUT, it never proves that one is the source (that needs the centroid test on pixel data).

Neighbours come from the TESS Input Catalog (TIC v8, built on Gaia DR2) through MAST: every TIC object within
`radius_arcsec`, excluding the target itself and TIC entries marked as artifacts, splits or duplicates.
"""
from __future__ import annotations

import time as _time
from pathlib import Path

import numpy as np
import pandas as pd

TESS_PIXEL_ARCSEC = 21.0
NEIGHBOUR_COLS = ["tic", "neighbour", "tmag", "dist_arcsec", "target_tmag", "contratio"]
BAD_DISPOSITIONS = {"ARTIFACT", "SPLIT", "DUPLICATE"}


def flux_ratio(tmag_neighbour, tmag_target):
    """Flux of the neighbour relative to the target, from TESS magnitudes."""
    return 10.0 ** (-0.4 * (np.asarray(tmag_neighbour, float) - float(tmag_target)))


def blend_sources(depth: float, target_tmag: float, neighbours: pd.DataFrame, max_dist_arcsec: float = 63.0,
                  max_eclipse_depth: float = 1.0) -> dict:
    """Which neighbours (columns tmag, dist_arcsec) could have made a dip of fractional `depth` on the target.

    Returns n_neighbours (within max_dist_arcsec), n_possible (D_needed <= max_eclipse_depth), and for the most
    plausible source (smallest D_needed): its needed eclipse depth, Tmag difference and distance (NaN if none).
    """
    out = dict(n_neighbours=0, n_possible=0, best_needed_depth=np.nan, best_dtmag=np.nan, best_dist_arcsec=np.nan)
    if not (np.isfinite(depth) and depth > 0 and np.isfinite(target_tmag)):
        return out
    tm = pd.to_numeric(neighbours["tmag"], errors="coerce")   # object dtype after a concat with an empty cache
    dist = pd.to_numeric(neighbours["dist_arcsec"], errors="coerce")
    nb = pd.DataFrame(dict(tmag=tm, dist_arcsec=dist))[(dist <= max_dist_arcsec) & tm.notna()]
    out["n_neighbours"] = int(len(nb))
    if not len(nb):
        return out
    needed = depth / flux_ratio(nb["tmag"].to_numpy(float), target_tmag)
    out["n_possible"] = int((needed <= max_eclipse_depth).sum())
    j = int(np.argmin(needed))
    out.update(best_needed_depth=float(needed[j]), best_dtmag=float(nb["tmag"].iloc[j] - target_tmag),
               best_dist_arcsec=float(nb["dist_arcsec"].iloc[j]))
    return out


def clean_cone(cone: pd.DataFrame, tic: int) -> pd.DataFrame:
    """MAST TIC cone (columns ID, Tmag, dstArcSec, disposition, contratio) -> NEIGHBOUR_COLS rows for one target:
    drops the target itself and TIC artifacts/splits/duplicates."""
    ids = cone["ID"].astype(np.int64)
    me = cone[ids == int(tic)]
    t_tmag = float(me["Tmag"].iloc[0]) if len(me) else np.nan
    contr = float(me["contratio"].iloc[0]) if len(me) and "contratio" in me else np.nan
    disp = cone["disposition"].fillna("").astype(str).str.upper() if "disposition" in cone else ""
    keep = (ids != int(tic)) & ~pd.Series(disp, index=cone.index).isin(BAD_DISPOSITIONS)
    nb = cone[keep]
    return pd.DataFrame(dict(tic=int(tic), neighbour=nb["ID"].astype(np.int64).to_numpy(),
                             tmag=nb["Tmag"].astype(float).to_numpy(), dist_arcsec=nb["dstArcSec"].astype(float).to_numpy(),
                             target_tmag=t_tmag, contratio=contr), columns=NEIGHBOUR_COLS)


def _to_pandas(table) -> pd.DataFrame:
    cols = [c for c in ("ID", "Tmag", "dstArcSec", "disposition", "contratio") if c in table.colnames]
    return table[cols].to_pandas()


def fetch_neighbours(tics, cache: Path, radius_arcsec: float = 126.0, pause_s: float = 0.2,
                     log=print) -> pd.DataFrame:
    """TIC neighbours of each star within radius_arcsec (6 TESS pixels), from MAST, cached in `cache` (CSV with
    NEIGHBOUR_COLS; a star with no neighbour keeps one row with neighbour = -1 so it is not queried again).
    Network: astroquery.mast. Returns the cached rows of the requested stars."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from astroquery.mast import Catalogs

    cache = Path(cache)
    have = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=NEIGHBOUR_COLS)
    todo = sorted(set(int(t) for t in tics) - set(have["tic"].astype(int)))
    if todo:
        log(f"querying MAST for {len(todo)} stars ({len(have['tic'].unique())} cached)")
        pos = Catalogs.query_criteria(catalog="Tic", ID=todo)
        pos = {int(i): (float(r), float(d)) for i, r, d in zip(pos["ID"], pos["ra"], pos["dec"])}
        new = []
        for k, tic in enumerate(todo):
            if tic not in pos:
                log(f"  TIC {tic}: not found in the TIC")
                continue
            for attempt in range(3):
                try:
                    c = SkyCoord(*pos[tic], unit="deg")
                    cone = _to_pandas(Catalogs.query_region(c, radius=radius_arcsec * u.arcsec, catalog="Tic"))
                    break
                except Exception as e:   # MAST is often slow; retry, then give up on this star for now
                    log(f"  TIC {tic}: {type(e).__name__}, retry {attempt + 1}")
                    _time.sleep(5 * (attempt + 1))
            else:
                continue
            rows = clean_cone(cone, tic)
            if not len(rows):
                rows = pd.DataFrame([dict(tic=tic, neighbour=-1, tmag=np.nan, dist_arcsec=np.nan,
                                          target_tmag=np.nan, contratio=np.nan)])
                me = cone[cone["ID"].astype(np.int64) == tic]
                if len(me):
                    rows["target_tmag"] = float(me["Tmag"].iloc[0])
            new.append(rows)
            if (k + 1) % 25 == 0 or k + 1 == len(todo):   # save as we go: a crash keeps what was fetched
                have = pd.concat([have, *new], ignore_index=True)
                new = []
                cache.parent.mkdir(parents=True, exist_ok=True)
                have.to_csv(cache, index=False)
                log(f"  {k + 1}/{len(todo)} stars done")
            _time.sleep(pause_s)
    return have[have["tic"].astype(int).isin(set(int(t) for t in tics))]


def blend_table(events: pd.DataFrame, neighbours: pd.DataFrame, depth_col: str = "local_depth",
                max_dist_arcsec: float = 63.0, max_eclipse_depth: float = 1.0) -> pd.DataFrame:
    """blend_sources for every event (columns tic and depth_col), aligned with events. Adds target_tmag and
    contratio (TIC contamination ratio) too. Events of stars missing from `neighbours` get NaN."""
    by_tic = {int(t): g for t, g in neighbours.groupby("tic")}
    rows = []
    for tic, depth in zip(events["tic"].astype(int), events[depth_col].astype(float)):
        g = by_tic.get(tic)
        if g is None:
            rows.append(dict(n_neighbours=np.nan, n_possible=np.nan, best_needed_depth=np.nan, best_dtmag=np.nan,
                             best_dist_arcsec=np.nan, target_tmag=np.nan, contratio=np.nan))
            continue
        nb = g[g["neighbour"] >= 0]
        r = blend_sources(depth, float(g["target_tmag"].iloc[0]), nb, max_dist_arcsec, max_eclipse_depth)
        rows.append(dict(**r, target_tmag=float(g["target_tmag"].iloc[0]), contratio=float(g["contratio"].iloc[0])))
    return pd.DataFrame(rows, index=events.index)
