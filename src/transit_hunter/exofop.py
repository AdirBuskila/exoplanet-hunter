# AI-assisted (Claude): cross-match of search events with today's ExoFOP TOI and community-TOI (CTOI) tables.
"""Is a dip we found already on ExoFOP?

ExoFOP (the TESS follow-up website) lists two kinds of planet candidates:
  * TOIs  - "TESS Objects of Interest", released by the TESS team,
  * CTOIs - "community TOIs", submitted by anyone else (this is the list our own candidates would join).
A candidate of ours may only be called "not on ExoFOP as of <date>" after both lists were checked on that date.

Two levels of match, because a star can have a known planet AND a new one:
  * star level:  the star has a TOI / CTOI at all,
  * event level: the time of our dip falls on a predicted transit of that TOI / CTOI. The allowed timing error
    grows with the number of orbits since the catalogue epoch (period error x orbits), because old ephemerides drift.
A catalogue entry with no period (a single transit) matches only at its own epoch.
  * "similar" (added 14 Dec after looking at search 1): the dip is not at a predicted time, but its depth and
    duration are both within a factor 2 of a TOI / CTOI on the same star. In search 1 all 21 such events sat at
    one constant phase of the catalogued period with the catalogued depth: the same object, with an ephemeris
    that has drifted further than its quoted error. They are treated as known, not as new.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import BTJD_OFFSET, CATALOG_DIR
from .targets import CTOI_URL, _get
from .catalog import TOI_URL

_TOI_COLS = {"TIC ID": "tic", "TOI": "name", "TFOPWG Disposition": "disposition", "Epoch (BJD)": "epoch",
             "Epoch (BJD) err": "epoch_err", "Period (days)": "period", "Period (days) err": "period_err",
             "Duration (hours)": "duration_hours", "Depth (ppm)": "depth_ppm",
             "Date TOI Alerted (UTC)": "date"}
_CTOI_COLS = {"TIC ID": "tic", "CTOI": "name", "User Disposition": "disposition", "Transit Epoch (BJD)": "epoch",
              "Transit Epoch (BJD) err": "epoch_err", "Period (days)": "period", "Period (days) Error": "period_err",
              "Duration (hrs)": "duration_hours", "Depth ppm": "depth_ppm", "CTOI lastmod": "date",
              "Promoted to TOI": "promoted_toi"}

STATUSES = ["toi_transit", "ctoi_transit", "toi_similar", "ctoi_similar", "star_has_toi", "star_has_ctoi",
            "not_on_exofop"]
KNOWN_STATUSES = STATUSES[:4]   # the dip itself is (very probably) the catalogued object


def fetch_tables(date: str, catalog_dir: Path = CATALOG_DIR, force: bool = False) -> tuple[Path, Path]:
    """Download today's TOI and CTOI tables to dated files (the training-time exofop_toi.csv is never touched,
    because the known-transit masks of the trained models depend on it)."""
    out = []
    for kind, url in (("toi", TOI_URL), ("ctoi", CTOI_URL)):
        p = Path(catalog_dir) / f"exofop_{kind}_{date}.csv"
        if force or not p.exists():
            p.write_bytes(_get(url, timeout=180))
        out.append(p)
    return out[0], out[1]


def to_btjd(epoch) -> np.ndarray:
    """Catalogue epochs -> BTJD (BJD - 2457000). Community entries are sometimes typed in already as BTJD
    (a number of a few thousand); anything else that is not a full BJD is unusable -> NaN."""
    e = pd.to_numeric(pd.Series(epoch), errors="coerce").to_numpy(float)
    out = np.full(e.shape, np.nan)
    full = e > 2_400_000
    out[full] = e[full] - BTJD_OFFSET
    short = (e > 0) & (e < 10_000)
    out[short] = e[short]
    return out


# ---------------------------------------------------------------- AI-assisted (Claude), 21 Dec 2026
DAYS_RATIO = 0.15    # a listed length below this part of a central transit's length ...
DAYS_SANE = (0.2, 3.0)   # ... that becomes this ordinary once multiplied by 24, was typed in days
DAYS_MAX_LISTED = 0.7    # longer listed values stay hours (0.7 d = 17 h is already a very long transit)


def durations_in_days(duration, period, logg, radius) -> np.ndarray:
    """True where a catalogue duration "in hours" is really in days. About 1,000 community entries (almost all of two
    teams) are: their transits would last a few minutes. Yardstick: the length of a central transit on a circular orbit,
    from the period and the star's surface gravity and radius (the Sun's density where these are missing)."""
    d, p, g, r = (pd.to_numeric(pd.Series(v), errors="coerce").to_numpy(float) for v in (duration, period, logg, radius))
    with np.errstate(all="ignore"):
        rho = 1.41 * 10 ** (g - 4.438) / r                                    # g/cm^3; the Sun has 1.41 and log g 4.438
        rho = np.where(np.isfinite(rho) & (rho > 0), rho, 1.41)
        a_r = (6.674e-8 * rho * (p * 86400.0) ** 2 / (3 * np.pi)) ** (1 / 3)
        ratio = d / (24.0 * p / np.pi * np.arcsin(np.clip(1 / a_r, 0, 1)))
        return (d < DAYS_MAX_LISTED) & (ratio > 0) & (ratio < DAYS_RATIO) & (24 * ratio >= DAYS_SANE[0]) & (24 * ratio <= DAYS_SANE[1])


def load_ephemerides(path: Path, kind: str) -> pd.DataFrame:
    """TOI or CTOI table -> one tidy table: tic, name, kind, disposition, epoch_btjd, epoch_err, period,
    period_err, duration_days, depth_ppm, date (+ promoted_toi for CTOIs)."""
    cols = _TOI_COLS if kind == "toi" else _CTOI_COLS
    raw = pd.read_csv(path, low_memory=False)
    missing = [c for c in cols if c not in raw.columns]
    if missing:
        raise KeyError(f"ExoFOP changed its {kind.upper()} column names; missing: {missing}")
    df = raw[list(cols)].rename(columns=cols)
    df = df[pd.to_numeric(df["tic"], errors="coerce").notna()].copy()
    df["tic"] = df["tic"].astype(np.int64)
    df["kind"] = kind
    df["name"] = df["name"].astype(str)
    df["epoch_btjd"] = to_btjd(df["epoch"])
    for c in ("epoch_err", "period", "period_err", "duration_hours", "depth_ppm"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["duration_days"] = df["duration_hours"] / 24.0
    star = ["Stellar log(g) (cm/s^2)", "Stellar Radius (R_Sun)"]
    if kind == "ctoi" and set(star) <= set(raw.columns):      # AI-assisted (Claude), 21 Dec: some entries are in days
        in_days = durations_in_days(df["duration_hours"], df["period"], *(raw.loc[df.index, c] for c in star))
        df.loc[in_days, "duration_days"] = df.loc[in_days, "duration_hours"]
    return df.drop(columns=["epoch", "duration_hours"]).reset_index(drop=True)


def transit_offset(t: float, row, pad_factor: float = 2.0, min_half_width: float = 0.1,
                   default_dur: float = 0.2) -> tuple[float, float]:
    """(offset, allowed): days from time t to the nearest predicted transit of one catalogue row, and the
    allowed error = max(pad_factor x half the catalogue duration, min_half_width) [as in
    catalog.known_transit_mask] + epoch error + |orbits since the epoch| x period error.
    Returns (nan, nan) for a row with no usable epoch."""
    t0 = row["epoch_btjd"]
    if not np.isfinite(t0):
        return np.nan, np.nan
    dur = row["duration_days"] if np.isfinite(row["duration_days"]) and row["duration_days"] > 0 else default_dur
    allowed = max(pad_factor * dur / 2.0, min_half_width)
    if np.isfinite(row["epoch_err"]):
        allowed += abs(row["epoch_err"])
    p = row["period"]
    if np.isfinite(p) and p > 0:
        n = np.round((t - t0) / p)
        off = (t - t0) - n * p
        if np.isfinite(row["period_err"]):
            allowed += abs(n) * abs(row["period_err"])
        allowed = min(allowed, p / 2.0)      # beyond half a period the ephemeris says nothing: every time matches
    else:
        off = t - t0
    return float(off), float(allowed)


def similar_shape(depth: float, duration_h: float, row, factor: float = 2.0) -> bool:
    """True if the event's depth (fraction) and duration (hours) are both within `factor` of the catalogue row's.
    Missing numbers on either side -> False (we cannot say)."""
    cd, cdur = row["depth_ppm"] * 1e-6, row["duration_days"] * 24.0
    vals = np.array([depth, duration_h, cd, cdur], float)
    if not (np.isfinite(vals).all() and (vals > 0).all()):
        return False
    return bool(1 / factor <= depth / cd <= factor and 1 / factor <= duration_h / cdur <= factor)


def crossmatch(events: pd.DataFrame, toi: pd.DataFrame, ctoi: pd.DataFrame) -> pd.DataFrame:
    """Add to each event (needs tic, t_mid, duration_h; depth for the "similar" rule): xm_n_toi / xm_n_ctoi (entries on the star), xm_match
    (name of the time-matched entry, TOIs first, then the closest), xm_match_disp, xm_offset_h, xm_status
    (one of STATUSES) and xm_star_disp (dispositions on the star, e.g. "PC,FP")."""
    ev = events.copy()
    by_tic = {"toi": dict(tuple(toi.groupby("tic"))), "ctoi": dict(tuple(ctoi.groupby("tic")))}
    n_toi, n_ctoi, match, mdisp, moff, status, sdisp = [], [], [], [], [], [], []
    for r in ev.itertuples():
        rows = {k: by_tic[k].get(int(r.tic)) for k in ("toi", "ctoi")}
        n_toi.append(0 if rows["toi"] is None else len(rows["toi"]))
        n_ctoi.append(0 if rows["ctoi"] is None else len(rows["ctoi"]))
        half = 0.5 * float(r.duration_h) / 24.0 if np.isfinite(r.duration_h) else 0.0
        best = None
        for kind in ("toi", "ctoi"):
            if rows[kind] is None or best is not None:
                continue
            for _, c in rows[kind].iterrows():
                off, allowed = transit_offset(float(r.t_mid), c)
                if np.isfinite(off) and abs(off) <= allowed + half and (best is None or abs(off) < abs(best[2])):
                    best = (kind, c, off)
        disp = [str(d) for k in ("toi", "ctoi") if rows[k] is not None for d in rows[k]["disposition"].dropna()]
        sdisp.append(",".join(sorted(set(disp))))
        if best is not None:
            match.append(("TOI " if best[0] == "toi" else "CTOI ") + best[1]["name"])
            mdisp.append("" if pd.isna(best[1]["disposition"]) else str(best[1]["disposition"]))
            moff.append(best[2] * 24.0)
            status.append(best[0] + "_transit")
        else:
            sim = None
            for kind in ("toi", "ctoi"):
                if rows[kind] is None or sim is not None:
                    continue
                for _, c in rows[kind].iterrows():
                    if similar_shape(float(getattr(r, "depth", np.nan)), float(r.duration_h), c):
                        sim = (kind, c)
                        break
            moff.append(np.nan)
            if sim is not None:
                match.append(("TOI " if sim[0] == "toi" else "CTOI ") + sim[1]["name"])
                mdisp.append("" if pd.isna(sim[1]["disposition"]) else str(sim[1]["disposition"]))
                status.append(sim[0] + "_similar")
            else:
                match.append(""), mdisp.append("")
                status.append("star_has_toi" if n_toi[-1] else "star_has_ctoi" if n_ctoi[-1] else "not_on_exofop")
    ev["xm_n_toi"], ev["xm_n_ctoi"], ev["xm_star_disp"] = n_toi, n_ctoi, sdisp
    ev["xm_match"], ev["xm_match_disp"], ev["xm_offset_h"], ev["xm_status"] = match, mdisp, moff, status
    return ev


def new_since(old: pd.DataFrame, new: pd.DataFrame, tics) -> pd.DataFrame:
    """Rows of `new` on our stars whose name is not in `old` (entries added since the older table)."""
    tics = set(int(t) for t in tics)
    return new[new["tic"].isin(tics) & ~new["name"].isin(set(old["name"]))].reset_index(drop=True)


# ---------------------------------------------------------------- AI-assisted (Claude), 15 Dec 2026
NEARBY_FLAG = "blend_of_known_object"
MAX_WINDOW_FRAC = 0.25    # if the allowed timing error covers more than this part of the period, a match means nothing


def nearby_known(events: pd.DataFrame, neighbours: pd.DataFrame, tables) -> pd.DataFrame:
    """Is the dip the transit of a TOI / CTOI on a NEIGHBOURING star, seen through the shared pixels?
    crossmatch() only looks at the star itself: in search 2 a "new" dip was the light of a confirmed planet's star 17
    arcseconds away (under one TESS pixel, so the centroid test cannot separate them either).
    events: tic, t_mid, duration_h. neighbours: tic, neighbour, dist_arcsec (neighbours.fetch_neighbours, 126").
    tables: list of load_ephemerides() tables. Returns nk_name, nk_dist_arcsec, nk_offset_h per event (closest star)."""
    cat = pd.concat(list(tables), ignore_index=True)
    by = dict(tuple(cat.groupby("tic")))
    near = neighbours[neighbours["neighbour"].isin(list(by))].sort_values("dist_arcsec")
    near = dict(tuple(near.groupby("tic")))
    rows = []
    for r in events.itertuples():
        hit = dict(nk_name="", nk_dist_arcsec=np.nan, nk_offset_h=np.nan)
        half = 0.5 * float(r.duration_h) / 24.0 if np.isfinite(r.duration_h) else 0.0
        for n in near.get(int(r.tic), pd.DataFrame()).itertuples():
            for _, c in by[int(n.neighbour)].iterrows():
                off, allowed = transit_offset(float(r.t_mid), c)
                if not np.isfinite(off) or abs(off) > allowed + half:
                    continue
                if np.isfinite(c["period"]) and c["period"] > 0 and allowed > MAX_WINDOW_FRAC * c["period"]:
                    continue
                hit = dict(nk_name=f"{c['kind'].upper()} {c['name']}", nk_dist_arcsec=float(n.dist_arcsec),
                           nk_offset_h=off * 24)
                break
            if hit["nk_name"]:
                break
        rows.append(hit)
    return pd.DataFrame(rows, index=events.index, columns=["nk_name", "nk_dist_arcsec", "nk_offset_h"])


def add_nearby_flag(events: pd.DataFrame, neighbours: pd.DataFrame, tables) -> pd.DataFrame:
    """events + nk_* columns, NEARBY_FLAG appended to `flags`, `passed` updated."""
    nk = nearby_known(events, neighbours, tables)
    out = events.drop(columns=[c for c in nk if c in events]).join(nk)
    hit = out["nk_name"] != ""
    flags = out["flags"].fillna("") if "flags" in out else pd.Series("", index=out.index)
    out["flags"] = [f"{f};{NEARBY_FLAG}".strip(";") if h and NEARBY_FLAG not in f.split(";") else f
                    for f, h in zip(flags, hit)]
    if "passed" in out:
        out["passed"] = out["passed"].astype(bool) & ~hit
    return out
