# AI-assisted (Claude): look a star up in the list of known variable stars (VSX). Daily task, 16 Dec 2026.
"""Is our star, or a star next to it, already known to change its brightness?

VSX (the International Variable Star Index of the AAVSO, about 10 million stars; Watson et al. 2006) collects variable
stars from all surveys, with a type and often a period. Three kinds matter for a dip:

  eclipsing   two stars that pass in front of each other (types E, EA, EB, EW, EC, ED, ESD, ELL+E ...): their eclipse is
              the classic fake planet
  young/dust  young stars with discs (TTS, YSO, IN..., UXOR, DIP ...): irregular fading, the "dippers" of 15 Dec
  other       spots, pulsation, flares (BY, ROT, RS, UV ...): normal for M dwarfs and no reason to reject a dip

The type EP means "star with a transiting planet" and is NOT counted as eclipsing.

A TESS pixel is 21 arcsec wide, so an eclipsing star a few pixels away can also make the dip. `lookup` therefore
returns every VSX entry within `radius_arcsec`, and `star_verdicts` separates "our star" (within OWN_ARCSEC; wide
because M dwarfs move and VSX positions have different dates) from neighbours.

Only an eclipsing type ON OUR STAR rejects a dip (flag `vsx_eclipsing`). An eclipsing neighbour or a young star is a caution.
Not being in VSX proves nothing: the list is far from complete for faint stars.

Data: VizieR table B/vsx/vsx, asked by position. The main server (Strasbourg) was down on 15-16 Dec 2026, so the
mirrors are tried in turn.
"""
from __future__ import annotations

import re
import time as _time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

MIRRORS = ["https://vizier.cfa.harvard.edu", "https://vizier.cds.unistra.fr"]
OWN_ARCSEC = 10.0
VSX_COLS = ["tic", "vsx_name", "vsx_type", "vsx_period", "dist_arcsec"]
VSX_FLAG = "vsx_eclipsing"
_YOUNG = re.compile(r"^(TTS|CTTS|WTTS|YSO|IN|IS|UXOR|DIP|FUOR|EXOR|GTTS|IMTTS)")


def kind(vsx_type) -> str:
    """'eclipsing', 'young' or 'other' for a VSX type string. Types can be joined by + or |, and an uncertain
    one ends with ':'; one eclipsing part is enough."""
    if not isinstance(vsx_type, str):
        return "other"
    parts = [p.strip().rstrip(":").upper() for p in re.split(r"[+|]", vsx_type) if p.strip()]
    if any(re.match(r"^E(A|B|C|D|W|SD)?(/|$)", p) for p in parts):
        return "eclipsing"
    return "young" if any(_YOUNG.match(p) for p in parts) else "other"


def parse_tsv(text: str) -> pd.DataFrame:
    """VizieR's tab-separated answer -> name, type, period, ra, dec. No match gives an empty table; an answer that
    is not a VizieR table (error page) raises ValueError, so a broken server never looks like 'not variable'."""
    if not text.lstrip().startswith("#") or "VizieR" not in text or re.search(r"^#INFO\s+QUERY_STATUS=ERROR|^#\*\*\*", text, re.M):
        raise ValueError("not a VizieR table")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    cols = ["Name", "Type", "Period", "RAJ2000", "DEJ2000"]
    if len(lines) < 4:
        return pd.DataFrame(columns=cols)
    head = [h.strip() for h in lines[0].split("\t")]
    df = pd.DataFrame([dict(zip(head, (v.strip() for v in ln.split("\t")))) for ln in lines[3:]])[cols]
    for c in ("Period", "RAJ2000", "DEJ2000"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def query(ra: float, dec: float, radius_arcsec: float, timeout_s: float = 60) -> pd.DataFrame:
    q = urllib.parse.urlencode({"-source": "B/vsx/vsx", "-c": f"{ra:.6f} {dec:+.6f}", "-c.rs": f"{radius_arcsec:g}",
                                "-out": "Name,Type,Period,RAJ2000,DEJ2000", "-out.max": "200"})
    err = None
    for base in MIRRORS:
        try:
            with urllib.request.urlopen(f"{base}/viz-bin/asu-tsv?{q}", timeout=timeout_s) as r:
                return parse_tsv(r.read().decode("utf-8", "replace"))
        except (OSError, ValueError) as e:
            err = e
    raise ConnectionError(f"no VizieR mirror answered: {err}")


def separation_arcsec(ra, dec, ra0: float, dec0: float):
    """Small-angle distance on the sky."""
    dra = (np.asarray(ra, float) - ra0 + 180) % 360 - 180
    return 3600 * np.hypot(dra * np.cos(np.radians(dec0)), np.asarray(dec, float) - dec0)


def tic_positions(tics) -> dict[int, tuple[float, float]]:
    from astroquery.mast import Catalogs
    t = Catalogs.query_criteria(catalog="Tic", ID=[int(x) for x in tics])
    return {int(i): (float(r), float(d)) for i, r, d in zip(t["ID"], t["ra"], t["dec"])}


def lookup(tics, cache: Path, radius_arcsec: float = 63.0, positions=tic_positions, ask=query, pause_s: float = 0.3,
           log=print) -> pd.DataFrame:
    """VSX entries within radius_arcsec (3 TESS pixels) of each star, cached in a CSV (VSX_COLS). A star without any
    entry keeps one row with an empty name; a star whose query failed gets NO row and is asked again next time."""
    cache = Path(cache)
    have = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=VSX_COLS)
    tics = sorted({int(t) for t in tics})
    todo = sorted(set(tics) - set(have["tic"].astype(int)))
    pos = positions(todo) if todo else {}
    new = []
    for k, tic in enumerate(todo):
        if tic not in pos:
            log(f"TIC {tic}: no position")
            continue
        try:
            hit = ask(*pos[tic], radius_arcsec)
        except ConnectionError as e:
            log(f"TIC {tic}: {e}")
            continue
        new += [dict(tic=tic, vsx_name=n, vsx_type=ty, vsx_period=p, dist_arcsec=float(d)) for n, ty, p, d in
                zip(hit["Name"], hit["Type"], hit["Period"], separation_arcsec(hit["RAJ2000"], hit["DEJ2000"], *pos[tic]))]
        if not len(hit):
            new.append(dict(tic=tic, vsx_name="", vsx_type="", vsx_period=np.nan, dist_arcsec=np.nan))
        if (k + 1) % 25 == 0 or k + 1 == len(todo):
            log(f"{k + 1}/{len(todo)} stars asked")
        _time.sleep(pause_s)
    if new:
        have = pd.concat([x for x in (have, pd.DataFrame(new, columns=VSX_COLS)) if len(x)], ignore_index=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        have.to_csv(cache, index=False)
    return have[have["tic"].astype(int).isin(tics)]


def star_verdicts(entries: pd.DataFrame) -> pd.DataFrame:
    """One row per star: vsx_own_type / vsx_own_period (nearest entry within OWN_ARCSEC), vsx_own_kind, and
    vsx_eb_near_arcsec (nearest eclipsing entry that is not our star)."""
    rows = []
    for tic, g in entries.groupby("tic"):
        g = g[g["dist_arcsec"].notna()].sort_values("dist_arcsec")
        own, near = g[g["dist_arcsec"] <= OWN_ARCSEC], g[g["dist_arcsec"] > OWN_ARCSEC]
        kinds = [kind(t) for t in own["vsx_type"]]
        eb = near[[kind(t) == "eclipsing" for t in near["vsx_type"]]] if len(near) else near
        rows.append(dict(tic=int(tic), vsx_own_type="; ".join(str(t) for t in own["vsx_type"]),
                         vsx_own_period=own["vsx_period"].iloc[0] if len(own) else np.nan,
                         vsx_own_kind=next((k for k in ("eclipsing", "young", "other") if k in kinds), "none"),
                         vsx_eb_near_arcsec=eb["dist_arcsec"].iloc[0] if len(eb) else np.nan))
    return pd.DataFrame(rows, columns=["tic", "vsx_own_type", "vsx_own_period", "vsx_own_kind", "vsx_eb_near_arcsec"])
