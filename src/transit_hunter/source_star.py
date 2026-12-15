# AI-assisted (Claude): which catalogued star made the dip? Daily task, 15 Dec 2026.
"""The centroid test (centroid.py) says whether the missing light sits on our star. With an error bar of ~0.2 pixel
(4 arcsec) and crowded fields, "on our star" can still mean "on our star OR on the one 15 arcsec away". This module
names the stars:

  1. The place of the missing light, in pixels (centroid_test), is turned into a place on the sky with the pixel file's
     own sky map (WCS, read from the last 60 kB of the file at MAST, so no new 45 MB download).
  2. If the same dip was seen several times, the places are averaged (each weighted by its error). That makes dips
     usable that are too faint one by one. The 0.15 pixel floor of the method does not shrink by averaging.
  3. Every Gaia DR3 star nearby, moved by its proper motion to the date of the dip, is compared with that place:
       src_z       distance / error bar
       src_need    the eclipse depth it would need to make our dip (as in neighbours.py): more than 1 is impossible
     A star with src_z <= 3 and src_need <= 1 is a POSSIBLE source.

Result per star: is our star possible, how many others are, and which fits best. It also reports whether a nearby star is
in Gaia's catalogue of eclipsing binaries, with its period.

The duration adds a hint: a small dense star is crossed quickly, so a long dip on it needs a long period. The list gives
each star's shortest possible period (`p_min_d`). If the dip repeats faster than that, it belongs to a bigger star. P_min
grows as duration cubed, so a factor 2-3 is within the errors (and eccentric orbits can break it).

Limits: stars closer together than ~3 error bars (about 12 arcsec) cannot be told apart; "best" is then only a hint. Gaia's
radii and surface gravities are estimates and are missing for many faint stars.
"""
from __future__ import annotations

import time as _time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .centroid import PIXEL_ARCSEC, CentroidThresholds, centroid_test
from .vetting import min_period_from_duration

GAIA_EPOCH = 2016.0
GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap"
LOGG_SUN = 4.438
# Three small queries: one joined query took over a minute per star, these take a few seconds.
GAIA_CONE = """SELECT g.source_id, g.ra, g.dec, g.pmra, g.pmdec, g.parallax, g.phot_g_mean_mag AS gmag, g.bp_rp, g.ruwe
 FROM gaiadr3.gaia_source AS g
 WHERE 1 = CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {r:.6f}))"""
GAIA_STARS = """SELECT source_id, radius_gspphot AS radius, logg_gspphot AS logg, teff_gspphot AS teff
 FROM gaiadr3.astrophysical_parameters WHERE source_id IN ({ids})"""
GAIA_EB = "SELECT source_id, frequency AS eb_freq FROM gaiadr3.vari_eclipsing_binary WHERE source_id IN ({ids})"


# ---------------------------------------------------------------------------------------------- network + cache
def fetch_wcs_header(url: str, out: Path, tail: int = 60000) -> Path | None:
    """Save the header of the file's aperture image (it holds the sky map) as text; None if that fails."""
    out = Path(out)
    if out.exists():
        return out
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib", "Range": f"bytes=-{tail}"})
    for k in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:      # the server ignored the range: do not read 45 MB by accident
                    return None
                text = aperture_header_text(r.read())
            if text is None:
                return None
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="ascii")
            return out
        except OSError:
            _time.sleep(3 * (k + 1))
    return None


def aperture_header_text(tail: bytes) -> str | None:
    """The 80-character header cards of the APERTURE extension, from the last bytes of a target pixel file."""
    i = tail.rfind(b"XTENSION= 'IMAGE")
    if i < 0:
        return None
    cards = []
    for j in range(i, len(tail) - 79, 80):
        card = tail[j:j + 80].decode("ascii", "replace")
        if card.startswith("END") and not card[3:].strip():
            text = "\n".join(cards)
            return text if "CRVAL1" in text else None
        cards.append(card)
    return None


def load_wcs(path: Path):
    from astropy.io import fits
    from astropy.wcs import WCS
    return WCS(fits.Header.fromstring(Path(path).read_text(encoding="ascii"), sep="\n"))


def _lower(table) -> pd.DataFrame:
    df = table.to_pandas()
    df.columns = [c.lower() for c in df.columns]
    return df


def query_gaia(tap, ra: float, dec: float, radius_arcsec: float) -> pd.DataFrame:
    """The Gaia DR3 stars of one field with their estimated radius / log g and, if any, eclipsing-binary frequency."""
    df = _lower(tap.launch_job(GAIA_CONE.format(ra=ra, dec=dec, r=radius_arcsec / 3600)).get_results())
    if not len(df):
        return df.assign(radius=[], logg=[], teff=[], eb_freq=[])
    ids = ",".join(str(int(i)) for i in df["source_id"])
    for q in (GAIA_STARS, GAIA_EB):
        df = df.merge(_lower(tap.launch_job(q.format(ids=ids)).get_results()), on="source_id", how="left")
    return df


def fetch_gaia(positions: dict, cache: Path, radius_arcsec: float = 126.0, workers: int = 4, log=print) -> pd.DataFrame:
    """Gaia DR3 stars within radius_arcsec of each {tic: (ra, dec)}; cached CSV (one row per star and tic)."""
    from concurrent.futures import ThreadPoolExecutor

    from astroquery.utils.tap.core import TapPlus
    cache = Path(cache)
    have = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["tic"])
    todo = [int(t) for t in positions if int(t) not in set(have["tic"])]

    def one(tic):
        for k in range(3):
            try:
                return tic, query_gaia(TapPlus(url=GAIA_TAP), *positions[tic], radius_arcsec)
            except Exception as e:   # the archive is sometimes busy; a star that fails is asked again next time
                log(f"  Gaia, TIC {tic}: {type(e).__name__}, retry {k + 1}")
                _time.sleep(5 * (k + 1))
        return tic, None

    with ThreadPoolExecutor(workers) as ex:
        for tic, df in ex.map(one, todo):
            if df is None or not len(df):
                continue
            df.insert(0, "tic", tic)
            have = pd.concat([have, df], ignore_index=True) if len(have) else df
            cache.parent.mkdir(parents=True, exist_ok=True)
            have.to_csv(cache, index=False)   # save as we go
    return have[have["tic"].isin([int(t) for t in positions])].reset_index(drop=True)


# ---------------------------------------------------------------------------------------------- pure functions
def gaia_tmag(gmag, bp_rp):
    """TESS magnitude from Gaia G and colour (Stassun et al. 2019, eq. 1); without a colour T = G - 0.43."""
    g, c = np.asarray(gmag, float), np.asarray(bp_rp, float)
    t = g - 0.00522555 * c ** 3 + 0.0891337 * c ** 2 - 0.633923 * c + 0.0324473
    return np.where(np.isfinite(c), t, g - 0.430)


def star_offsets(gaia: pd.DataFrame, ra0: float, dec0: float, year: float) -> tuple[np.ndarray, np.ndarray]:
    """(east, north) of every Gaia star from (ra0, dec0) in arcsec, at `year` (decimal), proper motion applied."""
    dt = year - GAIA_EPOCH
    pmra, pmdec = (gaia[c].fillna(0.0).to_numpy(float) for c in ("pmra", "pmdec"))
    east = (gaia["ra"].to_numpy(float) - ra0) * np.cos(np.deg2rad(dec0)) * 3600 + pmra * dt / 1000
    return east, (gaia["dec"].to_numpy(float) - dec0) * 3600 + pmdec * dt / 1000


def pixel_to_sky_offset(wcs, xy, ra0: float, dec0: float) -> tuple[float, float]:
    """(east, north) in arcsec of the stamp position xy (column, row; 0-based) from (ra0, dec0)."""
    ra, dec = wcs.all_pix2world(float(xy[0]), float(xy[1]), 0)
    return float((ra - ra0) * np.cos(np.deg2rad(dec0)) * 3600), float((dec - dec0) * 3600)


def combine_positions(east, north, sigma, floor: float) -> tuple[float, float, float]:
    """Weighted mean place of several measurements. sigma includes the method's floor; only the noise part averages
    down, the floor is added back once."""
    e, n, s = (np.asarray(v, float) for v in (east, north, sigma))
    stat2 = np.maximum(s ** 2 - floor ** 2, (0.2 * floor) ** 2)
    w = 1 / stat2
    return float((w * e).sum() / w.sum()), float((w * n).sum() / w.sum()), float(np.sqrt(1 / w.sum() + floor ** 2))


def measure_dip(time, flux, t_start, t_end, target_xy, wcs, ra0, dec0, min_snr: float = 3.5) -> dict | None:
    """Sky place (arcsec east / north of ra0, dec0) of one dip's missing light, or None if it is below min_snr."""
    th = CentroidThresholds(min_snr=min_snr)
    r = centroid_test(time, flux, t_start, t_end, target_xy, th=th)
    if not np.isfinite(r["cen_offset_pix"]):
        return None
    east, north = pixel_to_sky_offset(wcs, (target_xy[0] + r["cen_dx"], target_xy[1] + r["cen_dy"]), ra0, dec0)
    return dict(east=east, north=north, sigma=r["cen_sigma_pix"] * PIXEL_ARCSEC, snr=r["cen_snr"])


def star_min_period(dur_d: float, radius, logg) -> np.ndarray:
    """Shortest period (days) at which a transit can last dur_d days on stars of these radii (Rsun) and log g (circular
    orbit, central transit; vetting.min_period_from_duration). NaN where Gaia has no radius or log g."""
    r, g = np.atleast_1d(np.asarray(radius, float)), np.atleast_1d(np.asarray(logg, float))
    return np.array([min_period_from_duration(dur_d, 10 ** (gi - LOGG_SUN) / ri) if ri > 0 else np.nan
                     for ri, gi in zip(r, g)])


def rank_sources(gaia: pd.DataFrame, place: tuple[float, float, float], depth: float, target_tmag: float, ra0: float,
                 dec0: float, year: float, max_z: float = 3.0) -> pd.DataFrame:
    """One row per Gaia star, closest to the missing light first. is_target = the star at our star's position (the
    brightest within 3 arcsec whose magnitude agrees within 1.5 mag)."""
    e, n = star_offsets(gaia, ra0, dec0, year)
    tmag = gaia_tmag(gaia["gmag"], gaia["bp_rp"])
    out = pd.DataFrame(dict(source_id=gaia["source_id"].to_numpy(), tmag=tmag, east=e, north=n,
                            target_dist=np.hypot(e, n),
                            src_z=np.hypot(e - place[0], n - place[1]) / place[2],
                            src_need=depth / 10 ** (-0.4 * (tmag - target_tmag)),
                            radius=gaia["radius"].to_numpy(float), logg=gaia["logg"].to_numpy(float),
                            eb_period=1 / gaia["eb_freq"].to_numpy(float)))
    out["is_target"] = False
    mine = out[(out["target_dist"] <= 3.0) & ((out["tmag"] - target_tmag).abs() <= 1.5)]
    if len(mine):
        out.loc[mine["tmag"].idxmin(), "is_target"] = True
    out["possible"] = (out["src_z"] <= max_z) & (out["src_need"] <= 1.0)
    return out.sort_values("src_z").reset_index(drop=True)


def verdict(ranked: pd.DataFrame) -> dict:
    """Short summary of rank_sources. src_status: target_only (only our star fits), target_or_other, other (our star does
    not fit but another does), none (no star fits), no_target (our star was not found in Gaia)."""
    t = ranked[ranked["is_target"]]
    p = ranked[ranked["possible"]]
    others = p[~p["is_target"]]
    if not len(t):
        status = "no_target"
    elif bool(t["possible"].iloc[0]):
        status = "target_or_other" if len(others) else "target_only"
    else:
        status = "other" if len(others) else "none"
    best = others.iloc[0] if len(others) else None
    return dict(src_status=status, src_target_z=float(t["src_z"].iloc[0]) if len(t) else np.nan,
                src_n_others=int(len(others)), src_eb_possible=bool(p["eb_period"].notna().any()),
                src_best_other_z=float(best["src_z"]) if best is not None else np.nan,
                src_best_other_need=float(best["src_need"]) if best is not None else np.nan,
                src_best_other_dist=float(best["target_dist"]) if best is not None else np.nan)
