# AI-assisted (Claude): centroid test on TESS pixel data (difference images), daily task 14 Dec 2026.
"""Does the dip come from OUR star, or from another star in the same pixels?

A TESS pixel is 21 arcsec wide, so the light curve of one star also holds light of its neighbours. If a faint
neighbour is an eclipsing binary, our star's light curve shows a small "planet-like" dip. The light curve alone
cannot tell (9 Dec: the light-curve checks catch only half of the known eclipsing-binary dips).

The pixel data can. For every 2-minute star TESS also sends a small movie (the "target pixel file", about 11 x 11
pixels, one image per 2 minutes). The test:

  1. average the images just BEFORE and just AFTER the dip           -> out-of-transit image
  2. average the images DURING the dip                               -> in-transit image
  3. subtract: out - in                                              -> difference image

The difference image shows only the light that went missing during the dip, so its bright spot sits on the star
that dimmed. We measure where that spot is (its "centroid" = brightness-weighted mean position) and compare it
with where our star is: its catalogue position (sky coordinates, moved by its proper motion to the date of the
sector, then converted to pixels with the file's own sky map).

How sure is the position? We build many "control" difference images the same way at other times of the same
sector, where nothing happened. They hold only noise (and the star's slow variability). Adding each of them to
the real difference image and measuring the spot again shows how far noise alone moves it; that scatter is the
error bar. The same control images tell how strong the spot is (cen_snr).

Verdict (`cen_status`; thresholds in CentroidThresholds, set by Claude from the known planets in our sample,
14 Dec, to review):
  no_data     no pixel data, or the dip has no data on one side
  weak        the spot is too faint to locate (cen_snr below the limit) or its place is uncertain by more than a pixel
  on_target   the spot is on our star (within the error)
  off_target  the spot is clearly somewhere else: the dip belongs to another star

Limits: a neighbour closer than one pixel (21 arcsec) is not told apart from our star; the test needs a dip that is
visible in single pixels, so shallow dips of faint stars end as "weak".
"""
from __future__ import annotations

import http.client
import os
import re
import shutil
import time as _time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .download import save_npz_atomic

PIXEL_ARCSEC = 21.0
TP_SCRIPT_URL = "https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{sector}_tp.sh"
_TP_NAME_RE = re.compile(r"(https://\S+?(tess\d+-s(\d{4})-(\d{16})-\d{4}-s_tp\.fits))")


@dataclass
class CentroidThresholds:
    min_snr: float = 5.0          # the difference-image spot must be this many sigma to be located at all
    min_offset_sigma: float = 3.0  # off target = offset larger than this many error bars ...
    min_offset_pix: float = 1.0    # ... AND at least one whole TESS pixel (21 arcsec)
    max_sigma_pix: float = 1.0     # 15 Dec: a place known to worse than a pixel answers nothing -> "weak"
    sys_floor_pix: float = 0.15    # added to every error bar: what the 3x3 centroid itself is good for
    # Calibration, 14 Dec (results/centroid_known_2026-12-14.md): 220 transits of confirmed planets on 32 stars
    # have a scatter of 0.17 pixel per axis with no mean shift; even at spot SNR > 15, 5% are beyond 0.29
    # pixel (the centroid of a 3x3 box is pulled towards the box centre), and the noise-only error bar put 30%
    # of them beyond 3 sigma. The largest planet offset is 1.01 pixel (2.4 sigma), the largest beyond 3 sigma
    # 0.74. With these values no known planet is called off target.


# ----------------------------------------------------------------------------------------------------------
# Pixel data: download and storage
# ----------------------------------------------------------------------------------------------------------
def parse_tp_script(text: str) -> dict[tuple[int, int], str]:
    """{(tic, sector): url} from a MAST tesscurl_sector_N_tp.sh script (target pixel files)."""
    return {(int(m.group(4)), int(m.group(3))): m.group(1) for m in _TP_NAME_RE.finditer(text)}


# AI-assisted (Claude), 26 Dec 2026: the archive cut one download off and answered "503" to the next; one bad answer stopped the whole vetting.
def _read_url(url: str, tries: int = 10, wait_s: float = 60, sleep=_time.sleep) -> bytes:
    """The whole answer of a URL; a cut-off or refused download is tried again (about 10 minutes in all)."""
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except (OSError, http.client.HTTPException) as e:   # HTTPError and URLError are OSErrors, IncompleteRead is an HTTPException
            if k == tries - 1 or getattr(e, "code", None) == 404:
                raise
            print(f"  {url.rsplit('/', 1)[-1]}: {type(e).__name__}, retry {k + 1}", flush=True)
            sleep(wait_s)


def sector_tp_urls(sector: int, cache_dir: Path) -> dict[tuple[int, int], str]:
    """All 2-minute target-pixel-file URLs of one sector (the script is cached in cache_dir)."""
    cache = Path(cache_dir) / f"tesscurl_sector_{int(sector)}_tp.sh"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(_read_url(TP_SCRIPT_URL.format(sector=int(sector))))
    return parse_tp_script(cache.read_text())


def tpf_path(tic: int, sector: int, out_dir: Path) -> Path:
    return Path(out_dir) / f"TIC{int(tic)}_S{int(sector):03d}_tpf.npz"


def read_tpf(fits_path: Path) -> dict:
    """The parts of a SPOC target pixel file that the centroid test needs.

    time (BTJD), flux (n, ny, nx; background-subtracted, e-/s), target_xy = (column, row) of the star inside the
    stamp, 0-based, from the file's sky coordinates (WCS) with the star's proper motion applied from 2000.0 to
    the time of the sector (nearby M dwarfs move up to an arcsecond per year, a full pixel in 20 years; NaN if
    the header lacks what is needed), aperture = the pixels SPOC summed for the light curve.
    Images with a bad-quality flag or no finite pixel are dropped.
    """
    from astropy.io import fits
    from astropy.wcs import WCS

    with fits.open(fits_path, memmap=False) as hdul:
        d, h0 = hdul[1].data, hdul[0].header
        time = np.asarray(d["TIME"], dtype=np.float64)
        flux = np.asarray(d["FLUX"], dtype=np.float32)
        quality = np.asarray(d["QUALITY"])
        aper = (np.asarray(hdul[2].data) & 2) > 0
        target_xy = np.array([np.nan, np.nan])
        try:
            ra, dec = float(h0["RA_OBJ"]), float(h0["DEC_OBJ"])
            pmra, pmdec = h0.get("PMRA"), h0.get("PMDEC")   # mas / yr
            if pmra is not None and pmdec is not None and np.isfinite(time).any():
                years = (np.nanmedian(time) + 2457000.0 - 2451545.0) / 365.25
                dec_new = dec + float(pmdec) * years / 3.6e6
                ra += float(pmra) * years / 3.6e6 / max(np.cos(np.deg2rad(dec)), 1e-6)
                dec = dec_new
            x, y = WCS(hdul[2].header).all_world2pix(ra, dec, 0)
            target_xy = np.array([float(x), float(y)])
        except Exception:
            pass
    ok = np.isfinite(time) & (quality == 0) & np.isfinite(flux).any(axis=(1, 2))
    return dict(time=time[ok], flux=flux[ok], target_xy=target_xy, aperture=aper)


def download_tpf(url: str, tic: int, sector: int, out_dir: Path, raw_dir: Path, tries: int = 3) -> Path | None:
    """Download one target pixel file (~45 MB), keep what read_tpf returns as a compact .npz (~5 MB) and delete
    the FITS. Returns the .npz path, or None when the download or the file fails."""
    out = tpf_path(tic, sector, out_dir)
    if out.exists():
        return out
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(raw_dir).mkdir(parents=True, exist_ok=True)
    fits_file = Path(raw_dir) / url.rsplit("/", 1)[-1].split(":")[-1].split("/")[-1]
    tmp = fits_file.with_name(fits_file.name + ".part")
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as fh:
                shutil.copyfileobj(r, fh)
            os.replace(tmp, fits_file)
            break
        except Exception:
            if k == tries - 1:
                tmp.unlink(missing_ok=True)
                return None
            _time.sleep(5 * (k + 1))
    try:
        d = read_tpf(fits_file)
        if d["time"].size < 100:
            return None
        save_npz_atomic(out, time=d["time"], flux=d["flux"], target_xy=d["target_xy"], aperture=d["aperture"],
                        tic=int(tic), sector=int(sector))
        return out
    except Exception:
        return None
    finally:
        try:
            fits_file.unlink(missing_ok=True)
        except OSError:
            pass


# ----------------------------------------------------------------------------------------------------------
# The test itself (pure numpy; no downloads)
# ----------------------------------------------------------------------------------------------------------
def difference_image(time, flux, t_start: float, t_end: float, gap_frac: float = 0.25, min_frac: float = 0.5,
                     side: str | None = None):
    """(diff, out_image, n_in, n_out): diff = mean image outside the dip - mean image inside it.

    "Outside" = one dip-length before and one after, each separated from the dip by gap_frac of its length (so
    the ingress and egress, where the star is half dimmed, are in neither group). Both sides are needed: with
    one side only, any slow drift of the star would look like missing light. Returns None when the dip or one
    side has fewer than min_frac of the images it should have.
    17 Dec: side = "before" or "after" uses only that side (for a dip next to a gap; good enough for the sky, not for a moving star).
    """
    time = np.asarray(time)
    dur = t_end - t_start
    if not (np.isfinite(dur) and dur > 0) or time.size < 3:
        return None
    cad = float(np.median(np.diff(time)))
    need = max(1, int(min_frac * dur / cad))
    gap = gap_frac * dur
    inside = (time >= t_start) & (time <= t_end)
    before = (time >= t_start - gap - dur) & (time < t_start - gap)
    after = (time > t_end + gap) & (time <= t_end + gap + dur)
    if inside.sum() < need or (side != "after" and before.sum() < need) or (side != "before" and after.sum() < need):
        return None
    if side is not None:
        one = before if side == "before" else after
        out = np.nanmean(flux[one], axis=0)
        return out - np.nanmean(flux[inside], axis=0), out, int(inside.sum()), int(one.sum())
    # the two sides get equal weight, so a straight-line drift across the dip cancels exactly
    out = 0.5 * (np.nanmean(flux[before], axis=0) + np.nanmean(flux[after], axis=0))
    diff = out - np.nanmean(flux[inside], axis=0)
    return diff, out, int(inside.sum()), int(before.sum() + after.sum())


def peak_pixel(image, near=None, radius: int = 1) -> tuple[int, int]:
    """(column, row) of the brightest pixel; with `near` = (x, y), only pixels within `radius` of it."""
    img = np.where(np.isfinite(image), image, -np.inf)
    if near is not None and np.all(np.isfinite(near)):
        ny, nx = img.shape
        cx = int(np.clip(round(float(near[0])), 0, nx - 1))
        cy = int(np.clip(round(float(near[1])), 0, ny - 1))
        y0, y1, x0, x1 = max(cy - radius, 0), min(cy + radius + 1, ny), max(cx - radius, 0), min(cx + radius + 1, nx)
        sub = img[y0:y1, x0:x1]
        iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
        return x0 + int(ix), y0 + int(iy)
    iy, ix = np.unravel_index(int(np.argmax(img)), img.shape)
    return int(ix), int(iy)


def box_sum(image, xy: tuple[int, int], half: int = 1) -> float:
    x, y = xy
    ny, nx = image.shape
    return float(np.nansum(image[max(y - half, 0):min(y + half + 1, ny), max(x - half, 0):min(x + half + 1, nx)]))


def centroid_xy(image, xy: tuple[int, int], half: int = 1) -> tuple[float, float]:
    """Brightness-weighted mean position in the (2*half+1)^2 box around pixel xy; negative pixels count as 0.
    (NaN, NaN) when the box holds no positive light."""
    x, y = xy
    ny, nx = image.shape
    ys, xs = np.mgrid[max(y - half, 0):min(y + half + 1, ny), max(x - half, 0):min(x + half + 1, nx)]
    w = np.nan_to_num(image[ys, xs], nan=0.0).clip(min=0.0)
    s = w.sum()
    if s <= 0:
        return float("nan"), float("nan")
    return float((w * xs).sum() / s), float((w * ys).sum() / s)


def box_sums(image) -> np.ndarray:
    """The 3x3 box sum around every pixel (edge boxes are cut off; NaN counts as 0). Works on one image or a stack."""
    a = np.nan_to_num(np.asarray(image, dtype=float), nan=0.0)
    p = np.pad(a, [(0, 0)] * (a.ndim - 2) + [(1, 1), (1, 1)])
    ny, nx = a.shape[-2:]
    return sum(p[..., 1 + dy:1 + dy + ny, 1 + dx:1 + dx + nx] for dy in (-1, 0, 1) for dx in (-1, 0, 1))


def box_snr_map(diff, controls) -> np.ndarray:
    """AI-assisted (Claude), 15 Dec: for every pixel, the missing light in its 3x3 box divided by the robust scatter of
    the same box in the control images. A pixel of a bright or variable star is noisy at all times, so its big
    difference counts for little here; the spot of a real dip stands out even when it is fainter."""
    c = box_sums(controls)
    noise = 1.4826 * np.median(np.abs(c - np.median(c, axis=0)), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(noise > 0, box_sums(diff) / noise, np.nan)


def find_spot(diff, controls) -> tuple[int, int]:
    """(column, row) of the dip's spot: the place with the highest box SNR, then the brightest difference pixel
    within one pixel of it (the box SNR map is smooth, so its own peak can be one pixel off)."""
    return peak_pixel(diff, near=peak_pixel(box_snr_map(diff, controls)), radius=1)


def control_images(time, flux, t_start: float, t_end: float, n: int = 40, seed: int = 0, keep_out: float = 2.0,
                   side: str | None = None):
    """Difference images at up to n other times of the sector (same dip length), at least keep_out dip-lengths
    away from the real dip. They show what noise and the star's own variability put into a difference image."""
    time = np.asarray(time)
    dur = t_end - t_start
    span = 1.25 * dur   # the room a difference image needs on each side of the dip's start/end
    lo, hi = time[0] + span, time[-1] - span - dur
    if not hi > lo:
        return np.empty((0,) + flux.shape[1:], dtype=np.float32)
    rng = np.random.default_rng(seed)
    out = []
    for s in rng.uniform(lo, hi, size=6 * n):
        if abs((s + dur / 2) - (t_start + dur / 2)) < (keep_out + 1.0) * dur + span:
            continue
        d = difference_image(time, flux, s, s + dur, side=side)
        if d is not None and np.isfinite(d[0]).all():
            out.append(d[0])
            if len(out) == n:
                break
    return np.array(out, dtype=np.float32).reshape((len(out),) + flux.shape[1:])


def _robust_std(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return float("nan")
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def centroid_test(time, flux, t_start: float, t_end: float, target_xy=None, n_control: int = 40, seed: int = 0,
                  th: CentroidThresholds = CentroidThresholds()) -> dict:
    """The centroid test for one dip. time: (n,), flux: (n, ny, nx) images, target_xy: (column, row) of our star
    (from read_tpf; None or NaN = take the brightest star of the out-of-transit image).

    Returns cen_status (see the module docstring) and the numbers behind it:
      cen_snr           strength of the difference-image spot (its 3x3 sum / the same sum in the control images)
      cen_dx, cen_dy    spot position - star position, in pixels (column, row)
      cen_offset_pix, cen_offset_arcsec, cen_sigma_pix (error bar), cen_offset_sigma (= offset / error bar)
      cen_n_control     control images used
      cen_other_spot_pix  only when the dip is on target but a STRONGER spot sits elsewhere in the stamp:
                        that spot's distance from our star in pixels (something else happened at the same time)
    """
    nan = float("nan")
    res = dict(cen_status="no_data", cen_snr=nan, cen_dx=nan, cen_dy=nan, cen_offset_pix=nan,
               cen_offset_arcsec=nan, cen_sigma_pix=nan, cen_offset_sigma=nan, cen_n_control=0,
               cen_other_spot_pix=nan)
    time, flux = np.asarray(time), np.asarray(flux)
    d = difference_image(time, flux, t_start, t_end) if flux.ndim == 3 else None
    if d is None:
        return res
    diff, out, _, _ = d
    ctrl = control_images(time, flux, t_start, t_end, n_control, seed)
    res["cen_n_control"] = int(len(ctrl))
    if len(ctrl) < 10:
        return res

    # where is our star? at its catalogue position (read_tpf: sky coordinates + proper motion -> pixel).
    # NOT the brightest pixel nearby: our faint M dwarfs often sit on the wing of a brighter neighbour, and on
    # 14 Dec that reference called 14 of 220 confirmed-planet transits "off target" although their spot was
    # exactly on the catalogue position. Without a catalogue position: the brightest out-of-transit pixel.
    if target_xy is not None and np.all(np.isfinite(target_xy)):
        sx, sy = float(target_xy[0]), float(target_xy[1])
    else:
        sx, sy = centroid_xy(out, peak_pixel(out))
    # where did light go missing? the most SIGNIFICANT spot, anywhere in the stamp. Until 15 Dec this was the
    # brightest pixel of the difference image: a varying bright star at the stamp edge often won with a spot of
    # ~1 sigma, and a clear spot near our star was then reported as "weak" (found by eye on search 2's sheets).
    spot_pix = find_spot(diff, ctrl)
    noise = _robust_std([box_sum(c, spot_pix) for c in ctrl])
    res["cen_snr"] = box_sum(diff, spot_pix) / noise if noise > 0 else nan
    if not (np.isfinite(res["cen_snr"]) and res["cen_snr"] >= th.min_snr and np.isfinite(sx)):
        res["cen_status"] = "weak"
        return res

    cx, cy = centroid_xy(diff, spot_pix)
    # error bar: the same measurement with each control (noise) image added to the real difference image
    trial = []
    for c in ctrl:
        img = diff + c
        trial.append(centroid_xy(img, peak_pixel(img, near=spot_pix, radius=1)))
    trial = np.array(trial, dtype=float)
    sigma = float(np.hypot(_robust_std(trial[:, 0]), _robust_std(trial[:, 1])))
    sigma = float(np.hypot(sigma, th.sys_floor_pix))   # noise + the method's own floor
    if not sigma <= th.max_sigma_pix:
        # AI-assisted (Claude), 15 Dec: something strong changed but it has no place (an asteroid crossing the stamp,
        # scattered light over all pixels). Its huge error bar made any offset look like "on target".
        res.update(cen_status="weak", cen_sigma_pix=sigma)
        return res
    off = float(np.hypot(cx - sx, cy - sy))
    res.update(cen_dx=cx - sx, cen_dy=cy - sy, cen_offset_pix=off, cen_offset_arcsec=off * PIXEL_ARCSEC,
               cen_sigma_pix=sigma, cen_offset_sigma=off / sigma)
    res["cen_status"] = ("off_target" if off / sigma > th.min_offset_sigma and off > th.min_offset_pix
                         else "on_target")
    if res["cen_status"] == "off_target":
        # Safeguard (14 Dec, after the dry run on search 1): the strongest spot of the image can be something
        # else that happened at the same time (a bright star at the stamp edge that moved or varied), while our
        # star dimmed too. If our star's own pixel is a separate peak of the difference image (brighter than its
        # 8 neighbours) and strong enough by itself, the dip is on target and the other spot is only reported.
        # A neighbour 1-2 pixels away does not pass this: its light falls off smoothly across our star's pixel,
        # it makes no peak there.
        tx, ty = peak_pixel(diff, near=(sx, sy), radius=1)
        ny, nx = diff.shape
        box = diff[max(ty - 1, 0):min(ty + 2, ny), max(tx - 1, 0):min(tx + 2, nx)]
        own_noise = _robust_std([box_sum(c, (tx, ty)) for c in ctrl])
        own_snr = box_sum(diff, (tx, ty)) / own_noise if own_noise > 0 else nan
        ox, oy = centroid_xy(diff, (tx, ty))
        if (diff[ty, tx] >= np.nanmax(box) and np.isfinite(own_snr) and own_snr >= th.min_snr
                and np.hypot(ox - sx, oy - sy) <= th.min_offset_pix):
            res.update(cen_status="on_target", cen_other_spot_pix=off, cen_snr=float(own_snr),
                       cen_dx=ox - sx, cen_dy=oy - sy, cen_offset_pix=float(np.hypot(ox - sx, oy - sy)),
                       cen_offset_arcsec=float(np.hypot(ox - sx, oy - sy)) * PIXEL_ARCSEC,
                       cen_offset_sigma=float(np.hypot(ox - sx, oy - sy)) / sigma)
    return res
