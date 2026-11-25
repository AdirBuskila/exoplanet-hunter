# AI-assisted (Claude): cleaning, binning, detrending and normalization of light curves.
"""Turn a raw TESS light curve into something a network can read.

Order of operations for one training window (see dataset.py):
    raw flux -> (optional) inject synthetic transit -> detrend -> normalize to unit noise.
Injection happens BEFORE detrending on purpose, so the model sees transits distorted
by the detrending in the same way real transits are.
"""
import numpy as np
from scipy.ndimage import median_filter


def robust_sigma(x: np.ndarray) -> float:
    """Noise estimate that ignores outliers and transits: 1.4826 x median absolute deviation."""
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def clean(time, flux, quality=None, clip_sigma: float = 5.0):
    """Drop non-finite and flagged points, and clip UPWARD outliers only (never dips)."""
    time = np.asarray(time, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    ok = np.isfinite(time) & np.isfinite(flux)
    if quality is not None:
        ok &= np.asarray(quality) == 0
    time, flux = time[ok], flux[ok]
    if flux.size == 0:
        return time, flux
    flux = flux / np.nanmedian(flux)
    sig = robust_sigma(flux)
    if np.isfinite(sig) and sig > 0:
        keep = flux < 1.0 + clip_sigma * sig
        time, flux = time[keep], flux[keep]
    return time, flux


def bin_to_grid(time, flux, cadence_days: float):
    """Average onto a uniform time grid. Empty bins become NaN, so gaps stay visible."""
    if time.size == 0:
        return time, flux
    idx = np.floor((time - time[0]) / cadence_days + 1e-9).astype(np.int64)
    n = int(idx[-1]) + 1
    sums = np.bincount(idx, weights=flux, minlength=n)
    counts = np.bincount(idx, minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        binned = np.where(counts > 0, sums / counts, np.nan)
    grid = time[0] + (np.arange(n) + 0.5) * cadence_days
    return grid, binned


def fill_small_gaps(flux: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly interpolate runs of NaN no longer than max_gap points. Longer gaps stay NaN."""
    flux = flux.copy()
    isnan = ~np.isfinite(flux)
    if not isnan.any() or isnan.all():
        return flux
    edges = np.diff(np.concatenate(([0], isnan.view(np.int8), [0])))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    good = np.where(~isnan)[0]
    for s, e in zip(starts, ends):
        if e - s <= max_gap and s > 0 and e < flux.size:
            flux[s:e] = np.interp(np.arange(s, e), good, flux[good])
    return flux


def detrend(flux: np.ndarray, window_points: int) -> np.ndarray:
    """Remove slow stellar and instrumental trends with a running median.

    Returns relative flux centred on 0 (a transit is a negative dip).
    NaNs are bridged for the filter and restored afterwards.
    """
    window_points = int(window_points) | 1  # force odd
    isnan = ~np.isfinite(flux)
    work = flux.copy()
    if isnan.any():
        good = np.where(~isnan)[0]
        if good.size == 0:
            return np.full_like(flux, np.nan)
        work[isnan] = np.interp(np.where(isnan)[0], good, flux[good])
    trend = median_filter(work, size=window_points, mode="nearest")
    out = work / trend - 1.0
    out[isnan] = np.nan
    return out


def normalize(rel_flux: np.ndarray):
    """Scale to unit noise. Returns (normalized flux with NaN -> 0, sigma used)."""
    sig = robust_sigma(rel_flux)
    if not np.isfinite(sig) or sig <= 0:
        sig = 1.0
    out = rel_flux / sig
    return np.nan_to_num(out, nan=0.0), sig
