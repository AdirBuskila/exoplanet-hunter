# AI-assisted (Claude): is this star a "dipper"? Daily task, 15 Dec 2026.
"""Some young stars still have a disc of dust. Clumps of it pass in front of the star and dim it by 5-60%, for hours to days,
at irregular times. In one month such a star can show a single clean dip that looks like a giant planet. In another year
the same star gives itself away. On 15 Dec two of our three best candidates fell that way, found by eye in the
full-frame light curves of other sectors; this module turns that look into numbers.

Per sector, on the light curve averaged to one point per hour, without the first and last half day around each data gap
(scattered light and pointing settle there), after dividing out a straight line:
  amp   how far the star fades: (median - 2nd percentile) of the brightness
  up    how far it brightens:   (98th percentile - median)
  asym  the flux asymmetry M of Cody et al. (2014): (median - mean of the faintest and brightest 10%) / scatter.
        Spots on a rotating star go up and down alike: M near 0. A star that only loses light has M > 0.25.
A sector looks like a dipper when amp is large, M > 0.25 and the fading clearly beats the brightening.

An eclipsing binary with long deep eclipses can pass too; that is no loss, it is not a planet either. A single planet
transit cannot: a few hours in a month are below the 2nd percentile. A giant planet with a SHORT period around a small star could:
its deep transits fill more than 2% of the month. That is why min_amp was raised (see below).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DipperThresholds:
    min_amp: float = 0.05       # the star fades by at least this much for 2% of the time (~10 h of a sector)
    # First value 0.03, raised on 15 Dec after the control on 52 stars with confirmed planets: 4 were flagged at 0.03
    # (their fadings were 3.2-3.8%), 0 at 0.05.
    min_asym: float = 0.25      # Cody et al. 2014, their limit between symmetric and dipping stars
    min_down_up: float = 2.0    # fading / brightening


def hourly(time, flux, edge_d: float = 0.5, gap_d: float = 0.5, bin_d: float = 1 / 24):
    """One value per hour, with edge_d days cut off on both sides of every gap longer than gap_d."""
    time, flux = np.asarray(time, float), np.asarray(flux, float)
    ok = np.isfinite(time) & np.isfinite(flux)
    time, flux = time[ok], flux[ok]
    if time.size < 2:
        return np.empty(0), np.empty(0)
    cut = np.flatnonzero(np.diff(time) > gap_d)
    starts, ends = time[np.r_[0, cut + 1]], time[np.r_[cut, len(time) - 1]]
    k = np.searchsorted(starts, time, side="right") - 1
    keep = (time - starts[k] >= edge_d) & (ends[k] - time >= edge_d)
    time, flux = time[keep], flux[keep]
    if time.size == 0:
        return time, flux
    i = np.floor((time - time[0]) / bin_d).astype(int)
    _, j = np.unique(i, return_inverse=True)
    n = np.bincount(j)
    return np.bincount(j, weights=time) / n, np.bincount(j, weights=flux) / n


def sector_stats(time, flux) -> dict:
    """amp, up, asym (see the module text) and the hours used; NaN with fewer than 100 hours."""
    t, f = hourly(time, flux)
    out = dict(hours=len(f), amp=np.nan, up=np.nan, asym=np.nan)
    if len(f) < 100 or not np.median(f) > 0:
        return out
    line = np.polyval(np.polyfit(t - t.mean(), f, 1), t - t.mean())
    f = f / line if (line > 0).all() else f
    f = f / np.median(f)
    lo, lo10, hi10, hi = np.percentile(f, [2, 10, 90, 98])
    tails = np.r_[f[f <= lo10], f[f >= hi10]]
    s = f.std()
    return dict(out, amp=float(1 - lo), up=float(hi - 1), asym=float((1 - tails.mean()) / s) if s > 0 else 0.0)


def is_dipper(stats: dict, th: DipperThresholds = DipperThresholds()) -> bool:
    return bool(stats["amp"] >= th.min_amp and stats["asym"] > th.min_asym
                and stats["amp"] >= th.min_down_up * stats["up"])
