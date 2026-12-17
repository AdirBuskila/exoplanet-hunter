# AI-assisted (Claude): does a network use the light curve far from the dip, and which clear dips does it miss? 17 Dec 2026.
"""Tools to look inside a trained detector without opening it:

shuffle_far   mixes up the order of all points farther than `half` from the dip. The same values stay in the window (same noise
              level, same outliers), only their order in time is lost: waves of the star and other dips disappear. If the network
              gets worse, it was using that order.
reverse_far   the control: the same seams, but the waves survive. If this costs as much, the loss was only surprise.
dip_features  what is special about one injected dip (slow noise, how much of the dip is left, gaps, distance to the edge), and
effects       a logistic regression that says which of these go together with being missed; errors by drawing the stars again.
"""
from __future__ import annotations

import numpy as np

from .baseline import box_search, default_durations


def shuffle_far(x, valid, centre: int, half: int | None, rng) -> np.ndarray:
    """Copy of x with the valid points outside [centre - half, centre + half] in random order. Missing points stay missing.
    half=None: unchanged."""
    out = np.array(x)
    if half is not None:
        i = np.arange(out.size)
        far = np.flatnonzero((np.abs(i - centre) > half) & (np.asarray(valid) > 0.5))
        out[far] = out[rng.permutation(far)]
    return out


def reverse_far(x, valid, centre: int, half: int) -> np.ndarray:
    """The control for shuffle_far: the same points move and the same seams appear at +-half, but each side is only read backwards,
    so the waves of the star survive (the networks know reversed light curves from their training)."""
    out = np.array(x)
    i = np.arange(out.size)
    for side in (i < centre - half, i > centre + half):
        far = np.flatnonzero(side & (np.asarray(valid) > 0.5))
        out[far] = out[far[::-1]]
    return out


def strongest_dip(x, cadence_days: float) -> int:
    """Centre (index) of the strongest box-shaped dip."""
    return int(box_search(np.asarray(x, float), default_durations(cadence_days))[1])


def dip_features(x, valid, mask, depth_sigma: float) -> dict:
    """x: window in noise sigmas with one injected dip on the points `mask`; depth_sigma: its true depth in noise sigmas.

    slow_noise  how much more the mean over one dip length scatters than for white noise (1 = white; Pont et al. 2006)
    depth_left  measured depth / true depth: below 1 the noise (or the detrending) filled the dip
    missing     share of the dip's points that are missing
    edge        points between the dip and the nearest end of the window"""
    x, ok, m = np.asarray(x, float), np.asarray(valid) > 0.5, np.asarray(mask) > 0.5
    inside = np.flatnonzero(m)
    n, lo, hi = inside.size, inside[0], inside[-1] + 1
    out = ok & ~m
    means = []
    for a, b in ((0, lo), (hi, x.size)):
        for s in range(a, b - n + 1, n):
            sel = out[s:s + n]
            if sel.mean() >= 0.5:
                means.append(x[s:s + n][sel].mean())
    slow = np.std(means) * np.sqrt(n) / np.std(x[out]) if len(means) >= 4 else np.nan
    near = out & (np.arange(x.size) >= lo - n) & (np.arange(x.size) < hi + n)
    seen = m & ok
    depth = x[near].mean() - x[seen].mean() if near.any() and seen.any() else np.nan
    return dict(slow_noise=float(slow), depth_left=float(depth / depth_sigma), missing=float(1 - ok[m].mean()),
                edge=int(min(lo, x.size - hi)))


def surviving_depth(cleaned_with, cleaned_without, put_in, mask) -> float:
    """Share of an injected dip that our own cleaning leaves. The same noise is cleaned with and without the planet, so the difference
    is the dip alone, without noise. put_in: the dip as it was injected (positive = darker)."""
    ok = (np.asarray(mask) > 0.5) & np.isfinite(cleaned_with) & np.isfinite(cleaned_without)
    if not ok.any():
        return float("nan")
    return float((np.asarray(cleaned_without)[ok] - np.asarray(cleaned_with)[ok]).mean() / np.asarray(put_in)[ok].mean())


def _logistic(X, y, w, iters: int = 30, ridge: float = 1e-3) -> np.ndarray:
    """Weighted logistic regression by Newton steps; y may be a share between 0 and 1. Returns [intercept, slopes]."""
    A = np.column_stack([np.ones(len(X)), X])
    c = np.zeros(A.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(A @ c, -30, 30)))
        step = np.linalg.solve((A * (w * p * (1 - p))[:, None]).T @ A + ridge * np.eye(A.shape[1]),
                               A.T @ (w * (y - p)) - ridge * c)
        c += step
        if np.abs(step).max() < 1e-8:
            break
    return c


def effects(X, found, tic, n_boot: int = 1000, seed: int = 0) -> list[tuple[float, float, float]]:
    """For every column of X (already standardized): change of the log-odds of being found per unit, with the 95% range when
    whole stars are drawn again."""
    X, y = np.asarray(X, float), np.asarray(found, float)
    stars, idx = np.unique(tic, return_inverse=True)
    rng = np.random.default_rng(seed)
    best = _logistic(X, y, np.ones(len(y)))[1:]
    draws = [_logistic(X, y, np.bincount(rng.integers(0, len(stars), len(stars)), minlength=len(stars))[idx].astype(float))[1:]
             for _ in range(n_boot)]
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return [(float(b), float(a), float(c)) for b, a, c in zip(best, lo, hi)]
