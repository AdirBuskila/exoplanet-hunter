# AI-assisted (Claude), 15 Dec 2026: does a "single" dip come back somewhere else in the same star's data?
"""The detector judges each dip on its own. If the dip is a real planet (or eclipsing star) and TESS was looking at other
transits, the same dip must be there too: same depth, same duration, equally spaced. Noise does not repeat.

For an event (mid-time t0, duration T, depth D) and every period P on a fine grid:
  - take the box-averaged depth d_i (box of length T) at every time t0 + nP with data, in all sectors, WITHOUT the event
    itself (n = 0), so the event cannot vote for itself;
  - score = sum_i (D * d_i - D^2 / 2) / s_i^2, the log-likelihood ratio of "a dip of depth D at each of these times"
    against "nothing there". A matching dip adds D^2 / 2s^2, an empty transit time subtracts the same.
    s_i is the scatter of the box averages themselves over that light curve, so slow (red) noise is included.
The best score over all periods is compared with the same search started from random times of the same light curves
(same D and T): p_value = share of random starts that score at least as high. That counts the many periods tried.

A repeat does not make it a planet (eclipsing binaries repeat too); it makes it a real astrophysical or instrumental
signal with a period, which the other checks and follow-up can test.
"""
from __future__ import annotations

import numpy as np

from .preprocess import detrend, robust_sigma


def box_depths(time, rel, dur_d: float, min_frac: float = 0.5):
    """Mean depth in a box of dur_d centred on every time step (NaN where fewer than min_frac of the points exist)
    and the robust scatter of those means."""
    time, rel = np.asarray(time, float), np.asarray(rel, float)
    cad = float(np.median(np.diff(time)))
    w = max(1, int(round(dur_d / cad)))
    ok = np.isfinite(rel)
    k = np.ones(w)
    n = np.convolve(ok.astype(float), k, "same")
    s = np.convolve(np.where(ok, rel, 0.0), k, "same")
    d = np.where(n >= min_frac * w, -s / np.maximum(n, 1), np.nan)
    return d, robust_sigma(d)


def period_grid(p_min: float, p_max: float, dur_d: float, baseline_d: float) -> np.ndarray:
    """Periods whose predicted times drift by at most a quarter of the duration between neighbours over the baseline."""
    f_step = 0.25 * dur_d / (baseline_d * p_max) if p_max <= p_min else 0.25 * dur_d / baseline_d
    n = int(np.ceil(np.log(p_max / p_min) / f_step)) + 1
    return p_min * np.exp(np.linspace(0.0, np.log(p_max / p_min), n))


def _scores(segs, t0: float, depth: float, periods: np.ndarray, dur_d: float) -> tuple[np.ndarray, np.ndarray]:
    """(score, number of other transit times with data) per period."""
    out, cnt = np.zeros(len(periods)), np.zeros(len(periods), int)
    for t_first, cad, gain in segs:
        m = len(gain)
        lo, hi = np.ceil((t_first - t0) / periods), np.floor((t_first + (m - 1) * cad - t0) / periods)
        n_max = int(max(0, (hi - lo).max() + 1)) if len(periods) else 0
        for j in range(n_max):
            n = lo + j
            t = t0 + n * periods
            i = np.rint((t - t_first) / cad).astype(int)
            use = (n <= hi) & (np.abs(n * periods) > dur_d) & (i >= 0) & (i < m)
            g = gain[np.clip(i, 0, m - 1)]
            use &= np.isfinite(g)
            out[use] += g[use]
            cnt[use] += 1
    return out, cnt


def find_repeats(light_curves, t0: float, dur_d: float, depth: float, p_min: float = 1.0, n_random: int = 200,
                 seed: int = 0, detrend_points: int = 288) -> dict:
    """light_curves: list of (time, flux) of one star, binned, not detrended, evenly spaced. Returns best period, score,
    number of other transit times with data and how many show the dip (> 3 sigma and > half the depth), p_value."""
    segs, raw = [], []
    for time, flux in light_curves:
        rel = detrend(np.asarray(flux, float), detrend_points)
        d, s = box_depths(time, rel, dur_d)
        if not (np.isfinite(s) and s > 0):
            continue
        cad = float(np.median(np.diff(time)))
        segs.append((float(time[0]), cad, (depth * d - 0.5 * depth ** 2) / s ** 2))
        raw.append((d, s))
    nothing = dict(rep_period=np.nan, rep_score=0.0, rep_n_tested=0, rep_n_seen=0, rep_p=1.0)
    if not segs or not (np.isfinite(depth) and depth > 0):
        return nothing
    start = min(a for a, _, _ in segs)
    end = max(a + (len(g) - 1) * c for a, c, g in segs)
    p_max = max(end - t0, t0 - start, 2 * p_min)
    periods = period_grid(p_min, p_max, dur_d, end - start)
    score, cnt = _scores(segs, t0, depth, periods, dur_d)
    b = int(np.argmax(score))
    if score[b] <= 0:
        return nothing
    p, best = float(periods[b]), float(score[b])
    seen = 0
    for (a, c, g), (d, s) in zip(segs, raw):
        for n in range(int(np.ceil((a - t0) / p)), int(np.floor((a + (len(g) - 1) * c - t0) / p)) + 1):
            i = int(round((t0 + n * p - a) / c))
            if abs(n * p) > dur_d and 0 <= i < len(d) and np.isfinite(d[i]):
                seen += bool(d[i] > 3 * s and d[i] > 0.5 * depth)
    # random starts: any time with data, away from the best solution's own dips
    rng = np.random.default_rng(seed)
    times = np.concatenate([a + c * np.flatnonzero(np.isfinite(g)) for a, c, g in segs])
    phase = np.abs((times - t0 + p / 2) % p - p / 2)
    times = times[phase > 1.5 * dur_d]
    if not len(times):
        return nothing
    null = np.array([_scores(segs, t, depth, periods, dur_d)[0].max() for t in rng.choice(times, n_random)])
    return dict(rep_period=p, rep_score=best, rep_n_tested=int(cnt[b]), rep_n_seen=seen,
                rep_p=float((1 + (null >= best).sum()) / (n_random + 1)))
