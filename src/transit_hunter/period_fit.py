# AI-assisted (Claude), 21 Dec 2026: proper period fit of a dip that comes back, over all sectors of the star.
"""repeats.py asks "does this dip come back?" around one known dip. Here the light curves are searched without using that dip:
BLS (box least squares: fold the data at every trial period and look for a box-shaped dip) over all sectors together, compared with noise
that keeps everything but the timing. Then the numbers a sceptic asks for: the depth of every single transit, odd against even transits (two
different depths = two stars eclipsing each other at twice the period), and a second dip at another phase."""
from __future__ import annotations

import numpy as np

from .preprocess import detrend, robust_sigma


def near_edge(time, flux, edge_d: float, gap_d: float = 0.3) -> np.ndarray:
    """True for points closer than edge_d to the start, the end or a gap longer than gap_d. (AI-assisted (Claude), 23 Dec 2026: stray light and
    the detrending leave false dips there, up to 10 times deeper than a planet; the box search then locks on them.)"""
    time = np.asarray(time, float)
    seen = time[np.isfinite(flux)]
    if edge_d <= 0 or not len(seen):
        return np.zeros(len(time), bool)
    g = np.flatnonzero(np.diff(seen) > gap_d)
    edges = np.concatenate([seen[[0, -1]], seen[g], seen[g + 1]])
    return np.abs(time[:, None] - edges[None]).min(axis=1) < edge_d


def without(time, flux, stretches) -> np.ndarray:
    """A copy of flux with NaN inside the given (start, end) stretches of time. AI-assisted (Claude), 23 Dec 2026."""
    time, out = np.asarray(time, float), np.array(flux, float)
    for start, end in stretches:
        out[(time >= start) & (time <= end)] = np.nan
    return out


def join(segments, detrend_points: int = 288, edge_d: float = 0.0):
    """(time, relative flux, noise of one point) of all segments [(time, flux), ...], each detrended and with its own noise level.
    edge_d: leave out points closer than this many days to an edge or a long gap."""
    t, f, e = [], [], []
    for time, flux in segments:
        rel = detrend(np.asarray(flux, float), detrend_points)
        rel = np.where(near_edge(time, flux, edge_d), np.nan, rel)
        ok = np.isfinite(rel)
        t.append(np.asarray(time, float)[ok]); f.append(rel[ok]); e.append(np.full(ok.sum(), robust_sigma(rel)))
    i = np.argsort(np.concatenate(t))
    return np.concatenate(t)[i], np.concatenate(f)[i], np.concatenate(e)[i]


def frequency_periods(p_min: float, p_max: float, dur_d: float, baseline_d: float) -> np.ndarray:
    """Trial periods, evenly spaced in log period: the last transit moves by at most a quarter of the duration between neighbours.
    Until 23 Dec 2026 the steps were a factor P (in days) too wide: an 18-day signal over six years fell between two trial periods."""
    n = int(np.ceil(np.log(p_max / p_min) / (0.25 * dur_d / baseline_d))) + 1
    return p_min * np.exp(np.linspace(0.0, np.log(p_max / p_min), n))


def bls(t, f, e, periods, durations) -> dict:
    from astropy.timeseries import BoxLeastSquares
    r = BoxLeastSquares(t, f, e).power(periods, np.atleast_1d(durations), objective="snr", oversample=5)
    i = int(np.nanargmax(r.power))
    return dict(period=float(r.period[i]), t0=float(r.transit_time[i]), duration=float(r.duration[i]), depth=float(r.depth[i]), snr=float(r.power[i]))


def shifted(segments, rng):
    """Same light curves, each sector moved by its own random time: every dip and all noise stay, only a common period is lost."""
    return [(np.asarray(t, float) + rng.uniform(-30, 30), f) for t, f in segments]


def box_at(t, f, e, centre: float, dur: float) -> tuple[float, float, int]:
    """(depth, error, points) in a box, measured against the light 1-3 durations to its sides (at least 3 points in and 6 beside)."""
    d = np.abs(t - centre)
    a, b = d < dur / 2, (d > dur) & (d < 3 * dur)
    if a.sum() < 3 or b.sum() < 6:
        return np.nan, np.nan, int(a.sum())
    return float(f[b].mean() - f[a].mean()), float(np.sqrt((e[a] ** 2).sum() / a.sum() ** 2 + (e[b] ** 2).sum() / b.sum() ** 2)), int(a.sum())


def each_transit(t, f, e, period: float, t0: float, dur: float, phase: float = 0.0) -> list[dict]:
    """Depth of every single transit with data. phase 0.5 = half an orbit later."""
    out = []
    for n in range(int(np.floor((t[0] - t0) / period)) - 1, int(np.ceil((t[-1] - t0) / period)) + 1):
        c = t0 + (n + phase) * period
        d, err, k = box_at(t, f, e, c, dur)
        if np.isfinite(d):
            out.append(dict(n=n, t=c, depth=d, error=err, points=k))
    return out


def mean_depth(rows) -> tuple[float, float]:
    if not rows:
        return np.nan, np.nan
    w = np.array([1 / r["error"] ** 2 for r in rows])
    return float((w * [r["depth"] for r in rows]).sum() / w.sum()), float(w.sum() ** -0.5)


def refine(t, f, e, period: float, t0: float, dur: float, n: int = 41) -> dict:
    """Finer period, mid-time and length around a BLS result: the box with the best stacked signal-to-noise ratio, three rounds."""
    t0 = t0 + round((np.median(t) - t0) / period) * period        # middle of the data: period and mid-time hardly depend on each other there
    dp, dt = dur * period / (t[-1] - t[0]), dur / 2
    for _ in range(3):
        best = (-np.inf,)
        for w in dur * np.array([0.8, 0.9, 1.0, 1.1, 1.25]):
            for p in period + np.linspace(-dp, dp, n):
                for c in t0 + np.linspace(-dt, dt, 21):
                    x = np.abs((t - c + p / 2) % p - p / 2) < w / 2
                    s = -(f[x] / e[x] ** 2).sum() / np.sqrt((1 / e[x] ** 2).sum()) if x.any() else -np.inf
                    if s > best[0]:
                        best = (s, p, c, w)
        _, period, t0, dur = best
        dp, dt = dp / 5, dt / 5
    return dict(period=float(period), t0=float(t0), duration=float(dur), snr=float(best[0]))


def report(t, f, e, fit: dict) -> dict:
    """Everything about the folded dip: single transits, odd / even, half an orbit later, strongest other dip in the folded light curve."""
    P, t0, T = fit["period"], fit["t0"], fit["duration"]
    rows = each_transit(t, f, e, P, t0, T)
    odd, even = mean_depth([r for r in rows if r["n"] % 2]), mean_depth([r for r in rows if r["n"] % 2 == 0])
    second = []
    for ph in np.arange(1.5 * T / P, 1 - 1.5 * T / P, T / P / 2):
        d, err = mean_depth(each_transit(t, f, e, P, t0, T, ph))
        if np.isfinite(d):
            second.append((d / err, ph, d, err))
    z = np.array([s[0] for s in second])
    top = max(second, default=(np.nan,) * 4)
    chi2 = sum(((r["depth"] - mean_depth(rows)[0]) / r["error"]) ** 2 for r in rows)
    return dict(transits=rows, depth=mean_depth(rows), odd=odd, even=even, odd_even_sigma=abs(odd[0] - even[0]) / np.hypot(odd[1], even[1]),
                chi2=float(chi2), half=mean_depth(each_transit(t, f, e, P, t0, T, 0.5)),
                other=dict(phase=top[1], depth=top[2], error=top[3], sigma=top[0]), phase_scatter=float(np.std(z)) if len(z) else float("nan"))


def size_grid(t, f, e, fit: dict, rho: float, rho_err: float = 0.2, cadence_d: float = 10 / 1440, inflate: float = 1.0,
              ks=np.exp(np.linspace(np.log(0.015), np.log(1.0), 63)), n_b: int = 41, n_rho: int = 7) -> dict:
    """Size of the object when the period is KNOWN: the star's density (in solar units, log error rho_err) then fixes how long a central
    transit lasts, so the length of the dip says how far from the middle it crosses (b), and b decides how deep a given size looks.
    Weights over a grid of k = Rp/Rs, b (0 to 1 + k, even) and density, circular orbit, even in log k
    (grid from 0.015 since 23 Dec 21:30; it began at 0.05 before, too high for planets under ~2.3 Earth radii at a 0.41-Rsun star). Use data of one exposure length only.
    inflate: factor on the errors (red noise). Returns k, b, weight (flat arrays) and chi2 of the best model with its number of points."""
    import batman
    P, T = fit["period"], fit["duration"]
    x = (t - fit["t0"] + P / 2) % P - P / 2
    w = cadence_d / 2                                          # fold into 5-minute bins
    use = np.abs(x) < 4 * T
    i = np.floor(x[use] / w).astype(int); i -= i.min()
    iv = np.bincount(i, e[use] ** -2)
    ok = iv > 0
    y, c = np.bincount(i, f[use] * e[use] ** -2)[ok] / iv[ok], np.bincount(i, x[use] * e[use] ** -2)[ok] / iv[ok]
    iv = iv[ok] / inflate ** 2
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a, p.inc, p.ecc, p.w, p.limb_dark, p.u = 0.0, P, 0.1, 20.0, 90.0, 0.0, 90.0, "quadratic", [0.3, 0.3]
    m = batman.TransitModel(p, c, supersample_factor=7, exp_time=cadence_d)
    out = []
    for z in np.linspace(-2, 2, n_rho):
        p.a = 4.2083 * (rho * np.exp(z * rho_err)) ** (1 / 3) * P ** (2 / 3)     # Kepler's third law: a / R*
        for k in ks:
            for b in np.linspace(0, 1 + k, n_b):
                p.rp, p.inc = float(k), float(np.degrees(np.arccos(b / p.a)))
                r = y - (m.light_curve(p) - 1)
                r = r - (iv * r).sum() / iv.sum()                # free zero level
                out.append((k, b, z, (iv * r * r).sum(), -0.5 * z * z + np.log(1 + k)))
    k, b, z, chi2, prior = np.array(out).T
    lw = -0.5 * (chi2 - chi2.min()) + prior
    wt = np.exp(lw - lw.max())
    return dict(k=k, b=b, weight=wt / wt.sum(), chi2=float(chi2.min()), n=len(y), best=(float(k[chi2.argmin()]), float(b[chi2.argmin()])))
