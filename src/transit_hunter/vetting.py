# AI-assisted (Claude): first vetting checks for single/duo-transit events (daily task, 8 Dec 2026).
"""Vetting = tests that try to show an event is NOT a planet transit around the target star.

Checks that need only the light curve and the star's TIC radius and mass (the rest - centroid shifts,
Gaia neighbours, EB catalogues, ExoFOP, TRICERATOPS - need other data and come later):

1. local_detrend      fit a quadratic to the data just outside the event and divide it out. This is a
                      second, independent detrend (the search used a 2-day running median), so a dip
                      that exists only because of the running median disappears here.
2. fit_trapezoid      depth, total duration and ingress time of a trapezoid fitted to the dip.
                      Planets give U/box shapes (short ingress); grazing eclipsing binaries give V shapes.
3. implied_radius     companion radius from depth and star radius. Above ~22 Earth radii (2 Jupiter radii)
                      no planet is that big: it is a star (eclipsing binary) or the light is diluted.
4. min_period_from_duration
                      Kepler's third law: for a star of known density, a central transit (b = 0, circular
                      orbit) of duration T needs a period of at least P = (pi * 4.2075 * T * rho^(1/3) / (1+k))^3.
                      Grazing transits are shorter, so this is a LOWER limit on the period. A long dip on a
                      small dense M dwarf can need a period of many years (very unlikely to be seen) and
                      points to a bigger blended star or a systematic.
5. step_and_asymmetry flux level before vs after the dip (a jump = instrument systematic, not a transit),
                      and first vs second half of the dip (flares and ramps are lopsided; transits are not).
6. depth_consistency  for stars with 2+ events (duo transits): equal depths are expected from one planet.
                      Very different depths point to an eclipsing binary (primary and secondary eclipses)
                      or two different objects.
Every check returns numbers; `flags_for` turns them into named flags with the thresholds below, so the
thresholds can be changed without recomputing anything.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .inject import A_RS_EARTH, R_EARTH_PER_RSUN
from .preprocess import robust_sigma


@dataclass
class VetThresholds:
    """Flag thresholds (Claude's starting values, to be reviewed by Adir)."""
    max_radius_earth: float = 22.0     # ~2 Jupiter radii: bigger is a star, not a planet
    max_min_period_d: float = 3650.0   # a central transit this long needs P > 10 years
    v_shape: float = 0.9               # ingress / half-duration above this = V-shaped (EB-like) ...
    v_shape_min_snr: float = 10.0      # ... only judged when the fit is this significant
    step_frac: float = 0.5             # |after - before| above this fraction of the depth ...
    asym_frac: float = 0.5             # |2nd half - 1st half| above this fraction of the depth ...
    min_sigma: float = 3.0             # ... and more than this many sigma
    depth_mismatch_sigma: float = 3.0  # duo: depths differ by more than this many sigma
    min_local_snr: float = 5.0         # the dip after the local detrend is weaker than this = "vanishes"


def local_detrend(time, flux, t_start: float, t_end: float, margin_d: float | None = None, order: int = 2):
    """Divide a polynomial fitted to the out-of-event points within `margin_d` of the event.

    margin_d defaults to max(2 x duration, 0.5 d). Returns (t, rel_flux, in_event mask) for that stretch,
    rel_flux = flux / fit - 1 (0 = no dip). NaN points are dropped. Raises ValueError with too little data.
    """
    time = np.asarray(time, float)
    flux = np.asarray(flux, float)
    dur = float(t_end - t_start)
    margin = max(2.0 * dur, 0.5) if margin_d is None else float(margin_d)
    sel = (time >= t_start - margin) & (time <= t_end + margin) & np.isfinite(flux)
    t, f = time[sel], flux[sel]
    inside = (t >= t_start) & (t <= t_end)
    out = ~inside
    if out.sum() < order + 5 or inside.sum() < 2:
        raise ValueError("too few points around the event for a local detrend")
    tc = 0.5 * (t_start + t_end)
    coef = np.polyfit(t[out] - tc, f[out], order)
    model = np.polyval(coef, t - tc)
    return t, f / model - 1.0, inside


def trapezoid(t, t0: float, depth: float, dur: float, ingress: float):
    """Trapezoid dip (0 outside): total duration `dur`, linear ingress/egress of length `ingress`."""
    ingress = float(np.clip(ingress, 1e-6, dur / 2))
    x = np.abs(np.asarray(t, float) - t0)
    half = dur / 2
    y = np.where(x <= half - ingress, -depth, 0.0)
    ramp = (x > half - ingress) & (x < half)
    return np.where(ramp, -depth * (half - x) / ingress, y)


def fit_trapezoid(t, rel, t0_guess: float, dur_guess: float, depth_guess: float):
    """Least-squares trapezoid fit. Returns dict(t0, depth, dur, ingress, shape, ok); shape = ingress /
    (dur / 2): ~0.1-0.3 for planets, -> 1 for a V (grazing eclipse)."""
    from scipy.optimize import least_squares

    t = np.asarray(t, float)
    rel = np.asarray(rel, float)
    d0 = max(float(depth_guess), 1e-5)
    T0 = max(float(dur_guess), 0.02)
    x0 = [t0_guess, d0, T0, 0.15 * T0]
    lo = [t0_guess - T0, 0.0, 0.01, 1e-4]
    hi = [t0_guess + T0, 1.0, 3.0 * T0, 1.5 * T0]
    x0 = np.clip(x0, lo, hi)

    def resid(p):
        return trapezoid(t, p[0], p[1], p[2], min(p[3], p[2] / 2)) - rel

    try:
        r = least_squares(resid, x0, bounds=(lo, hi))
    except Exception:
        return dict(t0=np.nan, depth=np.nan, dur=np.nan, ingress=np.nan, shape=np.nan, ok=False)
    t0, depth, dur, ing = r.x
    ing = min(ing, dur / 2)
    return dict(t0=float(t0), depth=float(depth), dur=float(dur), ingress=float(ing),
                shape=float(ing / (dur / 2)), ok=bool(r.success))


def implied_radius_earth(depth: float, r_star_sun: float) -> float:
    """Companion radius (Earth radii) from depth ~ (Rp/Rs)^2. Ignores limb darkening and dilution, so it
    is a slight underestimate for a planet; diluted (blended) signals are larger still."""
    if not (np.isfinite(depth) and np.isfinite(r_star_sun)) or depth <= 0 or r_star_sun <= 0:
        return float("nan")
    return float(np.sqrt(depth) * r_star_sun / R_EARTH_PER_RSUN)


def min_period_from_duration(dur_days: float, rho_star: float, k: float = 0.0) -> float:
    """Shortest period (days) for which a transit of total duration dur_days fits a star of density rho_star
    (solar units): central transit, circular orbit, a/Rs = 4.2075 P^(2/3) rho^(1/3), T = P (1+k) / (pi a/Rs).
    Earth-Sun check: T = 0.54 d -> P ~ 365 d."""
    if not (np.isfinite(dur_days) and np.isfinite(rho_star)) or dur_days <= 0 or rho_star <= 0:
        return float("nan")
    return float((np.pi * A_RS_EARTH * dur_days * rho_star ** (1.0 / 3.0) / (1.0 + k)) ** 3)


def step_and_asymmetry(t, rel, t_start: float, t_end: float, sigma: float, beta: float = 1.0):
    """Level change across the dip and lopsidedness inside it, in flux units and in sigma.

    step = median(after) - median(before), using one duration of data on each side;
    asym = mean(2nd half of the dip) - mean(1st half). Errors are white-noise errors times the red-noise
    factor beta (correlated noise makes averages over hours scatter more than sigma / sqrt(n))."""
    t = np.asarray(t, float)
    rel = np.asarray(rel, float)
    dur = t_end - t_start
    pre = rel[(t >= t_start - dur) & (t < t_start)]
    post = rel[(t > t_end) & (t <= t_end + dur)]
    mid = 0.5 * (t_start + t_end)
    a = rel[(t >= t_start) & (t < mid)]
    b = rel[(t >= mid) & (t <= t_end)]
    out = dict(step=np.nan, step_sigma=np.nan, asym=np.nan, asym_sigma=np.nan)
    if len(pre) >= 2 and len(post) >= 2:
        out["step"] = float(np.median(post) - np.median(pre))
        err = beta * sigma * np.sqrt(1.0 / len(pre) + 1.0 / len(post)) * 1.2533   # error of a median
        out["step_sigma"] = float(abs(out["step"]) / err) if err > 0 else np.nan
    if len(a) >= 1 and len(b) >= 1:
        out["asym"] = float(b.mean() - a.mean())
        err = beta * sigma * np.sqrt(1.0 / len(a) + 1.0 / len(b))
        out["asym_sigma"] = float(abs(out["asym"]) / err) if err > 0 else np.nan
    return out


def red_noise_beta(time, flux, t_start: float, t_end: float, n: int, detrend_points: int = 288,
                   exclude_d: float = 0.5) -> float:
    """Red-noise factor beta (Pont, Zucker & Queloz 2006): the scatter of means of n consecutive points,
    divided by the white-noise expectation sigma / sqrt(n). 1 for white noise; M dwarfs with spots and
    instrument drifts give 1.2-2 over hours. Measured on the whole light curve (running-median detrended,
    the event +-exclude_d left out), so a long transit cannot inflate it. Never below 1."""
    from .preprocess import detrend

    flux = np.asarray(flux, float)
    if n < 2 or flux.size < 4 * n:
        return 1.0
    rel = detrend(flux, detrend_points)
    time = np.asarray(time, float)
    rel = np.where((time > t_start - exclude_d) & (time < t_end + exclude_d), np.nan, rel)
    sigma = robust_sigma(rel[np.isfinite(rel)])
    m = rel.size // n
    means = rel[: m * n].reshape(m, n)
    ok = np.isfinite(means).all(axis=1)
    if ok.sum() < 5 or not sigma > 0:
        return 1.0
    return float(max(1.0, robust_sigma(means[ok].mean(axis=1)) / (sigma / np.sqrt(n))))


def depth_consistency(d1: float, e1: float, d2: float, e2: float) -> float:
    """|d1 - d2| in units of the combined error (sigma). NaN if an error is missing."""
    err = np.hypot(e1, e2)
    if not np.isfinite(err) or err <= 0:
        return float("nan")
    return float(abs(d1 - d2) / err)


def vet_event(time, flux, t_start: float, t_end: float, r_star: float = np.nan, m_star: float = np.nan) -> dict:
    """All single-event checks on one event. time/flux: the binned light curve (NOT detrended; flux ~ 1).
    Returns a flat dict of numbers (see the module docstring); missing pieces are NaN."""
    from .inject import star_density

    row = dict(local_depth=np.nan, local_depth_err=np.nan, local_snr=np.nan, fit_t0=np.nan, fit_depth=np.nan,
               fit_dur_h=np.nan, fit_shape=np.nan, fit_ok=False, radius_earth=np.nan, rho_star=np.nan,
               min_period_d=np.nan, beta=np.nan, step=np.nan, step_sigma=np.nan, asym=np.nan, asym_sigma=np.nan,
               vet_error="")
    try:
        t, rel, inside = local_detrend(time, flux, t_start, t_end)
    except ValueError as e:
        row["vet_error"] = str(e)
        return row
    sigma = robust_sigma(rel[~inside])
    n_in = int(inside.sum())
    row["local_depth"] = float(-rel[inside].mean())
    row["local_depth_err"] = float(sigma / np.sqrt(n_in)) if sigma > 0 else np.nan
    row["local_snr"] = row["local_depth"] / row["local_depth_err"] if sigma > 0 else np.nan
    fit = fit_trapezoid(t, rel, 0.5 * (t_start + t_end), t_end - t_start, row["local_depth"])
    row.update(fit_t0=fit["t0"], fit_depth=fit["depth"], fit_dur_h=fit["dur"] * 24, fit_shape=fit["shape"],
               fit_ok=fit["ok"])
    depth = fit["depth"] if fit["ok"] and np.isfinite(fit["depth"]) else row["local_depth"]
    dur = fit["dur"] if fit["ok"] and np.isfinite(fit["dur"]) else (t_end - t_start)
    row["radius_earth"] = implied_radius_earth(depth, r_star)
    rho = star_density(m_star, r_star)
    row["rho_star"] = rho
    k = np.sqrt(depth) if np.isfinite(depth) and depth > 0 else 0.0
    row["min_period_d"] = min_period_from_duration(dur, rho, k)
    beta = red_noise_beta(time, flux, t_start, t_end, max(2, n_in // 2))
    row["beta"] = beta
    row.update(step_and_asymmetry(t, rel, t_start, t_end, sigma, beta))
    return row


def flags_for(row: dict, th: VetThresholds = VetThresholds()) -> list[str]:
    """Named reasons to doubt an event (empty list = passed every check that could be run)."""
    f = []
    if row.get("vet_error"):
        return ["not_vettable"]
    depth = row["fit_depth"] if row.get("fit_ok") and np.isfinite(row.get("fit_depth", np.nan)) \
        else row["local_depth"]
    if not (np.isfinite(row["local_snr"]) and row["local_snr"] >= th.min_local_snr):
        f.append("vanishes_local_detrend")
    if np.isfinite(row["radius_earth"]) and row["radius_earth"] > th.max_radius_earth:
        f.append("too_big_for_planet")
    if np.isfinite(row["min_period_d"]) and row["min_period_d"] > th.max_min_period_d:
        f.append("too_long_for_star")
    if row.get("fit_ok") and np.isfinite(row["fit_shape"]) and row["fit_shape"] > th.v_shape \
            and np.isfinite(row["local_snr"]) and row["local_snr"] >= th.v_shape_min_snr:
        f.append("v_shaped")
    if np.isfinite(depth) and depth > 0:
        if np.isfinite(row["step"]) and abs(row["step"]) > th.step_frac * depth and row["step_sigma"] > th.min_sigma:
            f.append("flux_step")
        if np.isfinite(row["asym"]) and abs(row["asym"]) > th.asym_frac * depth and row["asym_sigma"] > th.min_sigma:
            f.append("asymmetric")
    return f


def duo_depth_flags(events, th: VetThresholds = VetThresholds()):
    """For each star with 2+ vetted events: the largest depth difference (sigma) between any two of its
    events, and a `depth_mismatch` flag. events needs tic, local_depth, local_depth_err. Returns a Series
    (index aligned with events) of the max sigma (NaN for single-event stars)."""
    import pandas as pd

    out = pd.Series(np.nan, index=events.index)
    for _, g in events.groupby("tic"):
        if len(g) < 2:
            continue
        d = g["local_depth"].to_numpy(float)
        e = g["local_depth_err"].to_numpy(float)
        for i, idx in enumerate(g.index):
            s = [depth_consistency(d[i], e[i], d[j], e[j]) for j in range(len(g)) if j != i]
            s = [x for x in s if np.isfinite(x)]
            out[idx] = max(s) if s else np.nan
    return out
