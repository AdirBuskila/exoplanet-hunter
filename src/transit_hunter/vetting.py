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
6. secondary_dip      (AI-assisted (Claude), 13 Dec) the strongest OTHER dip of the same duration anywhere in
                      the light curve. An eclipsing binary shows two eclipses of different depth (primary and
                      secondary); a single planet transit has no second dip, and a second transit of the same
                      planet has the same depth. So a significant second dip of a DIFFERENT depth is flagged.
7. depth_consistency  for stars with 2+ events (duo transits): equal depths are expected from one planet.
                      Very different depths point to an eclipsing binary (primary and secondary eclipses)
                      or two different objects.
8. duo_aliases        (AI-assisted (Claude), 13 Dec) two dips of one planet a time G apart allow the periods
                      P = G/n (n = 1, 2, ...). Each P predicts more transits; where TESS was looking at such a
                      time and saw no dip, that period is ruled out. Returns how many periods survive. If none
                      does, the two dips cannot be one planet on a circular, strictly periodic orbit.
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
    # AI-assisted (Claude), 13 Dec: a second dip elsewhere at least this significant (red-noise errors) ...
    secondary_min_snr: float = 10.0     # 7 flagged 7.5% of injected planets (noise peaks), 10: 0.9% (13 Dec)
    secondary_depth_sigma: float = 3.0  # ... whose depth differs from the event's by more than this = EB-like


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


def secondary_dip(time, flux, t_start: float, t_end: float, beta: float = 1.0, detrend_points: int = 288,
                  min_cover: float = 0.7) -> dict:
    """AI-assisted (Claude), 13 Dec: the strongest other dip of the event's length in the whole light curve.

    Detrends with the same running median as red_noise_beta, hides the event (+- one event length), slides a
    box of the event's length (in points) over the rest and keeps the deepest box mean with at least
    min_cover of its points present. Error = beta * sigma / sqrt(n) (red noise included).
    Also measures the event itself the same way (sec_event_depth, before hiding it), so the two depths are
    compared with one method (the local quadratic detrend gives systematically different depths).
    Returns sec_depth, sec_depth_err, sec_snr, sec_t (box centre), sec_event_depth, sec_vs_event_sigma;
    NaN when the light curve is too short."""
    from .preprocess import detrend

    out = dict(sec_depth=np.nan, sec_depth_err=np.nan, sec_snr=np.nan, sec_t=np.nan, sec_event_depth=np.nan,
               sec_vs_event_sigma=np.nan)
    time = np.asarray(time, float)
    flux = np.asarray(flux, float)
    cad = float(np.nanmedian(np.diff(time))) if time.size > 1 else np.nan
    if not cad > 0:
        return out
    n = max(2, int(round((t_end - t_start) / cad)))
    if flux.size < 4 * n:
        return out
    rel = detrend(flux, detrend_points)
    span = t_end - t_start
    ev = (time >= t_start) & (time <= t_end) & np.isfinite(rel)
    ev_depth = float(-rel[ev].mean()) if ev.sum() >= 2 else np.nan
    rel = np.where((time > t_start - span) & (time < t_end + span), np.nan, rel)
    ok = np.isfinite(rel)
    sigma = robust_sigma(rel[ok]) if ok.sum() > n else np.nan
    if not sigma > 0:
        return out
    kernel = np.ones(n)
    sums = np.convolve(np.where(ok, rel, 0.0), kernel, mode="valid")
    counts = np.convolve(ok.astype(float), kernel, mode="valid")
    good = counts >= min_cover * n
    if not good.any():
        return out
    means = np.where(good, sums / np.maximum(counts, 1), np.inf)
    i = int(np.argmin(means))
    err = max(1.0, beta) * sigma / np.sqrt(counts[i])
    depth = float(-means[i])
    ev_err = max(1.0, beta) * sigma / np.sqrt(max(1, int(ev.sum())))
    out.update(sec_depth=depth, sec_depth_err=float(err), sec_snr=float(depth / err),
               sec_t=float(time[i] + 0.5 * (n - 1) * cad), sec_event_depth=ev_depth,
               sec_vs_event_sigma=depth_consistency(ev_depth, ev_err, depth, err))
    return out


def duo_aliases(segments, t1: float, t2: float, dur: float, depth: float, depth_err: float, beta: float = 1.0,
                min_period: float = 1.0, max_n: int = 500, min_cover: float = 0.7, sigma_cut: float = 3.0,
                detrend_points: int = 288, max_depth_frac: float = 0.5, timing_err_d: float = 10 / 1440) -> dict:
    """AI-assisted (Claude), 13 Dec: which periods P = (t2 - t1) / n survive the data in between and around.

    segments: list of (time, flux) light curves of the star (every sector we have, binned, flux ~ 1).
    t1 < t2: mid-times of the two dips; dur: dip length (days); depth/depth_err: the dips' depth and error,
    replaced by the two dips measured on this function's own detrend when both lie in the segments.
    A period is ruled out when the predicted extra transit times that the data cover (at least min_cover of
    the points), stacked as a weighted mean, are below max_depth_frac of `depth` AND shallower than `depth` by more than
    sigma_cut combined sigma (red-noise errors). The depth-fraction condition was added after the real-planet
    control (13 Dec); stacking instead of "any one epoch" too (one bad epoch at a gap edge ruled out true
    periods). Timing: each dip's mid-time is uncertain by ~timing_err_d, so P = gap/n is uncertain by
    sqrt(2) * timing_err_d / n and a prediction k orbits away by k times that. The deepest box within
    +- 2 * (timing_err_d + |k| * sqrt(2) * timing_err_d / n) of the prediction is used, and that whole window
    must be min_cover covered. (Without this, timing errors of minutes, projected over 10 orbits, missed the
    real transits of known planets by hours.) With the sigma test alone, a predicted transit that was merely shallower than the two
    (selected-because-strong) dips ruled out the TRUE period of 82% of consecutive known-planet transit pairs. Periods below min_period (days) are not tested. Returns gap_d, n_tested, n_allowed, periods,
    p_min_allowed / p_max_allowed (days, NaN if none) and n1_allowed (P = gap itself survives)."""
    from .preprocess import detrend

    gap = float(t2 - t1)
    out = dict(gap_d=gap, n_tested=0, n_allowed=0, p_min_allowed=np.nan, p_max_allowed=np.nan, n1_allowed=False,
               depth_used=np.nan, periods=())
    if not (gap > 0 and dur > 0 and np.isfinite(depth)):
        return out
    segs = []
    for time, flux in segments:
        time = np.asarray(time, float)
        flux = np.asarray(flux, float)
        if time.size < 10:
            continue
        rel = detrend(flux, detrend_points)
        ok = np.isfinite(rel)
        sigma = robust_sigma(rel[ok]) if ok.sum() > 10 else np.nan
        cad = float(np.nanmedian(np.diff(time)))
        if sigma > 0 and cad > 0:
            segs.append((time, rel, sigma, cad))
    # the two dips measured on the same detrend as the predicted times (one method for both sides)
    own = []
    for tc in (t1, t2):
        for time, rel, sigma, cad in segs:
            inside = (np.abs(time - tc) <= dur / 2) & np.isfinite(rel)
            if inside.sum() >= max(2, min_cover * dur / cad):
                own.append((-float(rel[inside].mean()), max(1.0, beta) * sigma / np.sqrt(inside.sum())))
                break
    if len(own) == 2:
        depth = 0.5 * (own[0][0] + own[1][0])
        depth_err = 0.5 * float(np.hypot(own[0][1], own[1][1]))
    out["depth_used"] = float(depth)
    allowed = []
    for n in range(1, max_n + 1):
        period = gap / n
        if period < min_period:
            break
        out["n_tested"] += 1
        ds, ws = [], []   # per predicted epoch: best-box depth and its weight (points / noise^2)
        for time, rel, sigma, cad in segs:
            k0 = int(np.floor((time[0] - t1) / period)) - 1
            k1 = int(np.ceil((time[-1] - t1) / period)) + 1
            for k in range(k0, k1 + 1):
                tc = t1 + k * period
                if min(abs(tc - t1), abs(tc - t2)) < dur:   # the two dips themselves
                    continue
                orbits = min(abs(k), abs(k - n))   # orbits from the nearer observed dip
                tol = 2 * (timing_err_d + orbits * np.sqrt(2) * timing_err_d / n)
                win = np.abs(time - tc) <= tol + dur / 2
                npts = max(2, int(round(dur / cad)))
                if win.sum() < npts or np.isfinite(rel[win]).mean() < min_cover:
                    continue
                r = rel[win]
                ok = np.isfinite(r)
                sums = np.convolve(np.where(ok, r, 0.0), np.ones(npts), mode="valid")
                cnt = np.convolve(ok.astype(float), np.ones(npts), mode="valid")
                good = cnt >= max(2, min_cover * npts)
                if not good.any():
                    continue
                j = int(np.argmax(np.where(good, -sums / np.maximum(cnt, 1), -np.inf)))
                m = int(cnt[j])
                d = -float(sums[j] / m)
                ds.append(d)
                ws.append(m / (max(1.0, beta) * sigma) ** 2)
        ruled_out = False
        if ds:   # all predicted epochs stacked (weighted mean), so one bad epoch cannot decide alone
            ws = np.asarray(ws)
            d = float(np.sum(np.asarray(ds) * ws) / ws.sum())
            err = float(np.hypot(1 / np.sqrt(ws.sum()), depth_err))
            ruled_out = d < max_depth_frac * depth and (depth - d) / err > sigma_cut
        if not ruled_out:
            allowed.append(period)
    if allowed:
        out.update(n_allowed=len(allowed), periods=tuple(allowed), p_min_allowed=float(min(allowed)), p_max_allowed=float(max(allowed)),
                   n1_allowed=bool(np.isclose(max(allowed), gap)))
    return out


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
               sec_depth=np.nan, sec_depth_err=np.nan, sec_snr=np.nan, sec_t=np.nan, sec_event_depth=np.nan,
               sec_vs_event_sigma=np.nan,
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
    # AI-assisted (Claude), 13 Dec: second dip elsewhere, depths compared on the same detrend (red-noise errors)
    row.update(secondary_dip(time, flux, t_start, t_end, beta))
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
    # AI-assisted (Claude), 13 Dec: a significant second dip of a different depth = primary + secondary eclipse
    # (only judged when the event itself is a real dip; a vanished event is already flagged)
    if "vanishes_local_detrend" not in f and np.isfinite(row.get("sec_snr", np.nan)) and row["sec_snr"] >= th.secondary_min_snr \
            and np.isfinite(row.get("sec_vs_event_sigma", np.nan)) and row["sec_vs_event_sigma"] > th.secondary_depth_sigma:
        f.append("secondary_dip")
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
