# AI-assisted (Claude): what one single dip says about the planet's size and orbital period. 17 Dec 2026.
"""A planet seen once has no measured period, but the dip still limits it: on a wider orbit the planet moves more slowly, so it
needs longer to cross the same star. Three steps:

1. fit_shape      an MCMC (a random walk that visits each set of values as often as it is probable) fits a physical transit to the
                  points around the dip: mid-time, length T, impact parameter b (0 = through the middle of the star) and k = Rp/Rs.
                  The star's slow changes (a quadratic) are fitted at the same time. Errors include red (slow) noise.
2. period_draws   turns each shape into a period with Kepler's third law and the star's density rho (solar units):
                      P = (pi * 4.2075 * T)^3 * rho_c / ((1 + k)^2 - b^2)^1.5,   rho_c = rho * ((1 + e sin w) / sqrt(1 - e^2))^3.
                  rho is drawn within its error, the orbit's eccentricity e from Kipping (2013, Beta(0.867, 3.03)), its direction w evenly.
                  Weights: planets per logarithm of the period constant, chance to cross the star ~ P^(-2/3), chance that the one
                  crossing falls into our data ~ 1/P (together P^(-8/3) per day of period, Kipping 2018).
3. transit_excluded   TESS was looking at other times too: a period is thrown out if it needs a dip where the data show none.
"""
from __future__ import annotations

import batman
import numpy as np

from .inject import A_RS_EARTH, R_EARTH_PER_RSUN
from .model import U1, U2
from .preprocess import detrend, robust_sigma
from .repeats import box_depths
from .vetting import fit_trapezoid, local_detrend, red_noise_beta

P_REF = 1000.0           # days; only sets the curvature of the path across the star, which one dip cannot show
K_RANGE = (0.003, 0.5)
P_MAX = 1e5


def stretch_sampler(logp, start, steps: int, rng, a: float = 2.0):
    """Affine-invariant ensemble sampler (Goodman & Weare 2010, the method of `emcee`). start: [walkers, dims], logp of one point.
    Returns the chain [steps, walkers, dims] and the share of accepted steps."""
    x = np.array(start, float)
    n, d = x.shape
    lp = np.array([logp(v) for v in x])
    chain, accepted, half = np.empty((steps, n, d)), 0, n // 2
    sets = (np.arange(half), np.arange(half, n))
    for s in range(steps):
        for me, other in (sets, sets[::-1]):
            z = ((a - 1) * rng.random(len(me)) + 1) ** 2 / a
            partner = x[rng.choice(other, len(me))]
            new = partner + z[:, None] * (x[me] - partner)
            lq = np.array([logp(v) for v in new])
            ok = np.log(rng.random(len(me))) < (d - 1) * np.log(z) + lq - lp[me]
            x[me[ok]], lp[me[ok]] = new[ok], lq[ok]
            accepted += int(ok.sum())
        chain[s] = x
    return chain, accepted / (steps * n)


def a_rs_for(dur: float, k: float, b: float, period: float = P_REF) -> float:
    """a/Rs for which a circular orbit of this period gives a transit of total length `dur` (days)."""
    return float(np.sqrt(((1 + k) ** 2 - b ** 2) / np.sin(np.pi * dur / period) ** 2 + b ** 2))


def fit_shape(time, flux, t_start: float, t_end: float, seed: int = 0, walkers: int = 40, steps: int = 1500, burn: int = 500,
              thin: int = 10) -> dict:
    """Posterior draws of one dip: t0, dur, b, k (arrays), plus beta and the accepted share. time, flux: binned, not detrended."""
    time, flux = np.asarray(time, float), np.asarray(flux, float)
    cad = float(np.nanmedian(np.diff(time)))
    t, rel, inside = local_detrend(time, flux, t_start, t_end)
    sigma = robust_sigma(rel[~inside])
    beta = red_noise_beta(time, flux, t_start, t_end, max(2, int(inside.sum()) // 2))
    tr = fit_trapezoid(t, rel, 0.5 * (t_start + t_end), t_end - t_start, max(-float(rel[inside].mean()), 1e-5))
    t0, dur, depth = tr["t0"], max(tr["dur"], 2 * cad), max(tr["depth"], 1e-5)
    margin = max(2.0 * dur, 0.5)
    use = np.abs(t - t0) < dur / 2 + margin
    t, y = t[use], rel[use]
    # quadratic + level marginalised: only the part of the residual that no quadratic can explain counts
    q, _ = np.linalg.qr(np.vander((t - t0) / margin, 3))
    y = y - q @ (q.T @ y)
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a, p.inc, p.ecc, p.w, p.limb_dark, p.u = t0, P_REF, 0.05, 100.0, 90.0, 0.0, 90.0, "quadratic", [U1, U2]
    m = batman.TransitModel(p, t, supersample_factor=5, exp_time=cad)
    var = (beta * sigma) ** 2
    lk = np.log(K_RANGE)

    def logp(v):
        tt, ld, b, lnk = v
        if not (lk[0] < lnk < lk[1] and abs(tt - t0) < dur and cad < np.exp(ld) < 4 * dur):
            return -np.inf
        k, d = np.exp(lnk), np.exp(ld)
        if not 0 <= b < 1 + k:
            return -np.inf
        a = a_rs_for(d, k, b)
        p.t0, p.rp, p.a, p.inc = tt, k, a, float(np.degrees(np.arccos(b / a)))
        r = y - (m.light_curve(p) - 1)
        c = q.T @ r
        return -0.5 * float(r @ r - c @ c) / var

    rng = np.random.default_rng(seed)
    k0 = np.clip(np.sqrt(depth), 1.5 * K_RANGE[0], 0.7 * K_RANGE[1])
    start = np.column_stack([t0 + 0.02 * dur * rng.normal(size=walkers), np.log(dur) + 0.03 * rng.normal(size=walkers),
                             rng.uniform(0, 0.8, walkers), np.log(k0) + 0.03 * rng.normal(size=walkers)])
    chain, acc = stretch_sampler(logp, start, steps, rng)
    c = chain[burn::thin].reshape(-1, 4)
    return dict(t0=c[:, 0], dur=np.exp(c[:, 1]), b=c[:, 2], k=np.exp(c[:, 3]), beta=beta, accepted=acc)


def transit_excluded(segments, t0: float, dur: float, depth: float, min_cover: float = 0.7, n_sigma: float = 3.0,
                     detrend_points: int = 288) -> list:
    """Per light curve (first time, time step, array): True where a transit of this depth and length centred at that time would have
    been seen but was not (less than half of the depth, and n_sigma below it). The dip itself is never excluded."""
    out = []
    for time, flux in segments:
        rel = detrend(np.asarray(flux, float), detrend_points)
        d, s = box_depths(time, rel, dur, min_cover)
        if not (np.isfinite(s) and s > 0):
            continue
        # the dip may sit up to a quarter of its length beside the predicted time: take the deepest box there
        w = max(1, int(round(0.25 * dur / np.median(np.diff(time)))))
        near = np.stack([np.roll(np.where(np.isfinite(d), d, np.nan), j) for j in range(-w, w + 1)])
        all_seen = np.isfinite(near).all(0)
        deepest = np.where(all_seen, np.nanmax(np.where(np.isfinite(near), near, -np.inf), axis=0), np.inf)
        bad = all_seen & (deepest < 0.5 * depth) & (depth - deepest > n_sigma * s)
        bad[:w] = bad[-w:] = False
        bad &= np.abs(np.asarray(time) - t0) > dur
        out.append((float(time[0]), float(np.median(np.diff(time))), bad))
    return out


def allowed(periods, t0: float, excluded) -> np.ndarray:
    """True for every period that predicts no transit at an excluded time."""
    periods = np.asarray(periods, float)
    ok = np.ones(len(periods), bool)
    for first, cad, bad in excluded:
        lo = np.ceil((first - t0) / periods)
        hi = np.floor((first + (len(bad) - 1) * cad - t0) / periods)
        for j in range(int(max(0, (hi - lo).max() + 1))):
            n = lo + j
            i = np.rint((t0 + n * periods - first) / cad).astype(int)
            use = (n <= hi) & (n != 0) & (i >= 0) & (i < len(bad))
            ok &= ~(use & bad[np.clip(i, 0, len(bad) - 1)])
    return ok


def period_draws(shape: dict, rho: float, rho_err: float, rng, n: int = 40000, p_min: float = 1.0, excluded=(), t0: float | None = None,
                 p_max: float = P_MAX) -> dict:
    """n draws of the period (days) with weights. rho: stellar density (solar), rho_err: its relative error."""
    i = rng.integers(0, len(shape["dur"]), n)
    T, b, k = shape["dur"][i], shape["b"][i], shape["k"][i]
    rho_i = rho * np.exp(rho_err * rng.normal(size=n))
    e, w = np.minimum(rng.beta(0.867, 3.03, n), 0.95), rng.uniform(0, 2 * np.pi, n)
    up = 1 + e * np.sin(w)
    rho_c = rho_i * (up / np.sqrt(1 - e ** 2)) ** 3
    P = (np.pi * A_RS_EARTH * T) ** 3 * rho_c / ((1 + k) ** 2 - b ** 2) ** 1.5
    a_rs = A_RS_EARTH * P ** (2 / 3) * rho_i ** (1 / 3)
    ok = (P >= p_min) & (P <= p_max) & (a_rs * (1 - e) > 1.5)               # not inside the star at the closest point
    lnw = np.where(ok, -5 / 3 * np.log(np.clip(P, 1e-3, None)) + np.log(up / (1 - e ** 2)), -np.inf)
    if ok.any():
        lnw -= lnw[ok].max()
    weight = np.exp(lnw)
    if len(excluded):
        u = weight > 0
        weight[u] *= allowed(P[u], float(np.median(shape["t0"])) if t0 is None else t0, excluded)
    return dict(period=P, weight=weight, k=k, b=b, n_eff=float(weight.sum() ** 2 / max((weight ** 2).sum(), 1e-300)))


def quantiles(x, weight, q) -> np.ndarray:
    o = np.argsort(x)
    c = np.cumsum(np.asarray(weight)[o])
    if not c[-1] > 0:
        return np.full(len(np.atleast_1d(q)), np.nan)
    return np.asarray(x)[o][np.minimum(np.searchsorted(c, np.atleast_1d(q) * c[-1]), len(o) - 1)]


def cdf_at(x, weight, value: float) -> float:
    """Share of the probability below `value` (even between 0 and 1 over many stars if the ranges are honest)."""
    w = np.asarray(weight)
    return float(w[np.asarray(x) < value].sum() / w.sum()) if w.sum() > 0 else float("nan")


def radius_earth(k, r_star: float):
    return np.asarray(k) * r_star / R_EARTH_PER_RSUN
