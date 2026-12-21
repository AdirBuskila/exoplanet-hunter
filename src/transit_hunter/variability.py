# AI-assisted (Claude): is a dip deeper than the star's own flickering explains? 21 Dec 2026.
"""A spotted star changes its brightness all the time, and a low point of that wave can look like a transit.

Here the star's flickering is described by a Gaussian process (GP): a noise model that says how strongly two moments of the light curve
are linked, given the time between them. It has three parts: a wave that repeats with the star's rotation but slowly changes its form, a
slow drift, and plain measurement noise. Its settings are fitted to the light curve WITHOUT the dip. Then

    snr_gp       depth of the dip divided by its error under that noise model (white noise only would claim far too much)
    other_dip    the strongest other dip of the same length in the same light curve, measured in the same way
    other_bump   the strongest bump
    margin       snr_gp / other_dip: above 1 = the dip is the strongest one of its light curve. In an upside-down light curve other_bump
                 takes the place of other_dip (upside_down=True): flares are bumps, so upside down they would pass for dips.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from .preprocess import robust_sigma

LENGTHS = (0.7, 1.0, 1.4)      # box lengths tried, in units of the event's own length
P_RANGE = (0.1, 13.0)          # days, rotation periods one sector can show


def rotation_period(t, y) -> float:
    """Strongest period of the light curve (Lomb-Scargle), days."""
    from astropy.timeseries import LombScargle
    freq = np.arange(1 / P_RANGE[1], 1 / P_RANGE[0], 0.2 / max(np.ptp(t), 1.0))
    return float(1 / freq[np.argmax(LombScargle(t, y).power(freq))])


def kernel(t, p, period: float) -> np.ndarray:
    """Covariance matrix. p = log of: wave height, life time of the wave's form (d), sharpness, drift height, drift time (d), noise."""
    a, life, sharp, b, slow, white = np.exp(p)
    dt = np.abs(t[:, None] - t[None, :])
    r = np.sqrt(3) * dt / slow
    return (a ** 2 * np.exp(-0.5 * (dt / life) ** 2 - sharp * np.sin(np.pi * dt / period) ** 2) + b ** 2 * (1 + r) * np.exp(-r)
            + white ** 2 * np.eye(len(t)))


def fit_kernel(t, y, period: float, block: int = 200, max_blocks: int = 5) -> np.ndarray:
    """Most likely settings. The light curve is cut into blocks (at most max_blocks, evenly spread), which keeps the fit fast."""
    blocks = [slice(i, i + block) for i in range(0, max(len(t) - block // 2, 1), block)]
    blocks = [blocks[i] for i in np.unique(np.linspace(0, len(blocks) - 1, max_blocks).round().astype(int))]
    white, total = robust_sigma(np.diff(y)) / np.sqrt(2), max(float(np.std(y)), 1e-6)
    x0 = np.log([total, max(2 * period, 1.0), 1.0, 0.5 * total, 1.0, white])
    lim = [(np.log(white * 0.01), np.log(total * 10)), (np.log(max(period, 0.5)), np.log(100)), (np.log(0.05), np.log(20)),
           (np.log(white * 0.01), np.log(total * 10)), (np.log(0.03), np.log(20)), (np.log(white * 0.5), np.log(white * 3))]

    def cost(p):
        out = 0.0
        for s in blocks:
            r = y[s] - y[s].mean()
            try:
                c = cho_factor(kernel(t[s], p, period) + total ** 2 * 10, lower=True)
            except np.linalg.LinAlgError:
                return 1e10
            out += 0.5 * float(r @ cho_solve(c, r)) + float(np.log(np.diag(c[0])).sum())
        return out

    return minimize(cost, np.clip(x0, *np.array(lim).T), method="L-BFGS-B", bounds=lim, options=dict(maxiter=25)).x


def box_snr(t, y, cov, lengths, min_cover: float = 0.7) -> list:
    """For each box length (days): (mid-times, SNR of a dip) for a box starting at every point. NaN where data are missing."""
    inv = cho_solve(cho_factor(cov, lower=True), np.eye(len(t)))
    n, cad, i = len(t), float(np.median(np.diff(t))), np.arange(len(t))
    cs = np.concatenate([[0], np.cumsum(inv @ y)])
    cc = np.zeros((n + 1, n + 1))
    cc[1:, 1:] = inv.cumsum(0).cumsum(1)
    out = []
    for length in lengths:
        j = np.searchsorted(t, t + length - 0.5 * cad)
        den = cc[j, j] - cc[i, j] - cc[j, i] + cc[i, i]
        good = (j - i >= max(2, min_cover * length / cad)) & (den > 0)
        out.append((t + length / 2, np.where(good, (cs[i] - cs[j]) / np.sqrt(np.where(den > 0, den, 1)), np.nan)))
    return out


def box_snr_pieces(t, y, p, period: float, level: float, lengths, core: int = 700, side: int = 150) -> list:
    """box_snr for each length over the whole light curve, in overlapping pieces (the cost grows with the cube of the length).
    Each box is taken from the piece whose core holds its start; `side` points (about a day) on both sides give it its surroundings."""
    parts = [[] for _ in lengths]
    for a in range(0, len(t), core):
        lo, hi = max(0, a - side), min(len(t), a + core + side)
        if hi - lo < 20:
            continue
        for k, (c, s) in enumerate(box_snr(t[lo:hi], y[lo:hi], kernel(t[lo:hi], p, period) + level, lengths)):
            parts[k].append((c[a - lo:a - lo + core], s[a - lo:a - lo + core]))
    return [tuple(np.concatenate(x) for x in zip(*q)) for q in parts]


def dip_against_star(time, flux, t_start: float, t_end: float, upside_down: bool = False) -> dict:
    """snr_gp, other_dip, other_bump, margin (see the top) and the rotation period used. time, flux: binned, not detrended."""
    time, flux = np.asarray(time, float), np.asarray(flux, float)
    ok = np.isfinite(flux)
    t, y = time[ok], flux[ok] / np.median(flux[ok]) - 1
    dur, mid = t_end - t_start, 0.5 * (t_start + t_end)
    out = np.abs(t - mid) > 0.75 * dur
    if out.sum() < 200 or (~out).sum() < 2:
        raise ValueError("too few points for a noise model")
    period = rotation_period(t[out], y[out])
    p = fit_kernel(t[out], y[out], period)
    level = 10 * float(np.var(y[out]))      # a constant in the noise model: the star's mean level is unknown
    here, dips, bumps = [], [], []
    for c, s in box_snr_pieces(t, y - y[out].mean(), p, period, level, [f * dur for f in LENGTHS]):
        near, far = np.abs(c - mid) <= 0.35 * dur, np.abs(c - mid) > 1.5 * dur
        here.append(np.nanmax(s[near], initial=-np.inf))
        dips.append(np.nanmax(s[far], initial=0.0))
        bumps.append(np.nanmax(-s[far], initial=0.0))
    snr, d, b = float(max(here)), float(max(dips)), float(max(bumps))
    return dict(snr_gp=snr, other_dip=d, other_bump=b, margin=snr / max(b if upside_down else d, 1e-9), rot_period=period)
