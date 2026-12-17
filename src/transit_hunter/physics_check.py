# AI-assisted (Claude): are the physics head's numbers right, also on real transits, and better than a simple fit? 17 Dec 2026.
"""The physics head names a duration, a depth and a mid-time for the dip. These helpers compare it with

simple_fit     the classical way without any network: the strongest box gives the place, then a trapezoid is fitted to the points
               around it (several starting lengths, the best fit wins);
refine_fit     the same trapezoid fit, started at the place and length that the physics head names.
All three work on the model's own input (flux in units of the noise), so they see exactly the same data.
"""
from __future__ import annotations

import numpy as np

from .baseline import box_search
from .vetting import fit_trapezoid, trapezoid

STARTS = (0.5, 1.0, 1.8)          # starting lengths of the fit, relative to the first guess


def _fit(x, valid, cadence: float, centre: float, dur: float) -> dict:
    """Best trapezoid near `centre` (days from the first point). Depth in units of the noise."""
    t = np.arange(len(x)) * cadence
    half = max(1.5 * dur, 0.25)                                        # at least 6 hours to each side
    use = (np.abs(t - centre) <= half) & (np.asarray(valid) > 0)
    bad = dict(t0=centre, dur=dur, depth=0.0)
    if use.sum() < 8:
        return bad
    tt, xx = t[use], np.asarray(x, float)[use]
    inside = np.abs(tt - centre) < dur / 2
    guess = max(-float(xx[inside].mean()), 0.1) if inside.any() else 1.0
    best = None
    for k in STARTS:
        # fit_trapezoid works on relative flux and caps the depth at 1: scale so that the guess is 0.1
        f = fit_trapezoid(tt, xx * 0.1 / guess, centre, dur * k, 0.1)
        if not np.isfinite(f["depth"]):
            continue
        cost = float(((trapezoid(tt, f["t0"], f["depth"], f["dur"], f["ingress"]) - xx * 0.1 / guess) ** 2).sum())
        if best is None or cost < best[0]:
            best = (cost, dict(t0=f["t0"], dur=f["dur"], depth=f["depth"] * guess / 0.1))
    return bad if best is None else best[1]


def simple_fit(x, valid, cadence: float, durations) -> dict:
    """Strongest box, then a trapezoid fit. t0 and dur in days (t0 from the first point), depth in units of the noise."""
    _, i, n = box_search(np.asarray(x, float), durations)
    return _fit(x, valid, cadence, (i - 0.5) * cadence if n % 2 == 0 else i * cadence, n * cadence)


def refine_fit(x, valid, cadence: float, t0: float, dur: float) -> dict:
    return _fit(x, valid, cadence, float(t0), float(dur))


def head_depth(phys: dict, cadence: float) -> np.ndarray:
    """Depth (relative flux) at mid-transit of the dip that the physics head draws, averaged over one point of `cadence` days."""
    import torch

    from .model import U1, U2
    from .torch_transit import transit_flux
    rp, b, dur = (torch.as_tensor(np.asarray(phys[k]), dtype=torch.float32) for k in ("rp", "b", "dur"))
    z = torch.zeros(len(rp))
    return (1 - transit_flux(torch.zeros(1), z, dur, rp, b, U1, U2, exp_time=cadence))[:, 0].numpy()


def rel_error(pred, true) -> np.ndarray:
    return np.abs(np.asarray(pred, float) / np.asarray(true, float) - 1)


def compare(errors: dict, stars, n_boot: int = 2000, seed: int = 0) -> dict:
    """errors: name -> [networks, transits] (one row for a method without a network). The typical error is the median over the transits,
    averaged over the networks. 95% ranges: stars (and the networks of a method) drawn again. The first name is the reference:
    diff = its error minus the other's, so a negative diff means that the reference is better."""
    stars, idx = np.unique(np.asarray(stars), return_inverse=True)
    members = [np.flatnonzero(idx == k) for k in range(len(stars))]
    names = list(errors)
    typical = {n: float(np.median(errors[n], axis=1).mean()) for n in names}
    rng, draws = np.random.default_rng(seed), {n: np.empty(n_boot) for n in names}
    for k in range(n_boot):
        sel = np.concatenate([members[j] for j in rng.integers(0, len(stars), len(stars))])
        nets = {}                                       # methods built on the same networks use the same draw
        for n in names:
            m = len(errors[n])
            if m not in nets:
                nets[m] = rng.integers(0, m, m)
            draws[n][k] = np.median(errors[n][:, sel], axis=1)[nets[m]].mean()
    out = {}
    for n in names:
        lo, hi = np.percentile(draws[n], [2.5, 97.5])
        dlo, dhi = np.percentile(draws[names[0]] - draws[n], [2.5, 97.5])
        out[n] = dict(error=typical[n], lo=float(lo), hi=float(hi), diff=typical[names[0]] - typical[n],
                      diff_lo=float(dlo), diff_hi=float(dhi))
    return out
