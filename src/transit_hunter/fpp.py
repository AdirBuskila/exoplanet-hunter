# AI-assisted (Claude), 15 Dec: input and output of TRICERATOPS, the false-positive probability tool.
"""How likely is it that a dip is NOT a planet of our star? TRICERATOPS (Giacalone et al. 2021, AJ 161, 24) fits the dip
with every explanation it knows (planet on our star, eclipsing stars, a hidden companion star, a star behind it, every
neighbour star) and compares how well each one does, weighted by how common it is.
    FPP  = false-positive probability: everything except "a planet on our star"
    NFPP = the part of it that comes from known neighbour stars
Published limits: FPP < 0.015 and NFPP < 0.001 = statistically validated; NFPP > 0.1 = likely a neighbour's signal.

The tool needs other package versions than this project, so it runs in its own Python environment
(scripts/triceratops_worker.py, started by scripts/28_triceratops.py). This module prepares what it reads: one dip,
cut out and flattened, with honest (red-noise) error bars, and the periods that one dip allows.
"""
import numpy as np

from .vetting import local_detrend, red_noise_beta
from .preprocess import robust_sigma

P_MAX_D = 400.0            # longest period tried (days)
FPP_VALID, NFPP_VALID, NFPP_NEIGHBOUR = 0.015, 0.001, 0.1     # limits of Giacalone et al. 2021


def prepare_dip(time, flux, t_start: float, t_end: float, t0: float | None = None, margin_dur: float = 1.5) -> dict:
    """One dip for TRICERATOPS: t (days from mid-dip), flux (1 = no dip), one error for all points (scatter outside the
    dip x red-noise factor beta) and the depth. Keeps margin_dur durations on each side."""
    t, rel, inside = local_detrend(time, flux, t_start, t_end)
    dur = t_end - t_start
    mid = 0.5 * (t_start + t_end) if t0 is None or not t_start <= t0 <= t_end else float(t0)
    err = robust_sigma(rel[~inside]) * red_noise_beta(time, flux, t_start, t_end, max(2, int(inside.sum()) // 2))
    keep = np.abs(t - mid) <= (0.5 + margin_dur) * dur
    return dict(t=t[keep] - mid, flux=1.0 + rel[keep], err=float(err), depth=float(-rel[inside].mean()), t0=mid)


def shortest_period(times, t0: float, dur: float, min_cover: float = 0.7, p_max: float = P_MAX_D) -> float:
    """The shortest period a dip seen once can have: every shorter one would put another dip where we have data and saw
    none. times: all good time stamps of the star (days). Looks only at the next dip on either side, so it is a
    lower limit that never throws away a possible period above it."""
    times = np.sort(np.asarray(times, float))
    cad = float(np.median(np.diff(times)))
    need = min_cover * dur / cad
    grid = np.arange(dur, p_max, dur / 4)

    def covered(c):
        return np.searchsorted(times, c + dur / 2) - np.searchsorted(times, c - dur / 2) >= need

    possible = ~(covered(t0 + grid) | covered(t0 - grid))
    return float(grid[possible][0]) if possible.any() else float(p_max)


def aperture_offsets(aperture, target_xy) -> np.ndarray:
    """The pixels that were added up for the light curve, as (column, row) steps from the star's own place. Offsets work
    in any pixel numbering, so our pixel file and TRICERATOPS's own cut-out need not agree on where pixel 0 is."""
    row, col = np.nonzero(np.asarray(aperture, bool))
    return np.column_stack([col, row]) - np.asarray(target_xy, float)


def verdict(fpp: float, nfpp: float) -> str:
    """The published classes: validated-like / likely planet / neighbour / unclear / false positive."""
    if not (np.isfinite(fpp) and np.isfinite(nfpp)):
        return "failed"
    if nfpp > NFPP_NEIGHBOUR:
        return "neighbour"
    if fpp < FPP_VALID and nfpp < NFPP_VALID:
        return "validated_like"
    if fpp < 0.5 and nfpp < NFPP_VALID:
        return "likely_planet"
    return "false_positive" if fpp > 0.9 else "unclear"
