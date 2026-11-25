# AI-assisted (Claude): classical (non-neural) baselines and evaluation metrics.
"""Baselines the neural network has to beat.

box_search    - single-event matched filter: slide boxes of several durations over the window and
                report the strongest dip in units of sigma. This is the classical detector for
                SINGLE transits (BLS needs repeating transits).
bls_periodic  - astropy Box Least Squares, for sanity checks on known periodic planets.
"""
import numpy as np


def default_durations(cadence_days: float, min_hours: float = 1.5, max_hours: float = 18.0, n: int = 12):
    """Box widths (in points) spaced logarithmically between min_hours and max_hours."""
    pts = np.geomspace(min_hours / 24 / cadence_days, max_hours / 24 / cadence_days, n)
    return np.unique(np.clip(np.round(pts).astype(int), 2, None))


def box_search(x: np.ndarray, durations) -> tuple[float, int, int]:
    """Strongest box-shaped dip in a noise-normalized window.

    x: flux in units of sigma (transits are negative). Assumes white noise.
    Returns (snr, centre index, duration in points).
    """
    csum = np.concatenate(([0.0], np.cumsum(x)))
    best = (-np.inf, 0, 0)
    for d in durations:
        d = int(d)
        if d >= x.size:
            continue
        snr = -(csum[d:] - csum[:-d]) / np.sqrt(d)
        j = int(np.argmax(snr))
        if snr[j] > best[0]:
            best = (float(snr[j]), j + d // 2, d)
    return best


def bls_periodic(time, rel_flux, min_period=0.5, max_period=None, durations_days=(0.04, 0.08, 0.15, 0.3)):
    """Box Least Squares periodogram. Returns dict(period, t0, duration, depth, power)."""
    from astropy.timeseries import BoxLeastSquares

    ok = np.isfinite(time) & np.isfinite(rel_flux)
    time, rel_flux = time[ok], rel_flux[ok]
    max_period = max_period or (time[-1] - time[0]) / 2
    bls = BoxLeastSquares(time, rel_flux)
    pg = bls.autopower(list(durations_days), minimum_period=min_period, maximum_period=max_period,
                       objective="snr")
    i = int(np.argmax(pg.power))
    return dict(period=float(pg.period[i]), t0=float(pg.transit_time[i]), duration=float(pg.duration[i]),
                depth=float(pg.depth[i]), power=float(pg.power[i]))


# ---------------------------------------------------------------- metrics

def roc_auc(scores, labels) -> float:
    """Area under the ROC curve (rank formula, handles ties)."""
    from scipy.stats import rankdata

    scores, labels = np.asarray(scores, float), np.asarray(labels) > 0.5
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def recall_at_fpr(scores, labels, fpr: float = 0.01) -> float:
    """Fraction of real transits recovered when only `fpr` of empty windows are (wrongly) flagged."""
    scores, labels = np.asarray(scores, float), np.asarray(labels) > 0.5
    thr = np.quantile(scores[~labels], 1.0 - fpr)
    return float((scores[labels] > thr).mean())


def completeness_by_snr(scores, labels, snr, fpr: float = 0.01, bins=(0, 4, 6, 8, 10, 15, 25, np.inf)):
    """Recovery fraction of injected transits in bins of expected SNR, at a fixed false-positive rate."""
    scores, labels, snr = np.asarray(scores, float), np.asarray(labels) > 0.5, np.asarray(snr, float)
    thr = np.quantile(scores[~labels], 1.0 - fpr)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = labels & (snr >= lo) & (snr < hi)
        rows.append(dict(snr_lo=lo, snr_hi=hi, n=int(sel.sum()),
                         recovered=float((scores[sel] > thr).mean()) if sel.any() else float("nan")))
    return rows
