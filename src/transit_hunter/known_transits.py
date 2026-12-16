# AI-assisted (Claude): real transits that are already known and that a TESS sector shows only once. 16 Dec 2026.
"""The training and test transits are artificial. Here the question is whether the detectors also find REAL ones:
TOIs (TESS Objects of Interest, the official candidate list) that crossed their star once, or whose orbit is
longer than a sector (27 days), so that one light curve holds a single transit.

One transit per TOI: the one nearest to the catalogue's epoch for which a 2-minute light curve exists.
"""
from __future__ import annotations

import re
from datetime import datetime

import numpy as np

from .catalog import known_transit_mask
from .config import BTJD_OFFSET, PipelineConfig
from .search import window_starts

MIN_PERIOD = 27.0        # days: at most one transit in most sectors
SECTOR_DAYS = 27.4
_START = re.compile(r"tess(\d{13})-s(\d{4})-")


def sector_start(text: str) -> tuple[int, float]:
    """(sector, start time in BTJD) from the first file name in a MAST bulk-download script (tessYYYYDDDHHMMSS)."""
    m = _START.search(text)
    if m is None:
        raise ValueError("no TESS file name in this script")
    t = datetime.strptime(m.group(1), "%Y%j%H%M%S")
    jd = (t - datetime(2000, 1, 1, 12)).total_seconds() / 86400 + 2451545.0
    return int(m.group(2)), jd - BTJD_OFFSET


def select_tois(toi, exclude_tics=()):
    """TOIs with one known transit (group 'single') or a period >= 27 d (group 'long'); no false positives, no star
    that a model trained on, and only rows with an epoch, a duration and a depth."""
    t = toi.copy()
    p = t["period"].fillna(0)
    t["group"] = np.where(p <= 0, "single", np.where(p >= MIN_PERIOD, "long", ""))
    ok = (t["group"] != "") & ~t["disposition"].isin(["FP", "FA"]) & ~t["tic"].isin(list(exclude_tics))
    ok &= np.isfinite(t["epoch_btjd"]) & (t["duration_days"] > 0) & (t["depth_ppm"] > 0)
    return t[ok].reset_index(drop=True)


def transit_sectors(epoch: float, period: float, starts: dict[int, float]) -> list[tuple[int, float]]:
    """(sector, predicted transit time) for every sector that holds a predicted transit, nearest to the epoch first.
    Without a period: only the sector of the epoch."""
    out = []
    for s, t0 in starts.items():
        t1 = t0 + SECTOR_DAYS
        if period and np.isfinite(period) and period > 0:
            n = np.arange(np.ceil((t0 - epoch) / period), np.floor((t1 - epoch) / period) + 1)
            times = epoch + n * period
        else:
            times = np.array([epoch]) if t0 <= epoch <= t1 else np.array([])
        out += [(s, float(t)) for t in times]
    return sorted(out, key=lambda r: (abs(r[1] - epoch), r[0]))


def transit_window(time, flux, t0: float, duration: float, cfg: PipelineConfig, margin: float = 0.05,
                   min_present: float = 0.5) -> int | None:
    """The search window (index into the light curve) in which the transit lies nearest to the middle. None if no
    window holds it inside the inner 90%, or if more than half of the transit's points are missing."""
    time = np.asarray(time)
    inside = np.abs(time - t0) < duration / 2
    expected = max(duration / cfg.cadence_days, 1.0)
    if np.isfinite(np.asarray(flux)[inside]).sum() < min_present * expected:
        return None
    best = None
    for s in window_starts(flux, cfg):
        a, b = time[s + cfg.pad], time[s + cfg.pad + cfg.window - 1]
        if a + margin * (b - a) <= t0 <= b - margin * (b - a):
            d = abs(t0 - 0.5 * (a + b))
            if best is None or d < best[0]:
                best = (d, int(s))
    return None if best is None else best[1]


def quiet_windows(time, flux, star_tois, cfg: PipelineConfig) -> list[int]:
    """Search windows (with their detrending context) that touch no catalogued transit of the star."""
    known = np.concatenate(([0], np.cumsum(known_transit_mask(np.asarray(time), star_tois))))
    return [int(s) for s in window_starts(flux, cfg) if known[s + cfg.context] == known[s]]


def expected_snr(depth: float, duration: float, sigma: float, n_present: int | None = None,
                 cfg: PipelineConfig | None = None) -> float:
    """Strength of a box-shaped dip: depth / noise per point * sqrt(points inside). Uses the CATALOGUE depth, so a lucky
    noise pattern in this light curve does not decide whether a transit counts as clear."""
    cfg = cfg or PipelineConfig()
    n = duration / cfg.cadence_days if n_present is None else n_present
    return float(depth / sigma * np.sqrt(max(n, 0))) if sigma > 0 else 0.0


def recall_table(scores: dict, pos, neg, stars_pos, stars_neg, fpr: float = 0.01, n_boot: int = 2000, seed: int = 0) -> dict:
    """scores: name -> array [models, windows]. Recall of `pos` at the threshold that `fpr` of `neg` pass, per model and then
    averaged; the 95% ranges come from drawing the STARS again (and the models of each group). The first name is the
    reference of the differences. Returns name -> dict(recall, lo, hi, diff, diff_lo, diff_hi)."""
    names = list(scores)
    stars, idx = np.unique(np.concatenate([stars_pos, stars_neg]), return_inverse=True)
    ip, iq = idx[:len(pos)], idx[len(pos):]

    def rec(s, wp, wn):
        o = np.argsort(s[neg], kind="stable")
        c = np.cumsum(wn[o])
        # AI-assisted (Claude): the smallest score that at most `fpr` of the (weighted) empty windows lie above
        thr = s[neg][o][min(np.searchsorted(c, (1 - fpr) * c[-1]), len(o) - 1)]
        return float((wp * (s[pos] > thr)).sum() / max(wp.sum(), 1))

    one = np.ones(len(stars))
    base = {n: np.mean([rec(s, one[ip], one[iq]) for s in scores[n]]) for n in names}
    rng = np.random.default_rng(seed)
    draws = {n: np.empty(n_boot) for n in names}
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, len(stars), len(stars)), minlength=len(stars)).astype(float)
        for n in names:
            pick = rng.integers(0, len(scores[n]), len(scores[n]))
            draws[n][b] = np.mean([rec(scores[n][k], w[ip], w[iq]) for k in pick])
    out = {}
    for n in names:
        d = draws[names[0]] - draws[n]
        lo, hi = np.percentile(draws[n], [2.5, 97.5])
        dlo, dhi = np.percentile(d, [2.5, 97.5])
        out[n] = dict(recall=float(base[n]), lo=float(lo), hi=float(hi), diff=float(base[names[0]] - base[n]),
                      diff_lo=float(dlo), diff_hi=float(dhi))
    return out
