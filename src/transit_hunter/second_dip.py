# AI-assisted (Claude), 15 Dec 2026: how often does noise give a dip a "matching" partner in another sector?
"""A dip found in one sector looks much stronger when another sector shows a dip of the same length and depth. But another
sector holds hundreds of places where such a dip could turn up by chance. This module defines "matching" once, so that the same
rule can be applied to a candidate and to many ordinary stars (scripts/30_second_dip_chance.py):

  - a box of the first dip's duration is at least min_sigma deep, in units of the scatter of all such boxes in that sector
    (so slow noise counts too);
  - its depth equals the first depth within n_err combined errors (error = the box scatter of each sector);
  - it is not next to a gap: no hour or more without data inside the box or within one duration of it.
"""
from __future__ import annotations

import numpy as np

from .preprocess import detrend
from .repeats import box_depths


def near_gap(time, flux, t_mid: float, dur_d: float, gap_h: float = 1.0) -> bool:
    """True if data are missing for gap_h or longer inside the dip or within one duration of its edges (the ends of the
    light curve count as gaps)."""
    time, ok = np.asarray(time, float), np.isfinite(np.asarray(flux, float))
    lo, hi = t_mid - 1.5 * dur_d, t_mid + 1.5 * dur_d
    t = time[ok & (time >= lo) & (time <= hi)]
    edges = np.concatenate([[lo], t, [hi]])
    return bool(np.diff(edges).max() >= gap_h / 24)


def box_scatter(time, flux, dur_d: float, detrend_points: int = 288) -> float:
    return float(box_depths(time, detrend(np.asarray(flux, float), detrend_points), dur_d)[1])


def matching_dips(time, flux, dur_d: float, depth: float, depth_err: float, min_sigma: float = 5.0, n_err: float = 2.0,
                  detrend_points: int = 288) -> list[dict]:
    """Separate boxes of one sector that match a dip (depth +- depth_err) by the rule above, strongest first."""
    d, s = box_depths(time, detrend(np.asarray(flux, float), detrend_points), dur_d)
    out, d = [], d.copy()
    while np.isfinite(s) and s > 0 and np.isfinite(d).any():
        i = int(np.nanargmax(d))
        if d[i] < min_sigma * s:
            break
        if abs(d[i] - depth) <= n_err * np.hypot(s, depth_err) and not near_gap(time, flux, time[i], dur_d):
            out.append(dict(t_mid=float(time[i]), depth=float(d[i]), sigma=float(d[i] / s)))
        d[np.abs(time - time[i]) < 1.5 * dur_d] = np.nan
    return out


def chance_in(n_match: int, n_sectors: int, n_star: int) -> float:
    """Chance of at least one match in n_star sectors, when n_match of n_sectors ordinary sectors have one."""
    return float(1 - (1 - n_match / n_sectors) ** n_star) if n_sectors else float("nan")


def chance_by_star(rows, n_star: int, min_sigma: float = 0.0, draws: int = 50) -> tuple[int, float]:
    """(stars used, share of them with a match) when n_star of each star's other sectors are drawn at random. Matches pile up on a
    few restless stars, so this is fairer to a quiet star than chance_in, which spreads them over all stars.
    rows: DataFrame[tic, best_sigma], one row per star and sector, best_sigma NaN without a match."""
    hit = [(g["best_sigma"].to_numpy() >= max(min_sigma, 0.0)) for _, g in rows.groupby("tic") if len(g) >= n_star]
    if not hit:
        return 0, float("nan")
    rng = np.random.default_rng(0)
    return len(hit), float(np.mean([rng.choice(h, n_star, replace=False).any() for h in hit for _ in range(draws)]))
