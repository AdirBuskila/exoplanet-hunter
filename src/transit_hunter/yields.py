# AI-assisted (Claude): how many real planets should the search have found? Daily task, 16 Dec 2026.
"""Expected yield of the search.

If planets around our M dwarfs are as common as around the M dwarfs watched by the Kepler telescope, how many of them
(1) cross their star as seen from Earth, (2) do so while TESS watched, and (3) are found by our search and pass the checks?

Occurrence: Dressing & Charbonneau 2015 (arXiv:1501.01623), Table 4, first set: planets per 100 M dwarfs in cells of planet
radius (0.5-4 Earth radii) and period (0.5-200 days). Two cells have only an upper limit that matters here (1-1.5 R_earth at
5.5-18.2 d, 3.5-4 R_earth at 60-200 d); their value is the paper's Table 5 total of the row minus the other cells. Larger planets and
longer periods are NOT in the table, so they are not in the result either.

Method: for every star and every cell, random planets (log-uniform radius and period inside the cell, random orientation,
random phase, circular orbit). Each carries the weight rate / number drawn. A planet crosses the star if its impact
parameter a/Rs * cos(i) is below 1 + Rp/Rs. Each crossing that falls in a searched light curve gets
SNR = depth / noise * sqrt(points in transit), with the noise of that light curve, and is found with the probability
measured on the search's own injected transits of that SNR and length (score cut included), times the share that passes the checks.
"""
from __future__ import annotations

import numpy as np

from .inject import A_RS_EARTH, R_EARTH_PER_RSUN

PERIOD_EDGES = np.array([0.5, 1.7, 5.5, 18.2, 60.3, 200.0])
RADIUS_EDGES = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
# rows = radius, columns = period; planets per 100 stars. nan error = limit only.
RATE = np.array([[1.92, 9.88, 23.06, 17.75, 0.0],
                 [1.83, 9.18, 23.95, 23.08, 30.70],
                 [0.33, 3.70, 20.06, 26.73, 18.90],
                 [0.00, 2.25, 15.69, 23.65, 14.12],
                 [0.00, 1.19, 6.54, 10.42, 5.30],
                 [0.00, 0.58, 2.55, 2.44, 1.83],
                 [0.00, 0.36, 0.87, 0.53, 0.51]])
RATE_UP = np.array([[1.01, 3.45, 8.29, 13.34, 0.0],
                    [0.87, 2.62, 8.29, 9.38, 26.67],
                    [0.46, 1.82, 5.45, 8.99, 14.67],
                    [0.13, 1.57, 4.91, 8.81, 11.55],
                    [0.11, 1.21, 3.51, 6.68, 7.85],
                    [0.11, 0.91, 2.41, 4.14, 5.32],
                    [0.11, 0.72, 1.65, 2.31, 2.20]])
RATE_DOWN = np.array([[0.64, 2.46, 5.57, 6.54, 0.0],
                      [0.58, 1.98, 5.57, 6.02, 10.54],
                      [0.16, 1.18, 4.04, 6.08, 6.99],
                      [0.0, 0.88, 3.55, 5.83, 5.51],
                      [0.0, 0.54, 2.18, 3.74, 2.52],
                      [0.0, 0.29, 1.13, 1.19, 0.80],
                      [0.0, 0.18, 0.43, 0.17, 0.51]])


def duration_days(period, a_rs, k, b):
    """Full length of a central-orbit transit (first to last contact), circular orbit."""
    sin_i = np.sqrt(np.clip(1 - (b / a_rs) ** 2, 1e-9, 1))
    return period / np.pi * np.arcsin(np.clip(np.sqrt(np.clip((1 + k) ** 2 - b ** 2, 0, None)) / (a_rs * sin_i), 0, 1))


def draw_cell(rng, r_lo, r_hi, p_lo, p_hi, r_star, rho_star, n: int):
    """n random planets per star of one cell. Returns the crossing ones: star index, period, Rp/Rs, b, duration.
    The orientation is drawn only among crossing orbits and the chance of crossing is returned as a weight."""
    star = np.repeat(np.arange(len(r_star)), n)
    period = np.exp(rng.uniform(np.log(p_lo), np.log(p_hi), star.size))
    k = np.exp(rng.uniform(np.log(r_lo), np.log(r_hi), star.size)) * R_EARTH_PER_RSUN / r_star[star]
    a_rs = A_RS_EARTH * period ** (2 / 3) * rho_star[star] ** (1 / 3)
    crossing = np.clip((1 + k) / a_rs, 0, 1)            # chance that a random orbit crosses the star
    b = rng.uniform(0, 1, star.size) * (1 + k)
    return star, period, k, b, duration_days(period, a_rs, k, b), crossing


def curve(snr, edges, values):
    """Step function: value of the bin each snr falls in (edges has one more entry than values)."""
    i = np.clip(np.searchsorted(edges, snr, side="right") - 1, 0, len(values) - 1)
    return np.asarray(values)[i]


def expected_by_cell(stars, lcs, found_at, rng, n: int = 20, depth_factor: float = 1.0, min_duration_d: float = 0.0,
                     points_per_day: float = 144.0) -> dict:
    """Expected number of planets PER UNIT RATE (1 planet per star in the cell) with exactly 1, exactly 2 and 3+ transits in
    searched data (`seen_*`), and how many of them have at least one transit found (`found_*`).

    stars: dict of arrays r_star (Rsun), rho (solar). lcs: dict of arrays star (index), t0, t1 (days), frac (searched part),
    sigma (noise per point). found_at(snr, duration in days) -> probability that one
    transit is found and passes the checks. Transits shorter than
    min_duration_d are never found (the search drops them)."""
    nr, np_ = len(RADIUS_EDGES) - 1, len(PERIOD_EDGES) - 1
    out = {f"{a}_{c}": np.zeros((nr, np_)) for a in ("seen", "found") for c in ("1", "2", "3+")}
    order = np.argsort(lcs["star"], kind="stable")
    lc = {k: np.asarray(v)[order] for k, v in lcs.items()}
    first = np.searchsorted(lc["star"], np.arange(len(stars["r_star"])))
    count = np.bincount(lc["star"], minlength=len(stars["r_star"]))
    for i in range(nr):
        for j in range(np_):
            star, period, k, b, dur, w = draw_cell(rng, *RADIUS_EDGES[i:i + 2], *PERIOD_EDGES[j:j + 2], stars["r_star"],
                                                   stars["rho"], n)
            phase = rng.uniform(0, 1, star.size) * period
            depth = k ** 2 * depth_factor * np.clip((1 + k - b) / (2 * k), 0, 1)     # grazing transits are shallower
            n_seen, miss = np.zeros(star.size, int), np.ones(star.size)
            for m in range(count.max()):
                has = count[star] > m
                row = first[star] + np.minimum(m, np.maximum(count[star] - 1, 0))
                # how many transits fall between t0 and t1, and how many of those in searched data
                n_in = np.where(has, np.floor((lc["t1"][row] - phase) / period) - np.floor((lc["t0"][row] - phase) / period), 0)
                n_obs = rng.binomial(n_in.astype(int), lc["frac"][row])
                snr = depth / lc["sigma"][row] * np.sqrt(np.maximum(dur * points_per_day, 1))
                p = np.where(dur >= min_duration_d, found_at(snr, dur), 0.0)
                n_seen += n_obs
                miss *= (1 - p) ** n_obs
            for name, sel in (("1", n_seen == 1), ("2", n_seen == 2), ("3+", n_seen >= 3)):
                out[f"seen_{name}"][i, j] = w[sel].sum() / n
                out[f"found_{name}"][i, j] = (w * (1 - miss))[sel].sum() / n
    return out


def draw_rates(rng, n: int) -> np.ndarray:
    """n random occurrence tables (planets per star): split-normal around the published values, never negative."""
    z = rng.normal(size=(n, *RATE.shape))
    return np.clip(RATE + np.where(z > 0, z * RATE_UP, z * RATE_DOWN), 0, None) / 100
