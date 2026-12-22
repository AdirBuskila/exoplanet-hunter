# How many planets should the search have found? - 2026-12-22

AI-assisted (Claude), daily task. Script: `scripts/33_expected_yield.py`. Counts only.

1,606 of 1,606 searched M dwarfs (the others have no radius or mass), 2,116 light curves. Planet frequencies: Dressing & Charbonneau 2015 (Kepler M dwarfs), 0.5-4 Earth radii, periods 0.5-200 days. Larger planets and longer periods are not included.

## Expected number of planets

`crossing`: planets that cross their star at least once in searched data. `found`: at least one transit above the score cut that also passes the light-curve and pixel checks. Transits shorter than 1.5 hours are counted as never found.

| transits in our data | crossing | found, score >= 0.96 | found, score >= 0.9 |
|---|---|---|---|
| 1 | 23.7 | 0.59 (0.52-0.68) | 0.88 (0.78-1.01) |
| 2 | 16.3 | 0.35 (0.31-0.40) | 0.50 (0.44-0.56) |
| 3+ | 59.0 | 0.59 (0.51-0.67) | 0.75 (0.65-0.85) |

Median, and in brackets the 68% range, over the errors of the planet frequencies alone.

## Check against the planets already known

Catalogued planets and open candidates (ExoFOP) up to 4 Earth radii on the same stars, by how many of their predicted transits fall in our data. The checks are not applied here. TESS chose many of these stars because a planet was already suspected, so this number can be higher than for stars picked at random.

| transits in our data | known | found, score >= 0.96 | found, score >= 0.9 |
|---|---|---|---|
| 1 | 7 | 2 | 2 |
| 2 | 3 | 0 | 0 |
| 3+ | 50 | 1 | 3 |

One or two transits (what this project looks for):

| score cut | expected, all planets | already known among the found |
|---|---|---|
| 0.96 | 0.9 (0.8-1.1) | 2 |
| 0.9 | 1.4 (1.2-1.6) | 2 |

## Where they would be (one or two transits, first score cut)

| radius (Earth) | 0.5-1.7 d | 1.7-5.5 d | 5.5-18.2 d | 18.2-60.3 d | 60.3-200 d |
|---|---|---|---|---|---|
| 0.5-1 | 0.000 | 0.000 | 0.001 | 0.002 | 0.000 |
| 1-1.5 | 0.000 | 0.000 | 0.018 | 0.026 | 0.012 |
| 1.5-2 | 0.000 | 0.000 | 0.054 | 0.092 | 0.022 |
| 2-2.5 | 0.000 | 0.001 | 0.096 | 0.165 | 0.031 |
| 2.5-3 | 0.000 | 0.001 | 0.069 | 0.117 | 0.017 |
| 3-3.5 | 0.000 | 0.001 | 0.036 | 0.036 | 0.008 |
| 3.5-4 | 0.000 | 0.000 | 0.015 | 0.010 | 0.003 |

## Inputs

| transit SNR | found, score >= 0.96 | found, score >= 0.9 | passes the checks |
|---|---|---|---|
| 0-2 | 0.00 | 0.00 | 0.80 |
| 2-4 | 0.00 | 0.02 | 0.80 |
| 4-5.5 | 0.03 | 0.06 | 0.80 |
| 5.5-7 | 0.09 | 0.22 | 0.80 |
| 7-10 | 0.36 | 0.55 | 0.89 |
| 10-15 | 0.70 | 0.83 | 0.92 |
| 15-25 | 0.77 | 0.88 | 0.92 |
| 25-inf | 0.91 | 0.95 | 0.91 |

Median noise per 10-minute point: 11.8 parts per thousand. Central transits are 1.19 x (Rp/Rs)^2 deep. The share that passes the checks is measured on artificial planets that the search found, with all checks (`scripts/47_full_chain_injection.py`).
