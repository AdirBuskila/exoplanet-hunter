# How many planets should the search have found? - 2026-12-17

AI-assisted (Claude), daily task. Script: `scripts/33_expected_yield.py`. Counts only.

10,738 of 10,740 searched M dwarfs (the others have no radius or mass), 17,268 light curves. Planet frequencies: Dressing & Charbonneau 2015 (Kepler M dwarfs), 0.5-4 Earth radii, periods 0.5-200 days. Larger planets and longer periods are not included.

## Expected number of planets

`crossing`: planets that cross their star at least once in searched data. `found`: at least one transit above the score cut that also passes the light-curve and pixel checks. Transits shorter than 1.5 hours are counted as never found.

| transits in our data | crossing | found, score >= 0.96 | found, score >= 0.9 |
|---|---|---|---|
| 1 | 136.0 | 2.07 (1.78-2.39) | 3.20 (2.77-3.69) |
| 2 | 104.4 | 1.64 (1.44-1.86) | 2.41 (2.12-2.72) |
| 3+ | 502.1 | 3.92 (3.42-4.50) | 5.88 (5.17-6.70) |

Median, and in brackets the 68% range, over the errors of the planet frequencies alone.

## Check against the planets already known

Catalogued planets and open candidates (ExoFOP) up to 4 Earth radii on the same stars, by how many of their predicted transits fall in our data. The checks are not applied here. TESS chose many of these stars because a planet was already suspected, so this number can be higher than for stars picked at random.

| transits in our data | known | found, score >= 0.96 | found, score >= 0.9 |
|---|---|---|---|
| 1 | 4 | 0 | 3 |
| 2 | 5 | 2 | 2 |
| 3+ | 49 | 3 | 7 |

One or two transits (what this project looks for):

| score cut | expected, all planets | already known among the found |
|---|---|---|
| 0.96 | 3.7 (3.3-4.2) | 2 |
| 0.9 | 5.6 (4.9-6.4) | 5 |

## Where they would be (one or two transits, first score cut)

| radius (Earth) | 0.5-1.7 d | 1.7-5.5 d | 5.5-18.2 d | 18.2-60.3 d | 60.3-200 d |
|---|---|---|---|---|---|
| 0.5-1 | 0.000 | 0.000 | 0.010 | 0.012 | 0.000 |
| 1-1.5 | 0.000 | 0.000 | 0.040 | 0.102 | 0.054 |
| 1.5-2 | 0.000 | 0.000 | 0.128 | 0.395 | 0.105 |
| 2-2.5 | 0.000 | 0.000 | 0.236 | 0.718 | 0.148 |
| 2.5-3 | 0.000 | 0.000 | 0.188 | 0.522 | 0.086 |
| 3-3.5 | 0.000 | 0.000 | 0.115 | 0.180 | 0.043 |
| 3.5-4 | 0.000 | 0.000 | 0.056 | 0.053 | 0.015 |

## Inputs

| transit SNR | found, score >= 0.96 | found, score >= 0.9 | passes the checks |
|---|---|---|---|
| 0-2 | 0.00 | 0.00 | 0.80 |
| 2-4 | 0.01 | 0.03 | 0.80 |
| 4-5.5 | 0.04 | 0.10 | 0.80 |
| 5.5-7 | 0.12 | 0.29 | 0.80 |
| 7-10 | 0.33 | 0.56 | 0.89 |
| 10-15 | 0.62 | 0.83 | 0.92 |
| 15-25 | 0.71 | 0.90 | 0.92 |
| 25-inf | 0.84 | 0.96 | 0.91 |

Median noise per 10-minute point: 16.0 parts per thousand. Central transits are 1.19 x (Rp/Rs)^2 deep. The share that passes the checks is measured on artificial planets that the search found, with all checks (`scripts/47_full_chain_injection.py`).
