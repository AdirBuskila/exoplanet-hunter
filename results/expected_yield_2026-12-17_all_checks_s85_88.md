# How many planets should the search have found? - 2026-12-17

AI-assisted (Claude), daily task. Script: `scripts/33_expected_yield.py`. Counts only.

4,765 of 4,765 searched M dwarfs (the others have no radius or mass), 6,944 light curves. Planet frequencies: Dressing & Charbonneau 2015 (Kepler M dwarfs), 0.5-4 Earth radii, periods 0.5-200 days. Larger planets and longer periods are not included.

## Expected number of planets

`crossing`: planets that cross their star at least once in searched data. `found`: at least one transit above the score cut that also passes the light-curve and pixel checks. Transits shorter than 1.5 hours are counted as never found.

| transits in our data | crossing | found, score >= 0.93 | found, score >= 0.9 |
|---|---|---|---|
| 1 | 61.2 | 3.40 (2.92-3.95) | 3.92 (3.37-4.54) |
| 2 | 44.6 | 2.50 (2.17-2.86) | 2.93 (2.55-3.34) |
| 3+ | 204.5 | 5.69 (4.89-6.59) | 6.64 (5.73-7.67) |

Median, and in brackets the 68% range, over the errors of the planet frequencies alone.

## Check against the planets already known

Catalogued planets and open candidates (ExoFOP) up to 4 Earth radii on the same stars, by how many of their predicted transits fall in our data. The checks are not applied here. TESS chose many of these stars because a planet was already suspected, so this number can be higher than for stars picked at random.

| transits in our data | known | found, score >= 0.93 | found, score >= 0.9 |
|---|---|---|---|
| 1 | 10 | 0 | 0 |
| 2 | 11 | 2 | 3 |
| 3+ | 77 | 2 | 3 |

One or two transits (what this project looks for):

| score cut | expected, all planets | already known among the found |
|---|---|---|
| 0.93 | 5.9 (5.1-6.8) | 2 |
| 0.9 | 6.8 (6.0-7.8) | 3 |

## Where they would be (one or two transits, first score cut)

| radius (Earth) | 0.5-1.7 d | 1.7-5.5 d | 5.5-18.2 d | 18.2-60.3 d | 60.3-200 d |
|---|---|---|---|---|---|
| 0.5-1 | 0.000 | 0.000 | 0.023 | 0.018 | 0.000 |
| 1-1.5 | 0.000 | 0.000 | 0.089 | 0.139 | 0.054 |
| 1.5-2 | 0.000 | 0.001 | 0.236 | 0.576 | 0.122 |
| 2-2.5 | 0.000 | 0.001 | 0.375 | 1.188 | 0.195 |
| 2.5-3 | 0.000 | 0.001 | 0.286 | 0.941 | 0.124 |
| 3-3.5 | 0.000 | 0.001 | 0.174 | 0.323 | 0.060 |
| 3.5-4 | 0.000 | 0.001 | 0.078 | 0.089 | 0.020 |

## Inputs

| transit SNR | found, score >= 0.93 | found, score >= 0.9 | passes the checks |
|---|---|---|---|
| 0-2 | 0.00 | 0.00 | 0.80 |
| 2-4 | 0.00 | 0.01 | 0.80 |
| 4-5.5 | 0.07 | 0.11 | 0.80 |
| 5.5-7 | 0.21 | 0.27 | 0.80 |
| 7-10 | 0.50 | 0.59 | 0.89 |
| 10-15 | 0.75 | 0.79 | 0.92 |
| 15-25 | 0.87 | 0.89 | 0.92 |
| 25-inf | 0.95 | 0.96 | 0.91 |

Median noise per 10-minute point: 4.9 parts per thousand. Central transits are 1.19 x (Rp/Rs)^2 deep. The share that passes the checks is measured on artificial planets that the search found, with all checks (`scripts/47_full_chain_injection.py`).
