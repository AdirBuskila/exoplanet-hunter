# How many planets should the search have found? - 2026-12-16

AI-assisted (Claude), daily task. Script: `scripts/33_expected_yield.py`. Counts only.

10,738 of 10,740 searched M dwarfs (the others have no radius or mass), 17,268 light curves. Planet frequencies: Dressing & Charbonneau 2015 (Kepler M dwarfs), 0.5-4 Earth radii, periods 0.5-200 days. Larger planets and longer periods are not included.

## Expected number of planets

`crossing`: planets that cross their star at least once in searched data. `found`: at least one transit above the score cut that also passes the light-curve checks.

| transits in our data | crossing | found, score >= 0.96 | found, score >= 0.9 | found, score >= 0.7 | found, score >= 0.5 |
|---|---|---|---|---|---|
| 1 | 136.0 | 2.14 (1.84-2.46) | 3.27 (2.82-3.76) | 4.62 (4.03-5.29) | 6.91 (6.09-7.83) |
| 2 | 104.4 | 1.78 (1.56-2.01) | 2.59 (2.28-2.92) | 3.71 (3.29-4.17) | 6.26 (5.61-6.95) |
| 3+ | 502.2 | 5.74 (5.02-6.55) | 8.87 (7.82-10.02) | 12.93 (11.45-14.52) | 38.88 (35.54-42.52) |

Median, and in brackets the 68% range, over the errors of the planet frequencies alone.

## Check against the planets already known

Catalogued planets and open candidates (ExoFOP) up to 4 Earth radii on the same stars, by how many of their predicted transits fall in our data. The checks are not applied here. TESS chose many of these stars because a planet was already suspected, so this number can be higher than for stars picked at random.

| transits in our data | known | found, score >= 0.96 | found, score >= 0.9 | found, score >= 0.7 | found, score >= 0.5 |
|---|---|---|---|---|---|
| 1 | 4 | 0 | 3 | 4 | 4 |
| 2 | 5 | 2 | 2 | 2 | 2 |
| 3+ | 49 | 3 | 7 | 17 | 28 |

One or two transits (what this project looks for):

| score cut | expected, all planets | already known among the found |
|---|---|---|
| 0.96 | 3.9 (3.4-4.4) | 2 |
| 0.9 | 5.8 (5.2-6.6) | 5 |
| 0.7 | 8.3 (7.4-9.4) | 6 |
| 0.5 | 13.2 (11.8-14.7) | 6 |

## Where they would be (one or two transits, first score cut)

| radius (Earth) | 0.5-1.7 d | 1.7-5.5 d | 5.5-18.2 d | 18.2-60.3 d | 60.3-200 d |
|---|---|---|---|---|---|
| 0.5-1 | 0.000 | 0.000 | 0.011 | 0.011 | 0.000 |
| 1-1.5 | 0.000 | 0.000 | 0.048 | 0.097 | 0.053 |
| 1.5-2 | 0.000 | 0.001 | 0.151 | 0.392 | 0.102 |
| 2-2.5 | 0.000 | 0.001 | 0.283 | 0.735 | 0.150 |
| 2.5-3 | 0.000 | 0.001 | 0.222 | 0.540 | 0.088 |
| 3-3.5 | 0.000 | 0.001 | 0.136 | 0.186 | 0.043 |
| 3.5-4 | 0.000 | 0.001 | 0.064 | 0.054 | 0.016 |

## Inputs

| transit SNR | found, score >= 0.96 | found, score >= 0.9 | found, score >= 0.7 | found, score >= 0.5 | passes the checks |
|---|---|---|---|---|---|
| 0-2 | 0.00 | 0.00 | 0.00 | 0.01 | 0.75 |
| 2-4 | 0.01 | 0.03 | 0.08 | 0.19 | 0.75 |
| 4-5.5 | 0.04 | 0.10 | 0.25 | 0.47 | 0.75 |
| 5.5-7 | 0.12 | 0.29 | 0.51 | 0.71 | 0.75 |
| 7-10 | 0.33 | 0.56 | 0.75 | 0.84 | 0.75 |
| 10-15 | 0.62 | 0.83 | 0.90 | 0.94 | 0.91 |
| 15-25 | 0.71 | 0.90 | 0.93 | 0.94 | 0.98 |
| 25-inf | 0.84 | 0.96 | 0.97 | 0.97 | 0.98 |

Median noise per 10-minute point: 16.0 parts per thousand. Central transits are 1.19 x (Rp/Rs)^2 deep. The share that passes the checks was not measured below SNR 7; the value at 7-10 is used there, which is probably too high.
