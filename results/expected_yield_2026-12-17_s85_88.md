# How many planets should the search have found? - 2026-12-17

AI-assisted (Claude), daily task. Script: `scripts/33_expected_yield.py`. Counts only.

4,765 of 4,765 searched M dwarfs (the others have no radius or mass), 6,944 light curves. Planet frequencies: Dressing & Charbonneau 2015 (Kepler M dwarfs), 0.5-4 Earth radii, periods 0.5-200 days. Larger planets and longer periods are not included.

## Expected number of planets

`crossing`: planets that cross their star at least once in searched data. `found`: at least one transit above the score cut that also passes the light-curve checks.

| transits in our data | crossing | found, score >= 0.93 | found, score >= 0.9 |
|---|---|---|---|
| 1 | 61.1 | 3.42 (2.93-3.97) | 3.93 (3.39-4.55) |
| 2 | 44.8 | 2.64 (2.29-3.01) | 3.09 (2.71-3.52) |
| 3+ | 204.4 | 8.60 (7.40-9.87) | 9.75 (8.44-11.18) |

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
| 0.93 | 6.1 (5.3-6.9) | 2 |
| 0.9 | 7.0 (6.2-8.0) | 3 |

## Where they would be (one or two transits, first score cut)

| radius (Earth) | 0.5-1.7 d | 1.7-5.5 d | 5.5-18.2 d | 18.2-60.3 d | 60.3-200 d |
|---|---|---|---|---|---|
| 0.5-1 | 0.000 | 0.000 | 0.021 | 0.017 | 0.000 |
| 1-1.5 | 0.000 | 0.000 | 0.089 | 0.132 | 0.051 |
| 1.5-2 | 0.000 | 0.001 | 0.267 | 0.576 | 0.114 |
| 2-2.5 | 0.000 | 0.002 | 0.441 | 1.175 | 0.190 |
| 2.5-3 | 0.000 | 0.002 | 0.324 | 0.945 | 0.124 |
| 3-3.5 | 0.000 | 0.002 | 0.192 | 0.327 | 0.060 |
| 3.5-4 | 0.000 | 0.002 | 0.087 | 0.091 | 0.021 |

## Inputs

| transit SNR | found, score >= 0.93 | found, score >= 0.9 | passes the checks |
|---|---|---|---|
| 0-2 | 0.00 | 0.00 | 0.75 |
| 2-4 | 0.00 | 0.01 | 0.75 |
| 4-5.5 | 0.07 | 0.11 | 0.75 |
| 5.5-7 | 0.21 | 0.27 | 0.75 |
| 7-10 | 0.50 | 0.59 | 0.75 |
| 10-15 | 0.75 | 0.79 | 0.91 |
| 15-25 | 0.87 | 0.89 | 0.98 |
| 25-inf | 0.95 | 0.96 | 0.98 |

Median noise per 10-minute point: 4.9 parts per thousand. Central transits are 1.19 x (Rp/Rs)^2 deep. The share that passes the checks was not measured below SNR 7; the value at 7-10 is used there, which is probably too high.
