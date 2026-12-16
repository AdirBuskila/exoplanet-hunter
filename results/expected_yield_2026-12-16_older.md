# How many planets should the search have found? - 2026-12-16

AI-assisted (Claude), daily task. Script: `scripts/33_expected_yield.py`. Counts only.

9,123 of 9,125 searched M dwarfs (the others have no radius or mass), 14,809 light curves. Planet frequencies: Dressing & Charbonneau 2015 (Kepler M dwarfs), 0.5-4 Earth radii, periods 0.5-200 days. Larger planets and longer periods are not included.

## Expected number of planets

`crossing`: planets that cross their star at least once in searched data. `found`: at least one transit above the score cut that also passes the light-curve checks.

| transits in our data | crossing | found, score >= 0.97 | found, score >= 0.9 |
|---|---|---|---|
| 1 | 96.1 | 3.92 (3.38-4.49) | 6.62 (5.78-7.54) |
| 2 | 76.6 | 2.66 (2.35-2.98) | 5.18 (4.62-5.77) |
| 3+ | 477.9 | 10.41 (9.22-11.70) | 22.33 (19.89-24.96) |

Median, and in brackets the 68% range, over the errors of the planet frequencies alone.

## Check against the planets already known

Catalogued planets and open candidates (ExoFOP) up to 4 Earth radii on the same stars, by how many of their predicted transits fall in our data. The checks are not applied here. TESS chose many of these stars because a planet was already suspected, so this number can be higher than for stars picked at random.

| transits in our data | known | found, score >= 0.97 | found, score >= 0.9 |
|---|---|---|---|
| 1 | 3 | 1 | 1 |
| 2 | 5 | 2 | 4 |
| 3+ | 94 | 5 | 16 |

One or two transits (what this project looks for):

| score cut | expected, all planets | already known among the found |
|---|---|---|
| 0.97 | 6.6 (5.8-7.5) | 3 |
| 0.9 | 11.8 (10.5-13.3) | 5 |

## Where they would be (one or two transits, first score cut)

| radius (Earth) | 0.5-1.7 d | 1.7-5.5 d | 5.5-18.2 d | 18.2-60.3 d | 60.3-200 d |
|---|---|---|---|---|---|
| 0.5-1 | 0.000 | 0.000 | 0.006 | 0.009 | 0.000 |
| 1-1.5 | 0.000 | 0.000 | 0.095 | 0.188 | 0.116 |
| 1.5-2 | 0.000 | 0.001 | 0.291 | 0.745 | 0.225 |
| 2-2.5 | 0.000 | 0.001 | 0.426 | 1.257 | 0.330 |
| 2.5-3 | 0.000 | 0.001 | 0.276 | 0.861 | 0.196 |
| 3-3.5 | 0.000 | 0.001 | 0.145 | 0.273 | 0.092 |
| 3.5-4 | 0.000 | 0.001 | 0.061 | 0.076 | 0.033 |

## Inputs

| transit SNR | found, score >= 0.97 | found, score >= 0.9 | passes the checks |
|---|---|---|---|
| 0-2 | 0.00 | 0.00 | 0.75 |
| 2-4 | 0.00 | 0.02 | 0.75 |
| 4-5.5 | 0.02 | 0.10 | 0.75 |
| 5.5-7 | 0.08 | 0.27 | 0.75 |
| 7-10 | 0.30 | 0.57 | 0.75 |
| 10-15 | 0.61 | 0.82 | 0.91 |
| 15-25 | 0.73 | 0.88 | 0.98 |
| 25-inf | 0.90 | 0.96 | 0.98 |

Median noise per 10-minute point: 5.8 parts per thousand. Central transits are 1.19 x (Rp/Rs)^2 deep. The share that passes the checks was not measured below SNR 7; the value at 7-10 is used there, which is probably too high.
