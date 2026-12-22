# How many planets should the search have found? - 2026-12-22

AI-assisted (Claude), daily task. Script: `scripts/33_expected_yield.py`. Counts only.

1,320 of 1,320 searched M dwarfs (the others have no radius or mass), 1,959 light curves. Planet frequencies: Dressing & Charbonneau 2015 (Kepler M dwarfs), 0.5-4 Earth radii, periods 0.5-200 days. Larger planets and longer periods are not included.

## Expected number of planets

`crossing`: planets that cross their star at least once in searched data. `found`: at least one transit above the score cut that also passes the light-curve and pixel checks. Transits shorter than 1.5 hours are counted as never found.

| transits in our data | crossing | found, score >= 0.91 | found, score >= 0.9 |
|---|---|---|---|
| 1 | 18.6 | 0.48 (0.43-0.55) | 0.51 (0.44-0.57) |
| 2 | 12.6 | 0.23 (0.20-0.26) | 0.24 (0.21-0.27) |
| 3+ | 47.3 | 0.36 (0.31-0.41) | 0.36 (0.32-0.41) |

Median, and in brackets the 68% range, over the errors of the planet frequencies alone.

## Check against the planets already known

Catalogued planets and open candidates (ExoFOP) up to 4 Earth radii on the same stars, by how many of their predicted transits fall in our data. The checks are not applied here. TESS chose many of these stars because a planet was already suspected, so this number can be higher than for stars picked at random.

| transits in our data | known | found, score >= 0.91 | found, score >= 0.9 |
|---|---|---|---|
| 1 | 4 | 0 | 0 |
| 2 | 2 | 0 | 0 |
| 3+ | 45 | 4 | 4 |

One or two transits (what this project looks for):

| score cut | expected, all planets | already known among the found |
|---|---|---|
| 0.91 | 0.7 (0.6-0.8) | 0 |
| 0.9 | 0.7 (0.7-0.8) | 0 |

## Where they would be (one or two transits, first score cut)

| radius (Earth) | 0.5-1.7 d | 1.7-5.5 d | 5.5-18.2 d | 18.2-60.3 d | 60.3-200 d |
|---|---|---|---|---|---|
| 0.5-1 | 0.000 | 0.000 | 0.001 | 0.001 | 0.000 |
| 1-1.5 | 0.000 | 0.000 | 0.015 | 0.019 | 0.011 |
| 1.5-2 | 0.000 | 0.000 | 0.042 | 0.073 | 0.016 |
| 2-2.5 | 0.000 | 0.001 | 0.066 | 0.127 | 0.023 |
| 2.5-3 | 0.000 | 0.001 | 0.048 | 0.087 | 0.012 |
| 3-3.5 | 0.000 | 0.001 | 0.028 | 0.027 | 0.005 |
| 3.5-4 | 0.000 | 0.000 | 0.013 | 0.008 | 0.002 |

## Inputs

| transit SNR | found, score >= 0.91 | found, score >= 0.9 | passes the checks |
|---|---|---|---|
| 0-2 | 0.00 | 0.00 | 0.80 |
| 2-4 | 0.01 | 0.01 | 0.80 |
| 4-5.5 | 0.05 | 0.06 | 0.80 |
| 5.5-7 | 0.17 | 0.17 | 0.80 |
| 7-10 | 0.43 | 0.47 | 0.89 |
| 10-15 | 0.74 | 0.74 | 0.92 |
| 15-25 | 0.84 | 0.84 | 0.92 |
| 25-inf | 0.93 | 0.93 | 0.91 |

Median noise per 10-minute point: 16.3 parts per thousand. Central transits are 1.19 x (Rp/Rs)^2 deep. The share that passes the checks is measured on artificial planets that the search found, with all checks (`scripts/47_full_chain_injection.py`).
