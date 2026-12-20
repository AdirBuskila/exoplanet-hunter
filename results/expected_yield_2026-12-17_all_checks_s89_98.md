# How many planets should the search have found? - 2026-12-17

AI-assisted (Claude), daily task. Script: `scripts/33_expected_yield.py`. Counts only.

9,123 of 9,125 searched M dwarfs (the others have no radius or mass), 14,809 light curves. Planet frequencies: Dressing & Charbonneau 2015 (Kepler M dwarfs), 0.5-4 Earth radii, periods 0.5-200 days. Larger planets and longer periods are not included.

## Expected number of planets

`crossing`: planets that cross their star at least once in searched data. `found`: at least one transit above the score cut that also passes the light-curve and pixel checks. Transits shorter than 1.5 hours are counted as never found.

| transits in our data | crossing | found, score >= 0.97 | found, score >= 0.9 |
|---|---|---|---|
| 1 | 96.1 | 3.82 (3.29-4.38) | 6.36 (5.55-7.25) |
| 2 | 76.5 | 2.56 (2.27-2.88) | 4.70 (4.21-5.25) |
| 3+ | 477.9 | 7.45 (6.58-8.42) | 15.00 (13.34-16.77) |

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
| 0.97 | 6.4 (5.6-7.2) | 3 |
| 0.9 | 11.1 (9.8-12.5) | 5 |

## Where they would be (one or two transits, first score cut)

| radius (Earth) | 0.5-1.7 d | 1.7-5.5 d | 5.5-18.2 d | 18.2-60.3 d | 60.3-200 d |
|---|---|---|---|---|---|
| 0.5-1 | 0.000 | 0.000 | 0.006 | 0.010 | 0.000 |
| 1-1.5 | 0.000 | 0.000 | 0.089 | 0.195 | 0.121 |
| 1.5-2 | 0.000 | 0.000 | 0.290 | 0.743 | 0.232 |
| 2-2.5 | 0.000 | 0.001 | 0.389 | 1.211 | 0.326 |
| 2.5-3 | 0.000 | 0.000 | 0.250 | 0.836 | 0.194 |
| 3-3.5 | 0.000 | 0.000 | 0.127 | 0.266 | 0.091 |
| 3.5-4 | 0.000 | 0.000 | 0.053 | 0.074 | 0.031 |

## Inputs

| transit SNR | found, score >= 0.97 | found, score >= 0.9 | passes the checks |
|---|---|---|---|
| 0-2 | 0.00 | 0.00 | 0.80 |
| 2-4 | 0.00 | 0.02 | 0.80 |
| 4-5.5 | 0.02 | 0.10 | 0.80 |
| 5.5-7 | 0.08 | 0.27 | 0.80 |
| 7-10 | 0.30 | 0.57 | 0.89 |
| 10-15 | 0.61 | 0.82 | 0.92 |
| 15-25 | 0.73 | 0.88 | 0.92 |
| 25-inf | 0.90 | 0.96 | 0.91 |

Median noise per 10-minute point: 5.8 parts per thousand. Central transits are 1.19 x (Rp/Rs)^2 deep. The share that passes the checks is measured on artificial planets that the search found, with all checks (`scripts/47_full_chain_injection.py`).
