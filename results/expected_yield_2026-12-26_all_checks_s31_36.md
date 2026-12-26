# How many planets should the search have found? - 2026-12-26

AI-assisted (Claude), daily task. Script: `scripts/33_expected_yield.py`. Counts only.

7,130 of 7,133 searched M dwarfs (the others have no radius or mass), 12,574 light curves. Planet frequencies: Dressing & Charbonneau 2015 (Kepler M dwarfs), 0.5-4 Earth radii, periods 0.5-200 days. Larger planets and longer periods are not included.

## Expected number of planets

`crossing`: planets that cross their star at least once in searched data. `found`: at least one transit above the score cut that also passes the light-curve and pixel checks. Transits shorter than 1.5 hours are counted as never found.

| transits in our data | crossing | found, score >= 0.95 | found, score >= 0.9 |
|---|---|---|---|
| 1 | 89.3 | 6.51 (5.58-7.56) | 8.91 (7.68-10.28) |
| 2 | 67.3 | 3.78 (3.32-4.28) | 5.50 (4.84-6.22) |
| 3+ | 329.1 | 8.55 (7.47-9.78) | 13.97 (12.35-15.80) |

Median, and in brackets the 68% range, over the errors of the planet frequencies alone.

## Check against the planets already known

Catalogued planets and open candidates (ExoFOP) up to 4 Earth radii on the same stars, by how many of their predicted transits fall in our data. The checks are not applied here. TESS chose many of these stars because a planet was already suspected, so this number can be higher than for stars picked at random.

| transits in our data | known | found, score >= 0.95 | found, score >= 0.9 |
|---|---|---|---|
| 1 | 4 | 2 | 2 |
| 2 | 7 | 2 | 3 |
| 3+ | 74 | 2 | 6 |

One or two transits (what this project looks for):

| score cut | expected, all planets | already known among the found |
|---|---|---|
| 0.95 | 10.3 (9.0-11.7) | 4 |
| 0.9 | 14.4 (12.7-16.3) | 5 |

## Where they would be (one or two transits, first score cut)

| radius (Earth) | 0.5-1.7 d | 1.7-5.5 d | 5.5-18.2 d | 18.2-60.3 d | 60.3-200 d |
|---|---|---|---|---|---|
| 0.5-1 | 0.000 | 0.000 | 0.004 | 0.007 | 0.000 |
| 1-1.5 | 0.000 | 0.000 | 0.093 | 0.180 | 0.114 |
| 1.5-2 | 0.000 | 0.000 | 0.408 | 0.939 | 0.284 |
| 2-2.5 | 0.000 | 0.000 | 0.833 | 1.945 | 0.459 |
| 2.5-3 | 0.000 | 0.000 | 0.635 | 1.432 | 0.274 |
| 3-3.5 | 0.000 | 0.000 | 0.372 | 0.468 | 0.127 |
| 3.5-4 | 0.000 | 0.000 | 0.169 | 0.129 | 0.042 |

## Inputs

| transit SNR | found, score >= 0.95 | found, score >= 0.9 | passes the checks |
|---|---|---|---|
| 0-2 | 0.00 | 0.00 | 0.80 |
| 2-4 | 0.00 | 0.01 | 0.80 |
| 4-5.5 | 0.03 | 0.08 | 0.80 |
| 5.5-7 | 0.12 | 0.23 | 0.80 |
| 7-10 | 0.36 | 0.54 | 0.89 |
| 10-15 | 0.70 | 0.82 | 0.92 |
| 15-25 | 0.84 | 0.90 | 0.92 |
| 25-inf | 0.94 | 0.96 | 0.91 |

Median noise per 10-minute point: 3.0 parts per thousand. Central transits are 1.19 x (Rp/Rs)^2 deep. The share that passes the checks is measured on artificial planets that the search found, with all checks (`scripts/47_full_chain_injection.py`).
