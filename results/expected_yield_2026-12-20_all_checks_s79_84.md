# How many planets should the search have found? - 2026-12-20

AI-assisted (Claude), daily task. Script: `scripts/33_expected_yield.py`. Counts only.

4,882 of 4,883 searched M dwarfs (the others have no radius or mass), 6,411 light curves. Planet frequencies: Dressing & Charbonneau 2015 (Kepler M dwarfs), 0.5-4 Earth radii, periods 0.5-200 days. Larger planets and longer periods are not included.

## Expected number of planets

`crossing`: planets that cross their star at least once in searched data. `found`: at least one transit above the score cut that also passes the light-curve and pixel checks. Transits shorter than 1.5 hours are counted as never found.

| transits in our data | crossing | found, score >= 0.97 | found, score >= 0.9 |
|---|---|---|---|
| 1 | 68.0 | 2.06 (1.75-2.42) | 4.14 (3.58-4.81) |
| 2 | 48.7 | 1.01 (0.86-1.17) | 2.39 (2.05-2.75) |
| 3+ | 197.3 | 1.48 (1.28-1.72) | 4.09 (3.55-4.70) |

Median, and in brackets the 68% range, over the errors of the planet frequencies alone.

## Check against the planets already known

Catalogued planets and open candidates (ExoFOP) up to 4 Earth radii on the same stars, by how many of their predicted transits fall in our data. The checks are not applied here. TESS chose many of these stars because a planet was already suspected, so this number can be higher than for stars picked at random.

| transits in our data | known | found, score >= 0.97 | found, score >= 0.9 |
|---|---|---|---|
| 1 | 2 | 0 | 0 |
| 2 | 6 | 0 | 1 |
| 3+ | 62 | 2 | 7 |

One or two transits (what this project looks for):

| score cut | expected, all planets | already known among the found |
|---|---|---|
| 0.97 | 3.1 (2.7-3.5) | 0 |
| 0.9 | 6.5 (5.7-7.4) | 1 |

## Where they would be (one or two transits, first score cut)

| radius (Earth) | 0.5-1.7 d | 1.7-5.5 d | 5.5-18.2 d | 18.2-60.3 d | 60.3-200 d |
|---|---|---|---|---|---|
| 0.5-1 | 0.000 | 0.000 | 0.002 | 0.005 | 0.000 |
| 1-1.5 | 0.000 | 0.000 | 0.027 | 0.050 | 0.030 |
| 1.5-2 | 0.000 | 0.000 | 0.105 | 0.223 | 0.063 |
| 2-2.5 | 0.000 | 0.000 | 0.241 | 0.508 | 0.106 |
| 2.5-3 | 0.000 | 0.000 | 0.230 | 0.447 | 0.069 |
| 3-3.5 | 0.000 | 0.001 | 0.162 | 0.173 | 0.035 |
| 3.5-4 | 0.000 | 0.001 | 0.082 | 0.052 | 0.012 |

## Inputs

| transit SNR | found, score >= 0.97 | found, score >= 0.9 | passes the checks |
|---|---|---|---|
| 0-2 | 0.00 | 0.00 | 0.80 |
| 2-4 | 0.00 | 0.01 | 0.80 |
| 4-5.5 | 0.01 | 0.10 | 0.80 |
| 5.5-7 | 0.04 | 0.23 | 0.80 |
| 7-10 | 0.26 | 0.56 | 0.89 |
| 10-15 | 0.63 | 0.87 | 0.92 |
| 15-25 | 0.76 | 0.91 | 0.92 |
| 25-inf | 0.93 | 0.97 | 0.91 |

Median noise per 10-minute point: 7.0 parts per thousand. Central transits are 1.19 x (Rp/Rs)^2 deep. The share that passes the checks is measured on artificial planets that the search found, with all checks (`scripts/47_full_chain_injection.py`).
