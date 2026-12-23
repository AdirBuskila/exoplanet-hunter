# How many planets should the search have found? - 2026-12-23

AI-assisted (Claude), daily task. Script: `scripts/33_expected_yield.py`. Counts only.

4,245 of 4,247 searched M dwarfs (the others have no radius or mass), 6,492 light curves. Planet frequencies: Dressing & Charbonneau 2015 (Kepler M dwarfs), 0.5-4 Earth radii, periods 0.5-200 days. Larger planets and longer periods are not included.

## Expected number of planets

`crossing`: planets that cross their star at least once in searched data. `found`: at least one transit above the score cut that also passes the light-curve and pixel checks. Transits shorter than 1.5 hours are counted as never found.

| transits in our data | crossing | found, score >= 0.97 | found, score >= 0.9 |
|---|---|---|---|
| 1 | 53.4 | 3.29 (2.82-3.83) | 5.94 (5.15-6.84) |
| 2 | 40.5 | 1.93 (1.68-2.21) | 3.94 (3.46-4.46) |
| 3+ | 191.3 | 3.22 (2.75-3.76) | 8.64 (7.56-9.88) |

Median, and in brackets the 68% range, over the errors of the planet frequencies alone.

## Check against the planets already known

Catalogued planets and open candidates (ExoFOP) up to 4 Earth radii on the same stars, by how many of their predicted transits fall in our data. The checks are not applied here. TESS chose many of these stars because a planet was already suspected, so this number can be higher than for stars picked at random.

| transits in our data | known | found, score >= 0.97 | found, score >= 0.9 |
|---|---|---|---|
| 1 | 3 | 0 | 1 |
| 2 | 13 | 0 | 2 |
| 3+ | 42 | 0 | 2 |

One or two transits (what this project looks for):

| score cut | expected, all planets | already known among the found |
|---|---|---|
| 0.97 | 5.2 (4.6-6.0) | 0 |
| 0.9 | 9.9 (8.7-11.2) | 3 |

## Where they would be (one or two transits, first score cut)

| radius (Earth) | 0.5-1.7 d | 1.7-5.5 d | 5.5-18.2 d | 18.2-60.3 d | 60.3-200 d |
|---|---|---|---|---|---|
| 0.5-1 | 0.000 | 0.000 | 0.002 | 0.003 | 0.000 |
| 1-1.5 | 0.000 | 0.000 | 0.040 | 0.080 | 0.045 |
| 1.5-2 | 0.000 | 0.000 | 0.189 | 0.461 | 0.119 |
| 2-2.5 | 0.000 | 0.000 | 0.402 | 1.009 | 0.204 |
| 2.5-3 | 0.000 | 0.000 | 0.323 | 0.793 | 0.127 |
| 3-3.5 | 0.000 | 0.000 | 0.193 | 0.270 | 0.061 |
| 3.5-4 | 0.000 | 0.000 | 0.091 | 0.076 | 0.021 |

## Inputs

| transit SNR | found, score >= 0.97 | found, score >= 0.9 | passes the checks |
|---|---|---|---|
| 0-2 | 0.00 | 0.00 | 0.80 |
| 2-4 | 0.00 | 0.01 | 0.80 |
| 4-5.5 | 0.03 | 0.08 | 0.80 |
| 5.5-7 | 0.04 | 0.21 | 0.80 |
| 7-10 | 0.22 | 0.52 | 0.89 |
| 10-15 | 0.53 | 0.80 | 0.92 |
| 15-25 | 0.75 | 0.88 | 0.92 |
| 25-inf | 0.91 | 0.96 | 0.91 |

Median noise per 10-minute point: 2.9 parts per thousand. Central transits are 1.19 x (Rp/Rs)^2 deep. The share that passes the checks is measured on artificial planets that the search found, with all checks (`scripts/47_full_chain_injection.py`).
