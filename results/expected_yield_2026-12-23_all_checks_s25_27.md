# How many planets should the search have found? - 2026-12-23

AI-assisted (Claude), daily task. Script: `scripts/33_expected_yield.py`. Counts only.

5,759 of 5,760 searched M dwarfs (the others have no radius or mass), 7,413 light curves. Planet frequencies: Dressing & Charbonneau 2015 (Kepler M dwarfs), 0.5-4 Earth radii, periods 0.5-200 days. Larger planets and longer periods are not included.

## Expected number of planets

`crossing`: planets that cross their star at least once in searched data. `found`: at least one transit above the score cut that also passes the light-curve and pixel checks. Transits shorter than 1.5 hours are counted as never found.

| transits in our data | crossing | found, score >= 0.92 | found, score >= 0.9 |
|---|---|---|---|
| 1 | 76.9 | 7.03 (5.99-8.22) | 7.80 (6.66-9.10) |
| 2 | 57.7 | 4.42 (3.83-5.07) | 4.97 (4.32-5.69) |
| 3+ | 251.3 | 7.78 (6.60-9.10) | 9.06 (7.75-10.56) |

Median, and in brackets the 68% range, over the errors of the planet frequencies alone.

## Check against the planets already known

Catalogued planets and open candidates (ExoFOP) up to 4 Earth radii on the same stars, by how many of their predicted transits fall in our data. The checks are not applied here. TESS chose many of these stars because a planet was already suspected, so this number can be higher than for stars picked at random.

| transits in our data | known | found, score >= 0.92 | found, score >= 0.9 |
|---|---|---|---|
| 1 | 11 | 0 | 0 |
| 2 | 8 | 0 | 0 |
| 3+ | 65 | 0 | 1 |

One or two transits (what this project looks for):

| score cut | expected, all planets | already known among the found |
|---|---|---|
| 0.92 | 11.5 (10.0-13.1) | 0 |
| 0.9 | 12.8 (11.2-14.6) | 0 |

## Where they would be (one or two transits, first score cut)

| radius (Earth) | 0.5-1.7 d | 1.7-5.5 d | 5.5-18.2 d | 18.2-60.3 d | 60.3-200 d |
|---|---|---|---|---|---|
| 0.5-1 | 0.000 | 0.000 | 0.007 | 0.009 | 0.000 |
| 1-1.5 | 0.000 | 0.000 | 0.126 | 0.184 | 0.072 |
| 1.5-2 | 0.000 | 0.000 | 0.479 | 0.936 | 0.186 |
| 2-2.5 | 0.000 | 0.000 | 1.010 | 2.168 | 0.337 |
| 2.5-3 | 0.000 | 0.000 | 0.829 | 1.769 | 0.218 |
| 3-3.5 | 0.000 | 0.000 | 0.491 | 0.606 | 0.102 |
| 3.5-4 | 0.000 | 0.000 | 0.218 | 0.163 | 0.034 |

## Inputs

| transit SNR | found, score >= 0.92 | found, score >= 0.9 | passes the checks |
|---|---|---|---|
| 0-2 | 0.00 | 0.00 | 0.80 |
| 2-4 | 0.01 | 0.02 | 0.80 |
| 4-5.5 | 0.05 | 0.06 | 0.80 |
| 5.5-7 | 0.15 | 0.18 | 0.80 |
| 7-10 | 0.42 | 0.50 | 0.89 |
| 10-15 | 0.76 | 0.80 | 0.92 |
| 15-25 | 0.89 | 0.90 | 0.92 |
| 25-inf | 0.96 | 0.97 | 0.91 |

Median noise per 10-minute point: 2.9 parts per thousand. Central transits are 1.19 x (Rp/Rs)^2 deep. The share that passes the checks is measured on artificial planets that the search found, with all checks (`scripts/47_full_chain_injection.py`).
