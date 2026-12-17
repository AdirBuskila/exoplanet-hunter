# What does one dip tell about the planet?

AI-assisted (Claude), `scripts/44_period_from_one_dip.py`, 2026-12-17. 196 real planets and candidates with a known period of 27 days or more, one clear dip each (10 of 206 could not be used).

## Are the ranges honest?

| Sample | number | True period inside the 68% range | luck allows | inside the 95% range | luck allows | true period longer than the middle estimate |
|---|---|---|---|---|---|---|
| all | 196 | 45% | 61% to 74% | 64% | 92% to 98% | 74% |
| confirmed planets | 61 | 66% | 56% to 79% | 87% | 89% to 100% | 64% |
| open candidates | 135 | 36% | 60% to 76% | 54% | 91% to 99% | 79% |
| strength 7-15 | 93 | 47% | 58% to 77% | 61% | 90% to 99% | 73% |
| strength > 15 | 103 | 44% | 59% to 77% | 67% | 90% to 99% | 76% |
| period 27-60 d | 88 | 80% | 58% to 77% | 95% | 90% to 99% | 47% |
| period > 60 d | 108 | 18% | 59% to 77% | 39% | 91% to 99% | 97% |

## How good is the period?

Error factor 2 = twice too long or half of the truth.

| Method | Typical error factor | 95% range | within a factor of 2 |
|---|---|---|---|
| From one dip (middle estimate) | 1.68 | 1.39 to 1.91 | 60% |
| Constant guess | 2.18 | 1.95 to 2.35 | 45% |

Difference of the typical factors: -0.50 (-0.77 to -0.29). The 68% range is typically a factor 2.2 wide from end to end. Correlation of estimate and truth (logarithms): 0.15.

## Only planets with an independently published period (added after the first result)

NASA Exoplanet Archive: 69 of the 196 have one. For 11 of them the catalogue period is 2 to 58 times too long (the time between two dips that were seen, not the orbit). 5 have a true period below 27 days and are left out here, because the method was told at least 27 days.

| number | inside the 68% range | luck allows | inside the 95% range | luck allows | true period longer than the middle estimate |
|---|---|---|---|---|---|
| 64 | 73% | 56% to 80% | 95% | 89% to 100% | 58% |

Error factor 2 = twice too long or half of the truth.

| Method | Typical error factor | 95% range | within a factor of 2 |
|---|---|---|---|
| From one dip (middle estimate) | 1.25 | 1.16 to 1.47 | 91% |
| Constant guess | 1.53 | 1.40 to 1.63 | 84% |

Difference of the typical factors: -0.29 (-0.41 to -0.09). The 68% range is typically a factor 2.3 wide from end to end. Correlation of estimate and truth (logarithms): 0.66.

## Size and length of the dip against the catalogue

| Quantity | Typical difference | Tilt (median of fit / catalogue) |
|---|---|---|
| Rp/Rs | 6.8% | 0.95 |
| Length | 4.9% | 1.02 |

## Reading (AI-assisted, Claude; written by hand, rerunning the script with the same --md deletes it)

1. **The first result failed the rule, and the reason is the catalogue.** Only 45% of the listed periods fall into the 68% ranges. But the misses pile up at listed periods of about two and three years: the
   time between two visits of TESS to the same part of the sky. ExoFOP lists the time between two dips that were seen; the planet may have crossed many times in between.
2. **With independently measured periods the ranges are honest**: 73% inside the 68% range, 95% inside the 95% range (64 planets). For 11 of 69 planets the listed period is a whole multiple (2 to 58) of the published one.
   This second test was added after seeing the first result; the check is the same, only the truth is better.
3. **One dip tells the period roughly**: typical error a factor 1.25, a constant guess 1.53. Part of both comes from knowing that the period is at least 27 days. The 68% range is a factor 2.3 wide:
   enough to plan follow-up, not to predict the next transit.
4. **The size is right**: Rp/Rs differs by typically 6.8% from the catalogue, the length by 4.9%.
5. **Limits.** Mostly Sun-like stars and planets that other teams could confirm, which favours short periods. Planets with very long or very stretched orbits are missed (for example 225 and 272 days,
   estimated at 35 and 53). For a dip that is only noise the numbers mean nothing.
