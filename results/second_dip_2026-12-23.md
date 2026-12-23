# Does a second dip in the same window lower the score? - 2026-12-23

AI-assisted (Claude), daily task. Script: `scripts/60_second_dip_in_window.py` (method and rule at its top). Counts only.

## A. Ordinary stars: one artificial transit, alone and with a second one 1-3 days away (240 stars)

| second transit | first one above the cut, alone | with the second | change (95%) | median score alone | with |
|---|---|---|---|---|---|
| half as deep | 0.61 | 0.45 | -0.15 (-0.20 to -0.11) | 0.970 | 0.952 |
| equally deep | 0.61 | 0.39 | -0.22 (-0.28 to -0.17) | 0.970 | 0.935 |
| twice as deep | 0.61 | 0.38 | -0.23 (-0.28 to -0.17) | 0.970 | 0.932 |

## B. Stars with known planets: copies with the star's own transits kept and taken out (240 copies, 25 stars)

| nearest own transit | copies | stars | above the cut, kept | taken out | change (95%) |
|---|---|---|---|---|---|
| all | 240 | 25 | 0.16 | 0.27 | +0.11 (+0.04 to +0.18) |
| within 3.5 days | 192 | 24 | 0.14 | 0.26 | +0.12 (+0.04 to +0.20) |
| 3.5 days or more | 48 | 14 | 0.27 | 0.31 | +0.04 (+0.00 to +0.11) |

## Reading (written by hand, Claude; a rerun of the script deletes it)
- **Yes, by the rule fixed before.** A second, equally deep transit 1-3 days away lowers the chance to find the first one from 61% to 39% (change -28 to -17 points). Even a half as deep one costs 15 points.
  The networks were trained with at most one transit per 7-day window, so two dips look to them more like a restless star.
- **It explains why real transits did worse than artificial ones.** With the star's own transits taken out, copies in the known planets' stars pass in 27% of cases, equal artificial transits in other stars in 26% (difference -6 to +10 points; same 42 planets). With them left in: 16%.
- **And it explains the failed check on known planets** (`known_planet_yield_2026-12-23.md`), split afterwards by the nearest other known transit in our data. The split was chosen after the paired test, not before the numbers existed:

| known planets with 1-2 transits | planets | expected | 95% range | found |
|---|---|---|---|---|
| another known transit within 7 days | 48 | 6.4 | 3-10 | 0 |
| none within 7 days | 49 | 8.4 | 5-12 | 9 |

- So for a planet that is alone in its window our expected number is right. The total of 37.4 planets counts every planet as alone, so it is too high; by how much is not calculated (it needs the share of planets with a close neighbour).
  Even so, 11 found is far below 37.4, and this effect alone (a loss of about a third, for some planets) is too small to close that gap.
- What it means for the search: a long-period planet in a system with a known inner planet can hide behind it. Taking the known transits out and searching again costs only computer time.
- Not tested: other distances than 1-3 days, and whether training with two transits per window would cure it.
