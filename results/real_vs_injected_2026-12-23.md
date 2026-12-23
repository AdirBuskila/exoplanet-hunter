# Does the search see real transits as easily as artificial ones? - 2026-12-23

AI-assisted (Claude), daily task. Script: `scripts/58_real_vs_injected.py` (method and rule at its top). Counts only.

Catalogued planets up to 4 Earth radii, transits with SNR 7 or more and 1.5-9.2 hours long. 31 more had fewer than 20 twins.

| sectors | transits | planets | average rank (95% range) | above the cut: artificial twins | above the cut: real | difference (95%) |
|---|---|---|---|---|---|---|
| 99-108 | 27 | 10 | 0.42 (0.27-0.56) | 0.28 | 0.26 | -0.20 to +0.15 |
| 89-98 | 83 | 17 | 0.48 (0.39-0.59) | 0.21 | 0.24 | -0.12 to +0.19 |
| 85-88 | 4 | 2 | 0.36 (0.30-0.43) | 0.47 | 0.25 | -0.28 to -0.16 |
| 79-84 | 9 | 2 | 0.51 (0.44-0.58) | 0.21 | 0.07 | -0.15 to -0.13 |
| 28-30 | 20 | 8 | 0.32 (0.15-0.50) | 0.18 | 0.00 | -0.31 to -0.09 |
| 25-27 | 6 | 3 | 0.29 (0.11-0.67) | 0.50 | 0.00 | -0.70 to -0.09 |
| **all** | 149 | 42 | 0.42 (0.34-0.51) | 0.26 | 0.17 | -0.18 to +0.01 |

| length | transits | planets | average rank (95% range) | above the cut: artificial twins | above the cut: real | difference (95%) |
|---|---|---|---|---|---|---|
| 1.5-2 h | 76 | 13 | 0.52 (0.40-0.63) | 0.06 | 0.05 | -0.09 to +0.07 |
| 2-3 h | 66 | 24 | 0.35 (0.23-0.47) | 0.31 | 0.19 | -0.25 to +0.01 |
| over 3 h | 7 | 5 | 0.47 (0.26-0.63) | 0.52 | 0.40 | -0.53 to +0.26 |

| SNR | transits | planets | average rank (95% range) | above the cut: artificial twins | above the cut: real | difference (95%) |
|---|---|---|---|---|---|---|
| 7-10 | 108 | 30 | 0.46 (0.36-0.56) | 0.18 | 0.18 | -0.09 to +0.09 |
| 10-15 | 12 | 6 | 0.43 (0.27-0.62) | 0.49 | 0.17 | -0.58 to -0.13 |
| over 15 | 29 | 7 | 0.24 (0.13-0.37) | 0.40 | 0.17 | -0.46 to -0.01 |

Added after the tables above were seen:

| transits of the planet in our data | transits | planets | average rank (95% range) | above the cut: artificial twins | above the cut: real | difference (95%) |
|---|---|---|---|---|---|---|
| 1-2 | 32 | 20 | 0.36 (0.25-0.49) | 0.37 | 0.20 | -0.36 to +0.03 |
| 3 or more | 117 | 22 | 0.47 (0.38-0.57) | 0.15 | 0.15 | -0.07 to +0.08 |

## Reading (written by hand, Claude; a rerun of the script deletes it)
- **By the rule there is still no proven difference**, narrowly: average rank of real transits 0.42, range 0.34-0.51, and 0.5 is inside. The share above the cut is 17% for real and 26% for artificial transits (gap -18 to +1 points).
- **For planets with one or two transits, the kind we count, real ones do worse**: average rank 0.36 (0.25-0.49, 0.5 is outside), 20% above the cut against 37%. This table was added after seeing the others, so it is a strong hint, not the test itself.
- **Strong dips are the weak spot** (SNR over 10: about 17% above the cut against 40-49%). These are only 13 planet-and-search pairs. Faint dips (SNR 7-10) are found equally often.
- Next question: what do strong artificial dips have that strong real ones lack? The twins are chosen with the catalogue's depth and length, so errors there would also lower the rank.
- Sectors 25-30 together: none of 26 real transits above the cut.
