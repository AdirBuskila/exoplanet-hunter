# Why do real transits score lower than artificial ones? Copies in the same star - 2026-12-23

AI-assisted (Claude), daily task. Script: `scripts/59_same_star_copies.py` (method and rules at its top). Counts only.

16 artificial copies of each known planet's transit per light curve, planted at other moments of its own light curve.

| groups | transits | planets | rank of real among its own copies (95%) | above the cut: other stars | copies in the same star | real | copies minus other stars (95%) | real minus copies (95%) | depth found / catalogue: copies | real |
|---|---|---|---|---|---|---|---|---|---|---|
| **all** | 179 | 50 | 0.57 (0.50-0.65) | 0.26 | 0.13 | 0.17 | -0.16 to -0.05 | -0.04 to +0.12 | 0.98 | 0.94 |
| 1-2 transits in our data | 35 | 22 | 0.50 (0.39-0.64) | 0.37 | 0.24 | 0.23 | -0.21 to -0.03 | -0.18 to +0.17 | 0.98 | 0.96 |
| 3 or more | 144 | 28 | 0.63 (0.56-0.70) | 0.15 | 0.05 | 0.13 | -0.14 to -0.05 | +0.03 to +0.15 | 0.98 | 0.93 |
| SNR 7-10 | 130 | 35 | 0.58 (0.49-0.67) | 0.18 | 0.09 | 0.15 | -0.13 to -0.02 | -0.02 to +0.15 | 0.99 | 0.88 |
| SNR over 10 | 49 | 15 | 0.55 (0.44-0.66) | 0.46 | 0.24 | 0.22 | -0.27 to -0.10 | -0.21 to +0.17 | 0.97 | 1.04 |
| SNR over 10, 1-2 transits | 12 | 9 | 0.49 (0.35-0.68) | 0.54 | 0.35 | 0.22 | -0.30 to -0.04 | -0.33 to +0.14 | 0.96 | 1.06 |

| sectors | transits | planets | rank of real among its own copies (95%) | above the cut: other stars | copies in the same star | real | copies minus other stars (95%) | real minus copies (95%) | depth found / catalogue: copies | real |
|---|---|---|---|---|---|---|---|---|---|---|
| 99-108 | 37 | 11 | 0.56 (0.44-0.66) | 0.28 | 0.22 | 0.24 | -0.16 to +0.10 | -0.20 to +0.22 | 0.99 | 0.87 |
| 89-98 | 83 | 17 | 0.60 (0.49-0.71) | 0.21 | 0.13 | 0.24 | -0.14 to -0.03 | -0.05 to +0.29 | 0.98 | 0.94 |
| 85-88 | 4 | 2 | 0.39 (0.17-0.61) | 0.47 | 0.38 | 0.25 | -0.22 to +0.03 | -0.19 to -0.06 | 0.95 | 0.91 |
| 79-84 | 18 | 5 | 0.72 (0.56-0.88) | 0.21 | 0.01 | 0.03 | -0.29 to -0.13 | -0.04 to +0.09 | 0.97 | 1.01 |
| 76-78 | 3 | 1 | 0.52 (0.52-0.52) | nan | 0.00 | 0.33 | +nan to +nan | +0.33 to +0.33 | 0.92 | 0.87 |
| 28-30 | 24 | 9 | 0.48 (0.30-0.66) | 0.18 | 0.01 | 0.00 | -0.29 to -0.07 | -0.03 to +0.00 | 1.01 | 1.00 |
| 25-27 | 6 | 3 | 0.52 (0.31-0.94) | 0.50 | 0.29 | 0.00 | -0.27 to -0.09 | -0.44 to +0.00 | 0.96 | 0.89 |
| 73-75 | 4 | 2 | 0.77 (0.54-1.00) | nan | 0.16 | 0.50 | +nan to +nan | +0.00 to +0.69 | 1.12 | 0.92 |

## Reading (written by hand, Claude; a rerun of the script deletes it)
- **It is the star's light curve, not the transit.** Real transits rank 0.57 among copies of themselves in the same light curve (0.498-0.648; 0.5 = alike), so by the rule there is no difference. Their depth is there too (0.94 of the catalogue value, copies 0.98).
- The same copies pass the cut less often than equal artificial transits in other stars: 13% against 26% (gap -16 to -5 points).
- Looked at afterwards, to find what is special in these stars. Not the brightness and not the slow noise (at equal strength both groups are found alike). The coarse length classes explain a little (26% becomes 23%).
  But copies near another transit of the same star do worst: 6% within 2 days, 52% beyond 7 days. That led to the paired test in `second_dip_2026-12-23.md`.
