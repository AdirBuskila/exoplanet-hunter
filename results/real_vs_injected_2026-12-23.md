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
| **all** | 143 | 39 | 0.43 (0.34-0.51) | 0.24 | 0.19 | -0.14 to +0.04 |

| length | transits | planets | average rank (95% range) | above the cut: artificial twins | above the cut: real | difference (95%) |
|---|---|---|---|---|---|---|
| 1.5-2 h | 73 | 12 | 0.51 (0.39-0.63) | 0.06 | 0.06 | -0.08 to +0.09 |
| 2-3 h | 64 | 23 | 0.36 (0.24-0.48) | 0.30 | 0.20 | -0.24 to +0.03 |
| over 3 h | 6 | 4 | 0.56 (0.44-0.65) | 0.43 | 0.50 | -0.18 to +0.35 |

| SNR | transits | planets | average rank (95% range) | above the cut: artificial twins | above the cut: real | difference (95%) |
|---|---|---|---|---|---|---|
| 7-10 | 103 | 28 | 0.46 (0.36-0.56) | 0.17 | 0.19 | -0.06 to +0.11 |
| 10-15 | 11 | 5 | 0.49 (0.36-0.69) | 0.41 | 0.20 | -0.30 to -0.07 |
| over 15 | 29 | 7 | 0.24 (0.13-0.37) | 0.40 | 0.17 | -0.46 to -0.01 |

Added after the tables above were seen:

| transits of the planet in our data | transits | planets | average rank (95% range) | above the cut: artificial twins | above the cut: real | difference (95%) |
|---|---|---|---|---|---|---|
| 1-2 | 29 | 18 | 0.39 (0.27-0.51) | 0.33 | 0.22 | -0.30 to +0.06 |
| 3 or more | 114 | 21 | 0.46 (0.37-0.56) | 0.16 | 0.16 | -0.07 to +0.09 |

## Reading (written by hand, Claude; a rerun of the script deletes it)
- **By the rule there is no proven difference**: the average rank of real transits is 0.43 and its range (0.34-0.51) still contains 0.5. But it leans low, and only 39 planets are in the test, so a real difference may hide in it.
- **What it could mean for the shortage of planets.** For planets with one or two transits (the kind we count), 33% of the twins and 22% of the real transits are above the cut. If this gap is real, our expected numbers are up to
  about a third too high. The range (-0.30 to +0.06) also allows no gap at all. So the expected numbers are not changed; this is one more reason not to call the shortage of planets a fact about the stars.
- **Sectors 28-30 found none of 16 known planets with one or two transits**, where script 49 expects 3.0 (`known_planet_yield_2026-12-23.md`). Two reasons: 0.4 of the 3.0 comes from one planet with a wrong transit length in the
  catalogue (30 hours), and the cut (0.97) is strict. Most of the stronger ones were seen, but with scores of 0.6-0.96, below the cut.
- **Strong dips lean lowest** (SNR over 15: rank 0.24). That is only 7 planet-and-search pairs on 5 planets, one row of many, and looked at afterwards: a hint, not a result.
- **A wrong catalogue depth or length** would also lower the rank, because the twins are chosen with the catalogue values.
