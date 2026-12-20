# Known planets: does the search find as many as our estimate says? - 2026-12-17

AI-assisted (Claude), daily task. Script: `scripts/49_known_planet_yield.py` (method and rule at its top). Counts only.

| transits in our data | sectors | known planets | found, expected | central 95% | really found |
|---|---|---|---|---|---|
| 1-2 | 99-108 | 9 | 2.7 | 0-5 | 2 |
| 1-2 | 89-98 | 8 | 3.2 | 1-5 | 3 |
| 1-2 | 85-88 | 21 | 2.6 | 1-5 | 2 |
| 1-2 | **all** | 38 | 8.4 | 5-12 | 7 |
| 3+ | 99-108 | 49 | 6.5 | 4-9 | 3 |
| 3+ | 89-98 | 94 | 10.6 | 6-15 | 5 |
| 3+ | 85-88 | 77 | 3.0 | 1-5 | 2 |
| 3+ | **all** | 220 | 20.2 | 15-26 | 10 |

By the strongest transit of each planet (all planets, all searches):

| SNR from the catalogue depth | planets | expected | found |
|---|---|---|---|
| 0-4 | 141 | 0.1 | 0 |
| 4-7 | 65 | 7.6 | 4 |
| 7-10 | 33 | 9.4 | 10 |
| 10-15 | 15 | 8.7 | 1 |
| 15-inf | 4 | 2.8 | 2 |

Single transits with SNR 7 or more, by length (looked at after the tables above, to find the cause):

| length | transits | expected | found |
|---|---|---|---|
| under 1 h | 29 | 0.0 | 0 |
| 1-1.5 h | 119 | 12.9 | 0 |
| 1.5-2 h | 72 | 1.1 | 2 |
| over 2 h | 56 | 18.7 | 18 |

Again, with transits under 1.5 hours counted as never found:

| transits in our data | found, expected | central 95% | really found |
|---|---|---|---|
| 1-2 | 7.9 | 4-12 | 7 |
| 3+ | 12.3 | 8-17 | 10 |

## Reading (written by hand, Claude; a rerun of the script deletes it)
- **The rule is passed.** With one or two transits, 8.4 known planets should have been found and 7 were (95% range 5-12). So the chance to find a dip, measured on artificial planets, also holds for real ones.
- **With three or more transits it fails** (20.2 expected, 10 found). The cause is the length of the dip. Dips over 2 hours fit (18.7 expected, 18 found). Of 119 dips of 1 to 1.5 hours not one was found, but the
  estimate gave them 12.9: fewer than 1% of the artificial planets are that short, so it used the numbers of longer dips.
- **Cure:** `33_expected_yield.py --min-hours 1.5`. The limit was chosen after seeing this table, so the last table here is an explanation, not a second test. Planets with one or two transits have long orbits
  and longer dips, so their estimate hardly changes.
- **New estimate with all checks** (`results/expected_yield_2026-12-17_all_checks_*.md`): 3.7 + 6.4 + 5.9 = **16.0** planets with one or two transits (before: 3.9 + 6.6 + 6.1 = 16.6). If only the 7 known ones and the one good new dip are
  real (8), chance alone gives so few in 2% of cases, or 3.5% when the error of the planet frequencies is included.
- **What is left:** the look by eye (7 stars are "unclear"; some may be planets), or planets are rarer around our stars than the Kepler numbers say.
- **Limits:** many transits belong to the same few planets, so the rows of the length table are not independent. The known planets were chosen by others, mostly because they repeat or are strong.
