# Known planets: does the search find as many as our estimate says? - 2026-12-23

AI-assisted (Claude), daily task. Script: `scripts/49_known_planet_yield.py` (method and rule at its top). Counts only.

| transits in our data | sectors | known planets | found, expected | central 95% | really found |
|---|---|---|---|---|---|
| 1-2 | 99-108 | 9 | 2.7 | 0-5 | 2 |
| 1-2 | 89-98 | 8 | 3.2 | 1-5 | 3 |
| 1-2 | 85-88 | 21 | 2.6 | 1-5 | 2 |
| 1-2 | 79-84 | 8 | 0.0 | 0-0 | 0 |
| 1-2 | 76-78 | 6 | 0.4 | 0-2 | 0 |
| 1-2 | 73-75 | 10 | 0.6 | 0-2 | 2 |
| 1-2 | 28-30 | 16 | 3.0 | 1-6 | 0 |
| 1-2 | **all** | 78 | 12.4 | 8-17 | 9 |
| 3+ | 99-108 | 49 | 6.5 | 4-9 | 3 |
| 3+ | 89-98 | 94 | 10.6 | 6-15 | 5 |
| 3+ | 85-88 | 77 | 3.0 | 1-5 | 2 |
| 3+ | 79-84 | 62 | 1.9 | 1-3 | 2 |
| 3+ | 76-78 | 45 | 1.9 | 1-4 | 4 |
| 3+ | 73-75 | 50 | 1.0 | 0-3 | 1 |
| 3+ | 28-30 | 42 | 0.1 | 0-1 | 0 |
| 3+ | **all** | 419 | 25.1 | 19-32 | 17 |

By the strongest transit of each planet (all planets, all searches):

| SNR from the catalogue depth | planets | expected | found |
|---|---|---|---|
| 0-4 | 301 | 0.5 | 3 |
| 4-7 | 119 | 10.6 | 7 |
| 7-10 | 49 | 11.4 | 10 |
| 10-15 | 20 | 10.0 | 3 |
| 15-inf | 8 | 5.1 | 3 |

Single transits with SNR 7 or more, by length (looked at after the tables above, to find the cause):

| length | transits | expected | found |
|---|---|---|---|
| under 1 h | 112 | 0.0 | 0 |
| 1-1.5 h | 144 | 12.9 | 0 |
| 1.5-2 h | 100 | 1.1 | 2 |
| over 2 h | 80 | 28.0 | 21 |

Again, with transits under 1.5 hours counted as never found:

| transits in our data | found, expected | central 95% | really found |
|---|---|---|---|
| 1-2 | 11.9 | 7-17 | 9 |
| 3+ | 17.2 | 12-23 | 17 |

## Reading (written by hand, Claude; a rerun of the script deletes it)
- Same method and rule as on 17 Dec, now with the four searches made since (sectors 73-84 and 28-30). **The rule is still passed**: 12.4 known planets with one or two transits expected, 9 found (95% range 8-17).
- It is closer to the lower edge than before (8.4 expected, 7 found), mostly because sectors 28-30 found 0 where 3.0 were expected (range 1-6). About 1 of the 12.4 belongs to one planet, seen in two searches,
  whose transit length in the catalogue (30 hours) cannot be right.
- A finer comparison, transit by transit, is in `real_vs_injected_2026-12-23.md`.
