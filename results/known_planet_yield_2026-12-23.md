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
| 1-2 | 25-27 | 19 | 2.4 | 1-5 | 0 |
| 1-2 | **all** | 97 | 14.8 | 10-20 | 9 |
| 3+ | 99-108 | 49 | 6.5 | 4-9 | 3 |
| 3+ | 89-98 | 94 | 10.6 | 6-15 | 5 |
| 3+ | 85-88 | 77 | 3.0 | 1-5 | 2 |
| 3+ | 79-84 | 62 | 1.9 | 1-3 | 2 |
| 3+ | 76-78 | 45 | 1.9 | 1-4 | 4 |
| 3+ | 73-75 | 50 | 1.0 | 0-3 | 1 |
| 3+ | 28-30 | 42 | 0.1 | 0-1 | 0 |
| 3+ | 25-27 | 65 | 1.1 | 0-3 | 0 |
| 3+ | **all** | 484 | 26.2 | 20-33 | 17 |

By the strongest transit of each planet (all planets, all searches):

| SNR from the catalogue depth | planets | expected | found |
|---|---|---|---|
| 0-4 | 366 | 0.8 | 3 |
| 4-7 | 134 | 11.9 | 7 |
| 7-10 | 52 | 12.4 | 10 |
| 10-15 | 21 | 10.8 | 3 |
| 15-inf | 8 | 5.1 | 3 |

Single transits with SNR 7 or more, by length (looked at after the tables above, to find the cause):

| length | transits | expected | found |
|---|---|---|---|
| under 1 h | 112 | 0.0 | 0 |
| 1-1.5 h | 145 | 13.1 | 0 |
| 1.5-2 h | 103 | 1.4 | 2 |
| over 2 h | 83 | 29.6 | 21 |

Again, with transits under 1.5 hours counted as never found:

| transits in our data | found, expected | central 95% | really found |
|---|---|---|---|
| 1-2 | 14.2 | 9-19 | 9 |
| 3+ | 18.3 | 13-24 | 17 |

## Reading (written by hand, Claude; a rerun of the script deletes it)
- Same method and rule as on 17 Dec, now with all eight searches. **The rule is failed**: 14.8 known planets with one or two transits expected, 9 found (95% range 10-20). This morning, without sectors 25-27, it was still passed (12.4 and 9, range 8-17).
- The gap comes from sectors 25-30: 5.4 expected, 0 found. In the six other searches 9.5 were expected and 9 found.
- With transits under 1.5 hours counted as never found, 9 is just inside the range (14.2; 9-19). That row was added after seeing results, so it does not rescue the rule. About 1 of the 14.8 belongs to one planet with an impossible length in the catalogue (30 hours).
- So the chance to find a dip, measured on artificial planets, is too high for these older sectors, or for strong dips in general (`real_vs_injected_2026-12-23.md`). The cause is open.
