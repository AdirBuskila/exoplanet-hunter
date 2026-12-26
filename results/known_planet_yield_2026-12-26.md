# Known planets: does the search find as many as our estimate says? - 2026-12-26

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
| 1-2 | 31-36 | 11 | 3.9 | 2-6 | 4 |
| 1-2 | **all** | 108 | 18.7 | 13-24 | 13 |
| 3+ | 99-108 | 49 | 6.5 | 4-9 | 3 |
| 3+ | 89-98 | 94 | 10.6 | 6-15 | 5 |
| 3+ | 85-88 | 77 | 3.0 | 1-5 | 2 |
| 3+ | 79-84 | 62 | 1.9 | 1-3 | 2 |
| 3+ | 76-78 | 45 | 1.9 | 1-4 | 4 |
| 3+ | 73-75 | 50 | 1.0 | 0-3 | 1 |
| 3+ | 28-30 | 42 | 0.1 | 0-1 | 0 |
| 3+ | 25-27 | 65 | 1.1 | 0-3 | 0 |
| 3+ | 31-36 | 74 | 4.4 | 2-7 | 2 |
| 3+ | **all** | 558 | 30.6 | 24-38 | 19 |

By the strongest transit of each planet (all planets, all searches):

| SNR from the catalogue depth | planets | expected | found |
|---|---|---|---|
| 0-4 | 412 | 1.1 | 3 |
| 4-7 | 154 | 13.2 | 9 |
| 7-10 | 63 | 14.2 | 12 |
| 10-15 | 25 | 12.7 | 3 |
| 15-inf | 12 | 8.1 | 5 |

Single transits with SNR 7 or more, by length (looked at after the tables above, to find the cause):

| length | transits | expected | found |
|---|---|---|---|
| under 1 h | 124 | 0.0 | 0 |
| 1-1.5 h | 181 | 15.9 | 0 |
| 1.5-2 h | 122 | 2.1 | 2 |
| over 2 h | 94 | 34.9 | 24 |

Again, with transits under 1.5 hours counted as never found:

| transits in our data | found, expected | central 95% | really found |
|---|---|---|---|
| 1-2 | 18.1 | 13-24 | 13 |
| 3+ | 20.9 | 15-27 | 19 |

## Reading (written by hand, Claude; a rerun of the script deletes it)
- Same method and rule as on 17 and 23 Dec, now with the last search (sectors 31-36). Planets with one or two transits: 18.7 expected, 13 found, just inside the 95% range (13-24).
  On 23 Dec, without the last search, the rule was failed (14.8 and 9, range 10-20). Passing at the very edge does not undo that: our expected numbers may still be too high.
- Sectors 31-36 alone: 3.9 expected, 4 found. They were searched with the newer networks (a second dip in some training windows). Four planets are too few to say that this training is the reason.
- Planets with three or more transits are still missed more often than expected (30.6 and 19, range 24-38). Most of that is dips of 1-1.5 hours, which the search never finds.
- The 13 are 11 different planets, because two were found in two searches. The totals in the README say 14 (12 different): one more is a listed object without an official TOI number.
