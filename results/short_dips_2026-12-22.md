# Would training on short dips find more planets? - 2026-12-22

AI-assisted (Claude), daily task. No training was done; this is a calculation with `scripts/33_expected_yield.py`. Counts only.

**Answer: hardly any of the kind we look for.** At most about 1 more planet with one or two transits (19.1 -> 20.0) over all four big searches.

## The question
Our networks find almost no dip shorter than 1.5 hours (0 of 119 known ones of 1-1.5 hours, `known_planet_yield_2026-12-17.md`), because the artificial planets
they learned from hardly contain any. The GPU has free hours. Is it worth training all 15 networks again with short dips and repeating the searches?

## The calculation
The expected number of planets found, twice: once with every transit under 1.5 hours counted as never found (what we measured), and once as if transits of
0.75 to 1.5 hours were found as often as those just under 2 hours with the same signal-to-noise ratio. The second case is a hope, not a measurement: about the best a new training could do.

| sectors | score cut | 1-2 transits: now | 1-2 transits: short dips found too | 3 or more: now | 3 or more: short dips found too |
|---|---|---|---|---|---|
| 99-108 | 0.96 | 3.7 | 4.0 | 3.9 | 6.5 |
| 89-98 | 0.97 | 6.4 | 6.5 | 7.5 | 11.9 |
| 85-88 | 0.93 | 5.9 | 6.3 | 5.7 | 10.0 |
| 79-84 | 0.97 | 3.1 | 3.2 | 1.5 | 2.4 |
| **all** | | **19.1** | **20.0** | **18.6** | **30.8** |

Command, for each search: `33_expected_yield.py --search <private folder> --pass-curve results/candidates/full_chain/pass_curve.csv --cuts <cut> --min-hours 0.75` (or `1.5`) `--n 15`.

## Reading
- A planet that crosses its star only once or twice in our data has a long orbit, and long orbits mean slow, long transits. Short dips belong to planets
  that circle in a few days. Those cross many times, and other teams' programs find them well by stacking the dips.
- So the blind spot is real, but it lies outside our goal. It also does not explain why we found fewer planets than expected: closing it would raise the expected number, not the found one.
- Cost of the full step: about 10 GPU hours for 15 networks plus four new searches, and every dip would have to be judged again.
- Limits: the planet frequencies are those of Kepler's M dwarfs, up to 4 Earth radii and 200 days. The smallest M dwarfs may have more planets than that; for them short dips would matter more.
