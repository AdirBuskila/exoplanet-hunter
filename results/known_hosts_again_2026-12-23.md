# Stars with known planets, searched again without their known dips - 2026-12-23

AI-assisted (Claude), daily task. Script: `scripts/61_known_hosts_again.py` (rules at its top). Counts only.

| sectors | score cut | light curves | with dips to take out | days searched | days left after taking out | new events | new events upside down (noise) |
|---|---|---|---|---|---|---|---|
| 99-108 | 0.96 | 195 | 187 | 3,361 | 3,034 | 2 | 0 |
| 89-98 | 0.97 | 281 | 272 | 6,456 | 5,846 | 0 | 0 |
| 85-88 | 0.93 | 162 | 154 | 2,521 | 2,238 | 1 | 0 |
| 79-84 | 0.97 | 248 | 238 | 4,704 | 4,194 | 1 | 0 |
| 76-78 | 0.91 | 115 | 111 | 1,632 | 1,442 | 0 | 0 |
| 73-75 | 0.96 | 141 | 128 | 1,990 | 1,798 | 0 | 0 |
| 28-30 | 0.97 | 78 | 76 | 1,426 | 1,270 | 0 | 0 |
| 25-27 | 0.92 | 94 | 89 | 1,891 | 1,701 | 0 | 0 |
| **all** | | 1314 | 1255 | 23,981 | 21,523 | 4 | 0 |

## Reading (written by hand, Claude; a rerun of the script deletes it)
- **No hidden planet found.** 1,255 light curves of stars with known planets were searched again without their known dips. Four dips are new by the rules fixed before, and none of them holds:
  - two are transits of a planet that is already known: its catalogued period is slightly off, after 778 orbits the prediction misses the real dip by 0.7 days, so the wrong stretch was taken out;
  - one failed the automatic checks (many stars dip at that moment);
  - one passed them (score 0.94 now, 0.93 before, cut 0.93) and was rejected by eye: no dip in the raw light of the star, the missing light is spread over half the picture, and 15 other stars have an event at the same moment.
- **Noise:** the same light curves upside down gave no new event.
- **What this does not say.** It does not say that such planets are absent. Nobody knows how many slow planets hide in these light curves, and the networks still miss many weak dips: about a quarter of the
  copies in script 60's test B passed the cut even with the known transits taken out.
- **A limit of the method:** 90% of the searched time was left after taking the known dips out. For about 1 in 10 known planets up to 4 Earth radii (56 of 581, counted once per block of sectors) the catalogue's own timing error
  is half a transit length or more, so for them the wrong stretch may have been taken out.
- **The check of our estimate is not affected by this:** 14.3 of the 14.8 known planets with one or two transits that it expects have a timing error below a quarter of the transit length (9 found).
