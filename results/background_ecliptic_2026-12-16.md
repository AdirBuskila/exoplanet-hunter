# Are the background jumps asteroids? - 2026-12-16

AI-assisted (Claude), daily task. Script: `scripts/37_background_ecliptic.py`. Counts only.

Asteroids stay close to the ecliptic, the plane of the planets' orbits. The background test (`background.py`) knows nothing about positions, so this is an independent check of what it finds. Only dips that passed the light-curve and catalogue checks are tested.

| search | group | stars | median distance from the ecliptic (deg) | closer than 15 deg |
|---|---|---|---|---|
| 99-108 | background jump | 7 | 19 | 1 (14%) |
| 99-108 | passes the background test | 27 | 43 | 0 (0%) |
| 99-108 | random light curves | 400 | 40 | 5 (1%) |
| 89-98 | background jump | 22 | 8 | 18 (82%) |
| 89-98 | passes the background test | 13 | 28 | 5 (38%) |
| 89-98 | random light curves | 400 | 70 | 68 (17%) |

All searches together: 19 of 29 stars with a background jump are closer than 15 degrees, against 5 of 40 that pass (Fisher's exact test p = 7e-06). 28 of the 29 are within 26 degrees.

Limit: most jumps are in the sectors that look close to the ecliptic, so this says what the jumps are as a group; it does not name the asteroid behind each one.
