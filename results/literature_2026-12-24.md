# Has anybody else seen our dips? NASA's own detection lists and 12 papers - 2026-12-24

AI-assisted (Claude), daily task. Counts only; the names of open dips are private. Script: `62_literature_check.py`. Everything was downloaded whole and compared on Adir's PC, so no star number was sent anywhere.

**Answer.** No paper names our two good dips. One of our 13 unclear dips is solved: it is a transit of an object that is already on the public list, and its period (65.46 days) was known. That leaves 12 unclear dips and makes 12 planets found instead of 11 (10 known, 2 new good dips).

| Source | Compared | Of our 16 open dips |
|---|---|---|
| TCE lists of NASA's pipeline SPOC (every repeating signal it finds in the 2-minute data) | 134 files: 109 single sectors, 25 groups of sectors | 7 stars have an entry |
| Papers: planet lists for small stars, long periods, machine learning (2023-2026) | 12, as arXiv source text | 1 star named, the solved one |

## Reading
- **The solved dip.** The public list has this object with one transit and no period. SPOC's runs over many sectors, and a 2026 paper on small stars, give 65.46 days. Our dip lies exactly 28 orbits after the listed transit, and SPOC had this period before our dip was in its data.
  In our own check, 5 of the 7 transit times with data show the dip clearly (above 4 sigma), one weakly and one not. On 21 Dec we had written that no period below 100 days fits; that was wrong.
- **The good dip that repeats every 18 days.** SPOC found the first of its dips on its own, but with a wrong, shorter period: it joined the dip with the fall of the light at the end of the sector. At about 18 days all five times with data show a dip; at the shorter period none of the six later times does. It stays "good".
- **Two unclear dips have a SPOC period that does not convince.** One is a pair of dips almost five years apart, but the star has about 22 dips of that strength in 42 sectors. For the other, our own period search is no stronger than on copies of the data with every sector moved by a random time.
- **The other good dip** (one single dip) has no entry. That is expected: SPOC looks only for dips that repeat.
- **The other entries.** Three stars: two with short periods, which are probably the stars' own variation, not our dips; the third repeats every 10.7 days and is the dip we had already downgraded.

## Limits
Papers can miss a star for many reasons, so "no paper names it" is weak evidence that a dip is new. Not seen: the separate list of single dips in the T16 paper (not public as a file we could find), and the full tables of the smaller papers.

## The long tables (added in run 09:30)
In the morning the full tables of three papers were missing. They are public on Zenodo (a data archive), except the T16 list itself. For T16 a follow-up note (Zenodo 24291076) gives the sky positions of all its 11,143 host stars, which is enough.

| Table | Size | Of our 15 stars with an open dip |
|---|---|---|
| ExoMiner++ 2.0, 2-minute data | 200,634 signals, 49,880 stars | 3, all already known to us from NASA's own lists |
| ExoMiner++ 2.0, full-frame images | 149,723 signals, 73,874 stars | 2 (1 of them also in the line above) |
| RAVEN (4 tables) | about 14,800 signals before its last checks | 0 |
| T16 planet hunt | 11,143 stars, compared by position | 0 (nearest one 10 arcminutes away; the method finds 1,075 other stars of NASA's 2-minute lists) |
| ULTRASAT fields; giant planets around small stars (GEMS) | about 1,400 signals; about 500 stars | 0 |

- **Nothing changes:** 2 good dips, 12 unclear. ExoMiner++ is a neural network that scores NASA's detections, so it repeats their periods. It scored the good repeating dip at the wrong period, so its (middling) score says little about our dip.
- The other open dips have low scores there (0.56 of 1 or less, most below 0.1).

The check of our estimate (14.8 already known planets expected, 9 found) does not change: the solved object had no period in the list used there, so it was in neither number.
