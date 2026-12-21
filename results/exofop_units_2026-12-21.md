# A unit mistake in the public candidate list hid a known object (21 Dec 2026)

AI-assisted (Claude), daily task. Rule: `exofop.durations_in_days`; check: `scripts/54_recheck_exofop.py`. No star names here.

**In short:** ExoFOP's list of community candidates (CTOIs) has a column "Duration (hrs)". For 1,084 of its 5,139 entries the number in it must be in *days*. Because of that we called one dip
"unclear" that is a listed candidate. The reader is repaired and all six search tables were matched again: two dips in total have another answer now, and nothing changes for the good dip.

## How it was found
One of the two unclear dips of sectors 79-84 sits on a star with a listed candidate (period 17.8 days). The list gives its transit a length of 0.216 "hours", 13 minutes. Our dip lasts 5.3 hours, and 0.216 *days* is
5.2 hours.

## Which entries
| Team (ExoFOP user) | entries | length in days |
|---|---|---|
| montalto | 1,076 | 1,068 |
| cloutier | 11 | 11 |
| four others | 53 | 5 |

The rule compares the listed length with that of a transit through the middle of the star (from the period and the star's density). A number is read as days only if it is below 0.7, is less than 15% of that length,
and becomes ordinary (0.2 to 3 times that length) when read as days. The few single entries of other users can be wrong guesses; one of them states "hours" in its note.

## Effect on our searches (ExoFOP tables of 20 Dec)
| Search | dips | another match now |
|---|---|---|
| search 1, sectors 99-108 | 637 | 0 |
| search 2, sectors 99-108 | 173 | 0 |
| sectors 89-98 | 153 | 0 |
| sector 109 | 19 | 0 |
| sectors 85-88 | 118 | 0 |
| sectors 79-84 | 126 | 2 (one was unclear, the other had failed the checks anyway) |

## Is the unclear dip really that candidate?
Yes. Folded over all 8 sectors with data, the star has a dip every 17.8022 days, 31.6 times stronger than the noise, and it is there at all 11 transit times with data. The listed period (17.8098 +- 0.0045 days)
is slightly off: after 105 orbits the prediction is 0.8 days late, which is the second reason why the match failed.

## What it means
- The unclear dips are 8 now (4 in sectors 99-108, 4 in 79-98), and the one good dip stays.
- Anyone who matches dips by their length with this list should check the units first.
