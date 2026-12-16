# Candidate table of search_2026-12-16_older - 2026-12-16

AI-assisted (Claude), daily task. Script: `scripts/15_candidate_table.py`; tiers in
`src/transit_hunter/candidates.py`. The per-event table is private (git-ignored).

Events with score >= 0.97: 153 on 84 stars.

| tier | events | stars |
|---|---|---|
| known | 32 | 18 |
| eclipsing_binary | 44 | 6 |
| failed_vetting | 69 | 54 |
| candidate_on_known_star | 1 | 1 |
| candidate | 7 | 7 |

Tiers are tested top to bottom and the first that applies wins. 'candidate' means the dip passed
the automatic checks, NOT that it is a planet: a look by eye and follow-up come next.

Centroid test (pixel data; run on the events that passed every other check): off target 15, weak 11, on target 9.

Background test (`background.py`; same events; 'background' = a passing asteroid or another jump of the sky made the dip): background 22, ok 13.

Which Gaia star fits the missing light (`source_star.py`; events that passed the centroid test): weak 4, target only 3, none 1, other 1.

Why events failed (an event can have several flags):

| flag | events |
|---|---|
| background_jump | 22 |
| secondary_dip | 19 |
| depth_mismatch | 18 |
| too_big_for_planet | 16 |
| many_stars_at_once | 16 |
| centroid_off_target | 15 |
| duo_no_period | 8 |
| asymmetric | 5 |
| vanishes_local_detrend | 2 |
| v_shaped | 1 |
| source_other_star | 1 |
| blend_of_known_object | 1 |

Cautions on the 8 candidate events (information, not a rejection):

| caution | events |
|---|---|
| near_gap | 2 |
| blend_possible | 8 |
| blend_unknown | 0 |
| deep_dip_star | 4 |
| centroid_unmeasured | 6 |
| centroid_other_source | 0 |
| source_ambiguous | 0 |
| gaia_eb_possible | 0 |
| vsx_young | 1 |
| vsx_eb_nearby | 0 |
| (none) | 0 |

Candidate events that are part of a pair on the same star ('duo'): 1; single: 7.

Local SNR of the candidate events: median 16.1 (10%-90%: 7.1-57.3).

Noise yardstick: the flipped (upside-down) light curves give 133 events at this cut = 0.009 per light curve (14811 light curves), BEFORE any vetting. The candidate events are 0.001 per light curve after vetting.

## Noise after vetting

The flipped events went through the same light-curve checks (on the flipped light curve). They
cannot be planets, so the ones that pass show how much noise the checks let through. 'clean' =
stars with no known object and no deep dip; 'all15' = the other stars.

| stars | real events | real passing before the pixel test | real candidates | flipped events | flipped passing the checks | pass rate | noise / real |
|---|---|---|---|---|---|---|---|
| clean | 9 | 4 | 1 | 31 | 24 | 77.4% | 6.00 |
| all15 | 144 | 31 | 7 | 102 | 77 | 75.5% | 2.48 |
| all | 153 | 35 | 8 | 133 | 101 | 75.9% | 2.89 |

'noise / real' compares both before the pixel test (the flipped events have no pixel test). Near or above 1:
the events of that group that pass are no more numerous
than what noise alone gives at this cut: the group as a whole is not a detection, and single
events need more evidence (a stricter cut, the centroid test, a second transit).

Flags on the flipped events that failed:

| flag | events |
|---|---|
| secondary_dip | 13 |
| too_big_for_planet | 12 |
| many_stars_at_once | 8 |
| asymmetric | 6 |
| vanishes_local_detrend | 5 |
| depth_mismatch | 5 |
| duo_no_period | 5 |
| too_long_for_star | 3 |
| flux_step | 2 |
| v_shaped | 2 |
