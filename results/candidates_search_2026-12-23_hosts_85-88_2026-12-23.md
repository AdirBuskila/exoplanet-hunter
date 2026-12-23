# Candidate table of search_2026-12-23_hosts_85-88 - 2026-12-23

AI-assisted (Claude), daily task. Script: `scripts/15_candidate_table.py`; tiers in
`src/transit_hunter/candidates.py`. The per-event table is private (git-ignored).

Events with score >= 0.93: 1 on 1 stars.

| tier | events | stars |
|---|---|---|
| known | 0 | 0 |
| eclipsing_binary | 0 | 0 |
| failed_vetting | 0 | 0 |
| candidate_on_known_star | 1 | 1 |
| candidate | 0 | 0 |

Tiers are tested top to bottom and the first that applies wins. 'candidate' means the dip passed
the automatic checks, NOT that it is a planet: a look by eye and follow-up come next.

Centroid test (pixel data; run on the events that passed every other check): weak 1.

Background test (`background.py`; same events; 'background' = a passing asteroid or another jump of the sky made the dip): ok 1.

Which Gaia star fits the missing light (`source_star.py`; events that passed the centroid test): weak 1.

Cautions on the 1 candidate events (information, not a rejection):

| caution | events |
|---|---|
| near_gap | 0 |
| blend_possible | 1 |
| blend_unknown | 0 |
| deep_dip_star | 0 |
| centroid_unmeasured | 1 |
| centroid_other_source | 0 |
| source_ambiguous | 0 |
| gaia_eb_possible | 0 |
| vsx_young | 0 |
| vsx_eb_nearby | 0 |
| uneven_sky | 0 |
| (none) | 0 |

Candidate events that are part of a pair on the same star ('duo'): 0; single: 1.

Local SNR of the candidate events: median 8.9 (10%-90%: 8.9-8.9).
