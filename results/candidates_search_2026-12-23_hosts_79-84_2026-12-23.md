# Candidate table of search_2026-12-23_hosts_79-84 - 2026-12-23

AI-assisted (Claude), daily task. Script: `scripts/15_candidate_table.py`; tiers in
`src/transit_hunter/candidates.py`. The per-event table is private (git-ignored).

Events with score >= 0.97: 1 on 1 stars.

| tier | events | stars |
|---|---|---|
| known | 0 | 0 |
| eclipsing_binary | 0 | 0 |
| failed_vetting | 1 | 1 |
| candidate_on_known_star | 0 | 0 |
| candidate | 0 | 0 |

Tiers are tested top to bottom and the first that applies wins. 'candidate' means the dip passed
the automatic checks, NOT that it is a planet: a look by eye and follow-up come next.

Why events failed (an event can have several flags):

| flag | events |
|---|---|
| many_stars_at_once | 1 |
