# ExoFOP cross-match - 2026-12-14

AI-assisted (Claude), daily task. Script: `scripts/14_exofop_crossmatch.py`; rule in
`src/transit_hunter/exofop.py`.

Tables downloaded 2026-12-14: 8183 TOIs (TESS team) and 5139 CTOIs (community candidates).
On our 10742 searched stars: 109 stars with a TOI, 26 stars with a CTOI. New TOIs on our stars since the table used for training (22 Nov): 0 on 0 stars.

Events of the search with score >= 0.9: 637 on 334 stars.

| ExoFOP status of the event | events | stars | meaning |
|---|---|---|---|
| toi_transit | 94 | 36 | falls on a predicted transit of a TOI |
| ctoi_transit | 1 | 1 | falls on a predicted transit of a community candidate |
| toi_similar | 20 | 5 | not at a predicted time, but same depth and duration (factor 2) as the star's TOI: stale ephemeris |
| ctoi_similar | 0 | 0 | same, for a community candidate |
| star_has_toi | 1 | 1 | the star has a TOI; this dip is at another time and looks different |
| star_has_ctoi | 2 | 1 | the star has a CTOI; this dip is at another time and looks different |
| not_on_exofop | 519 | 291 | star has no TOI or CTOI |

Check against the search's own flag (`known_toi`, 22 Nov table, fixed timing window): 91 events agree, 0 were flagged then but not now, 23 only now (a timing window that grows with the orbit count, and the 'similar' rule for drifted ephemerides).

Not on ExoFOP and not flagged as eclipsing binary, deep-dip star or known planet: 174 events on 138 stars. These still have to pass the vetting checks; this number is NOT a count of candidates.

How to read this: 'not on ExoFOP' is a statement about the two lists on this date only. A dip on a
star that already has a TOI is kept only if it neither falls on that TOI's transits nor looks like them
(it could be a second, longer-period planet); it is listed separately.
