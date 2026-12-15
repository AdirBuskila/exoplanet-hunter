# Which star made the dip? Check on confirmed planets - 2026-12-15

AI-assisted (Claude), daily task. Script: `scripts/22_source_star.py --known-report`; method:
`src/transit_hunter/source_star.py`. Confirmed planets: the right answer is always 'our star'.

Dips (one by one) that could be placed: 315 of 442, on 41 stars.

| verdict | dips | share |
|---|---|---|
| only our star fits | 245 | 77.8% |
| our star fits, so does another star | 64 | 20.3% |
| our star does not fit, another star does (wrong) | 0 | 0.0% |
| no star fits (wrong) | 6 | 1.9% |

Our star is accepted in 309 of 315 dips (98.1%). Median error bar 4.4 arcsec (a TESS pixel is 21).

'Fits' = within 3 error bars of the missing light AND bright enough to make the dip.
