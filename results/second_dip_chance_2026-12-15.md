# How often does noise give a dip a matching partner in another sector? (2026-12-15)

AI-assisted (Claude), written by `scripts/30_second_dip_chance.py`. Rule for "matching": `src/transit_hunter/second_dip.py`
(same length, box dip >= 5 sigma, same depth within 2 errors, not next to a gap).

Control: 200 of 200 random clean M dwarfs of similar brightness could be read (199 have other sectors); each got an imaginary first dip of the candidate's length and strength.

| Control | Other sectors | Sectors with a match | Stars with a match | Chance in 5 sectors | Chance, match >= 5.9 sigma |
|---|---|---|---|---|---|
| as observed | 1008 | 105 (10.4%) | 73 of 199 | 42.3% | 24.1% |
| upside down | 1008 | 171 (17.0%) | 106 of 199 | 60.5% | 39.7% |

Counted per star (as observed; 122 stars with at least 5 other sectors, 5 drawn at random): 33% of stars have a match, 17% one of at least 5.9 sigma. Lower than the table, because matches pile up on a few restless stars.

The candidate: a match in 1 of its 5 other sectors, strongest 5.9 sigma.

Reading it: between about 1 in 6 and 2 in 5 ordinary stars would show such a second dip, so the second dip alone is no evidence for a planet.
Not included: the candidate's second dip also passed a pixel test (it is on the star). The control dips had no pixel test, which would remove some of
them. 90 sector downloads timed out and are missing from the control.
