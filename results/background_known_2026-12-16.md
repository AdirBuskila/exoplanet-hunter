# Background-jump (asteroid) test on known objects - 2026-12-16

AI-assisted (Claude), daily task. Script: `scripts/36_background_check.py`; method and limits: `src/transit_hunter/background.py`.

A passing asteroid lifts the measured sky background; the pipeline then subtracts too much light from the star, which looks like a transit. The test asks which part of the dip is also missing in the EMPTY pixels around the star (`bkg_frac`: 0 = none, 1 = all).
Flag: bkg_frac >= 0.5 and a background change of at least 5 sigma.

A real planet's dip must not be flagged, so the planet row shows the test's false alarms.

All dips with pixel data:

| group | dips tested | stars | background jumps | % | stars with one | median bkg_frac |
|---|---|---|---|---|---|---|
| candidate | 874 | 46 | 0 | 0.0 | 0 | 0.01 |
| eb | 29 | 20 | 0 | 0.0 | 0 | 0.00 |
| false_positive | 290 | 6 | 0 | 0.0 | 0 | 0.01 |
| planet | 1191 | 52 | 0 | 0.0 | 0 | 0.01 |

Only dips with a light-curve SNR of at least 5 (what a candidate needs):

| group | dips tested | stars | background jumps | % | stars with one | median bkg_frac |
|---|---|---|---|---|---|---|
| candidate | 275 | 24 | 0 | 0.0 | 0 | 0.00 |
| eb | 29 | 20 | 0 | 0.0 | 0 | 0.00 |
| false_positive | 197 | 4 | 0 | 0.0 | 0 | 0.01 |
| planet | 423 | 45 | 0 | 0.0 | 0 | 0.00 |
