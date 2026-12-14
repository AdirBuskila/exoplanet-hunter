# Centroid test on known objects - 2026-12-14

AI-assisted (Claude), daily task. Script: `scripts/17_centroid_check.py --known-report`; method: `src/transit_hunter/centroid.py`.

**What the test does.** For every dip it subtracts the pixel images taken during the dip from the images just before and after it. What is left shows where light went missing. If that spot is on our star the dip is the star's own; if it is on a neighbour, the dip belongs to the neighbour (for example a background eclipsing binary).

**Settings.** A dip is measured only when its spot is at least 5 sigma (and its light-curve SNR >= 5). "Off target" = offset > 3 error bars AND > 1 pixel (21 arcsec); every error bar includes a floor of 0.15 pixel for the method itself.

**Expectation.** Confirmed planets must be on target (an off-target one is a false alarm of the test). TOIs that ExoFOP lists as false positives and catalogued eclipsing binaries may be either: some are our star itself (a real binary), some are neighbours.

## Per group

| group | dips | stars | no pixel data / no flank | too weak | measured | on target | off target | off target % | stars with an off-target dip |
|---|---|---|---|---|---|---|---|---|---|
| candidate | 938 | 46 | 30 | 803 | 105 | 105 | 0 | 0.0 | 0 |
| eb | 48 | 27 | 19 | 9 | 20 | 20 | 0 | 0.0 | 0 |
| false_positive | 307 | 6 | 6 | 236 | 65 | 65 | 0 | 0.0 | 0 |
| planet | 1260 | 52 | 19 | 1021 | 220 | 220 | 0 | 0.0 | 0 |

## Offsets of the measured dips

| group | offset median (pix) | 90% | 99% | median error bar (pix) |
|---|---|---|---|---|
| candidate | 0.16 | 0.31 | 0.64 | 0.167 |
| eb | 0.19 | 0.28 | 0.31 | 0.15 |
| false_positive | 0.19 | 0.35 | 0.45 | 0.207 |
| planet | 0.17 | 0.37 | 0.67 | 0.175 |

No mean shift between the spots and the catalogue positions: +0.00 / -0.05 pixel (column / row), scatter 0.17 / 0.16. So the catalogue position (with proper motion) is a sound reference.

## Would a neighbour be caught? (real data, shifted reference)

Our sample has no measurable dip that is known to come from a neighbour, so this is the nearest real-data test: take every measured dip and pretend our star were d pixels to the side of where it is. The dip then IS off target by d, with the real noise of that dip.

| neighbour distance (pixel) | arcsec | dips called off target |
|---|---|---|
| 1.0 | 21 | 51% |
| 1.25 | 26 | 93% |
| 1.5 | 32 | 98% |
| 2.0 | 42 | 100% |
| 3.0 | 63 | 100% |

