# Do artificial planets survive every check? - 2026-12-17

AI-assisted (Claude), daily task. Script: `scripts/47_full_chain_injection.py`; the dips in the pixels: `src/transit_hunter/pixel_injection.py`. Counts only.

10,085 artificial planets that the three big searches found above their score cut went through the light-curve checks, with the start and end that the search gave them. 225 of the survivors up to 4 Earth radii (one per star, about the same number per signal-to-noise range) then went through the pixel and catalogue checks, with the same dip put into the pixels.

## Share that passes

| SNR | light-curve checks | pixel and catalogue checks | all (68% range of the pixel part) |
|---|---|---|---|
| 0-7 | 86% of 137 | 93% of 45 | **80%** (76%-83%) |
| 7-10 | 91% of 407 | 98% of 45 | **89%** (86%-90%) |
| 10-15 | 94% of 694 | 98% of 45 | **92%** (88%-93%) |
| 15-25 | 94% of 645 | 98% of 45 | **92%** (88%-93%) |
| 25-inf | 93% of 709 | 98% of 45 | **91%** (88%-92%) |

## Which checks throw planets away

| check | planets flagged | of |
|---|---|---|
| `secondary_dip` (light curve) | 3.1% | 2,592 |
| `many_stars_at_once` (light curve) | 2.6% | 2,592 |
| `vanishes_local_detrend` (light curve) | 1.4% | 2,592 |
| `v_shaped` (light curve) | 0.3% | 2,592 |
| `blend_of_known_object` (pixels, catalogues) | 0.9% | 225 |
| `source_other_star` (pixels, catalogues) | 0.4% | 225 |
| `centroid_off_target` (pixels, catalogues) | 0.4% | 225 |

## What the pixels say about planets that are really there

| centroid test | dips | share |
|---|---|---|
| on target | 155 | 69% |
| weak | 64 | 28% |
| no data | 5 | 2% |
| off target | 1 | 0% |

Cautions on the 218 that pass (they reject nothing): `blend_possible` 195, `centroid_unmeasured` 65, `source_ambiguous` 47, `(none)` 17, `vsx_eb_nearby` 6, `centroid_other_source` 1.

## Are the dips in the pixels realistic?

Strength of the dip in the pixels divided by its strength in the light curve (median, 16%-84%):

- artificial planets: 0.69 (0.40-0.94), 220 dips
- transits of confirmed planets: 0.62 (0.46-0.87), 423 dips
