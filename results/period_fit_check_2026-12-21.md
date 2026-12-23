# Size from a folded dip, tested on confirmed planets

AI-assisted (Claude), script 51. Sizes in Earth radii.

24 planets with a folded signal of 15 or more: size / published size median 1.01 (middle 68%: 0.99 to 1.06); published size inside our 95% range: 5 of 24; called grazing (more than 95% sure): 2; odd and even transits differ by more than 4 sigma: 0.

| name | snr | published | low | size | high | p_grazing | odd_even_sigma | ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6508.01 | 114.58 | 10.23 | 11.1 | 11.74 | 13.12 | 0.99 | 2.15 | 1.15 |
| 519.01 | 122.12 | 11.92 | 12.04 | 12.04 | 12.04 | 0.0 | 0.29 | 1.01 |
| 3235.01 | 187.67 | 11.01 | 11.22 | 11.22 | 11.86 | 0.0 | 0.02 | 1.02 |
| 5205.01 | 98.85 | 11.11 | 10.85 | 10.85 | 10.85 | 0.0 | 0.45 | 0.98 |
| 4860.01 | 93.26 | 8.99 | 8.49 | 8.49 | 8.49 | 0.0 | 1.38 | 0.94 |
| 127.01 | 98.62 | 10.33 | 10.22 | 10.22 | 10.22 | 0.0 | 0.47 | 0.99 |
| 5293.01 | 39.14 | 11.89 | 11.47 | 11.47 | 12.13 | 0.0 | 0.84 | 0.96 |
| 6034.01 | 72.91 | 12.15 | 12.08 | 12.08 | 12.08 | 0.01 | 0.51 | 0.99 |
| 3714.01 | 79.0 | 11.61 | 11.67 | 11.67 | 12.34 | 0.0 | 0.19 | 1.0 |
| 5916.01 | 44.76 | 10.92 | 11.24 | 11.24 | 11.24 | 0.0 | 0.03 | 1.03 |
| 7716.01 | 327.22 | 13.64 | 13.82 | 13.82 | 13.82 | 1.0 | 2.08 | 1.01 |
| 4666.01 | 161.73 | 12.87 | 12.11 | 12.11 | 12.11 | 0.0 | 0.85 | 0.94 |
| 4446.01 | 25.02 | 12.99 | 13.35 | 14.11 | 14.92 | 0.0 | 1.54 | 1.09 |
| 4201.01 | 121.98 | 12.04 | 12.52 | 12.52 | 12.52 | 0.0 | 0.27 | 1.04 |
| 737.01 | 40.43 | 12.03 | 11.3 | 11.95 | 11.95 | 0.0 | 0.69 | 0.99 |
| 468.01 | 134.19 | 11.5 | 11.59 | 11.59 | 11.59 | 0.0 | 2.91 | 1.01 |
| 1899.01 | 72.76 | 11.61 | 12.0 | 12.0 | 12.0 | 0.0 | 2.0 | 1.03 |
| 2379.01 | 92.53 | 11.58 | 12.41 | 12.41 | 12.41 | 0.0 | 0.36 | 1.07 |
| 7394.01 | 40.21 | 11.61 | 10.9 | 11.53 | 12.88 | 0.03 | 0.49 | 0.99 |
| 762.01 | 57.16 | 8.03 | 8.29 | 8.29 | 8.29 | 0.0 | 0.88 | 1.03 |
| 6158.01 | 21.61 | 9.04 | 8.63 | 13.48 | 38.79 | 0.83 | 1.35 | 1.49 |
| 2384.01 | 108.61 | 11.63 | 11.58 | 12.25 | 12.25 | 0.0 | 1.17 | 1.05 |
| 552.01 | 61.13 | 9.67 | 9.65 | 9.65 | 10.2 | 0.0 | 1.31 | 1.0 |
| 5688.01 | 37.72 | 9.41 | 9.53 | 9.53 | 10.08 | 0.0 | 0.09 | 1.01 |

## Reading (written by hand, Claude, 21 Dec)
- When a dip repeats, the period is known, and the star's density then tells how long a central transit would last. A shorter dip crosses near the
  star's edge ("grazing"), and a grazing object is larger than its depth suggests.
- For 22 of the 24 planets the size is within 10% of the published one. The other two: 1.15 (a grazing one) and 1.49 (the weakest signal, where
  our own range is honestly wide, 9 to 39).
- **The 95% ranges are too narrow for strong dips** (5 of 24 hold the published size): they leave out errors of a few percent from detrending, light of
  neighbours, and the catalogue's star size, and the size grid has steps of about 6%. Read them as "plus at least 5-10%".
- The planets were picked by depth, so this tests giant planets, not small ones.
- First version of this check: 2 of 19 planets were far off (0.45 and 0.77), because it started from ExoFOP's transit times, which drift over the years. It now
  starts from its own period search, as script 50 does.

## Used on the repeating dip of sectors 79-84 (star not named here)
- The dip is real and periodic (about 10.7 days): folded signal 22, against at most 10.8 in 14 copies with every sector moved by a random time and 9.8 upside down.
  All 23 transit times with data show it. Odd and even transits are equally deep (0.7 sigma apart).
- But it is almost surely **grazing**, and the object is then at least about 15 Earth radii (star size from the TESS catalogue) or 20 (from Gaia), more likely 20-26. All 24
  confirmed planets above are below 14. So a small star or brown dwarf is more likely than a planet; the light curve alone cannot decide.
- The pixel test cannot place the dip well (star too faint): the missing light lies 4.8 +- 4.1 arcseconds from our star.

## Correction, 23 Dec 2026: the trial periods were too far apart
- `frequency_periods` left out a factor of the period, so an 18-day signal over six years could fall between two trial periods. It did: a real one scored 12.2 instead of 16.7. The steps are now right, with a test. The searches
  themselves never used this function.
- Everything that did use it was run again. The 24 planets: size / published size still 1.01 in the middle (68%: 0.97 to 1.08, before 0.99 to 1.06); published size inside our 95% range 2 of 24 (before 5), called grazing 3 (before 2),
  odd and even differ 0 (before 0). One planet newly in the list is far off (1.80, called grazing), so 21 of 24 are within 10%, before 22. The table above is the old run. The 95% ranges are even more clearly too narrow.
- The repeating dip of sectors 79-84: folded signal 34 (before 22), copies with moved sectors at most 12.1 (before 10.8), upside down 10.5. The conclusion stays.
- The repeating star with a listed 17.8-day object (21 Dec): folded signal 34 (before 31.6), same period; copies with moved sectors at most 21.0. The conclusion stays.
