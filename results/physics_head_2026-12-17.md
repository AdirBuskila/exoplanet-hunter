# Physics head: are its numbers right, also on real transits?

AI-assisted (Claude), `scripts/42_physics_head_check.py`; five final detectors, clear transits (signal-to-noise ratio >= 7); real transits: TOI list of 2026-12-16.
Typical error = median of |estimate / truth - 1|, for the mid-time in minutes. A negative difference means that the physics head is better.

## Artificial transits of M dwarfs (501)

| Quantity | Method | Typical error | 95% range | Physics head minus this | 95% range |
|---|---|---|---|---|---|
| Duration | Physics head | 6.9% | 6.1% to 7.6% | | |
| Duration | Simple fit (box + trapezoid) | 9.9% | 8.5% to 11.0% | -3.0 | -4.1 to -1.8 |
| Duration | Fit started from the physics head | 9.4% | 8.3% to 10.4% | -2.5 | -3.5 to -1.4 |
| Duration | Constant guess | 25.8% | 23.5% to 27.9% | -18.9 | -21.1 to -16.5 |
| Depth | Physics head | 51.2% | 47.0% to 54.9% | | |
| Depth | Simple fit (box + trapezoid) | 9.7% | 8.5% to 10.9% | +41.5 | +37.1 to +45.2 |
| Depth | Fit started from the physics head | 10.2% | 8.8% to 11.7% | +41.1 | +36.5 to +44.9 |
| Depth | Constant guess | 55.3% | 51.0% to 60.1% | -4.1 | -10.6 to +1.6 |
| Mid-time (min) | Physics head | 6.0 | 5.4 to 6.8 | | |
| Mid-time (min) | Simple fit (box + trapezoid) | 5.3 | 4.4 to 6.2 | +0.7 | -0.2 to +1.6 |
| Mid-time (min) | Fit started from the physics head | 4.8 | 4.1 to 5.6 | +1.2 | +0.4 to +1.9 |

## Real transits up to 9.2 h (217)

| Quantity | Method | Typical error | 95% range | Physics head minus this | 95% range |
|---|---|---|---|---|---|
| Duration | Physics head | 9.8% | 8.3% to 11.6% | | |
| Duration | Simple fit (box + trapezoid) | 7.2% | 6.1% to 9.0% | +2.6 | +0.8 to +4.2 |
| Duration | Fit started from the physics head | 6.6% | 5.9% to 8.1% | +3.2 | +1.7 to +4.6 |
| Duration | Constant guess | 26.4% | 23.8% to 30.8% | -16.6 | -20.9 to -13.6 |
| Depth | Physics head | 445.5% | 355.0% to 541.5% | | |
| Depth | Simple fit (box + trapezoid) | 11.6% | 10.2% to 14.7% | +433.9 | +343.8 to +529.7 |
| Depth | Fit started from the physics head | 12.0% | 10.4% to 14.7% | +433.5 | +342.6 to +529.7 |
| Depth | Constant guess | 1176.7% | 829.2% to 1492.2% | -731.1 | -1006.1 to -442.2 |
| Mid-time (min) | Physics head | 7.3 | 6.1 to 8.8 | | |
| Mid-time (min) | Simple fit (box + trapezoid) | 5.2 | 3.8 to 6.6 | +2.1 | +0.8 to +3.8 |
| Mid-time (min) | Fit started from the physics head | 4.3 | 3.2 to 5.8 | +3.0 | +1.6 to +4.2 |

## Real transits longer than 9.2 h (55)

| Quantity | Method | Typical error | 95% range | Physics head minus this | 95% range |
|---|---|---|---|---|---|
| Duration | Physics head | 54.7% | 42.6% to 62.2% | | |
| Duration | Simple fit (box + trapezoid) | 3.6% | 2.2% to 5.1% | +51.0 | +39.2 to +58.4 |
| Duration | Fit started from the physics head | 12.2% | 6.2% to 24.3% | +42.5 | +31.4 to +48.2 |
| Duration | Constant guess | 63.1% | 58.8% to 65.1% | -8.4 | -18.9 to -2.0 |
| Depth | Physics head | 449.6% | 285.6% to 727.4% | | |
| Depth | Simple fit (box + trapezoid) | 16.1% | 10.4% to 22.2% | +433.5 | +270.9 to +711.9 |
| Depth | Fit started from the physics head | 20.6% | 12.1% to 33.3% | +429.0 | +263.7 to +711.5 |
| Depth | Constant guess | 2066.1% | 1234.5% to 3987.5% | -1616.4 | -3438.0 to -888.8 |
| Mid-time (min) | Physics head | 130.4 | 79.3 to 240.2 | | |
| Mid-time (min) | Simple fit (box + trapezoid) | 9.8 | 4.9 to 22.9 | +120.6 | +70.4 to +229.5 |
| Mid-time (min) | Fit started from the physics head | 44.5 | 19.6 to 97.6 | +85.9 | +44.4 to +153.4 |

## Too long or too short on average? (median of estimate / truth)

| Sample | Quantity | Physics head | Simple fit (box + trapezoid) | Fit started from the physics head |
|---|---|---|---|---|
| Artificial transits of M dwarfs | Duration | 0.98 | 0.97 | 0.95 |
| Artificial transits of M dwarfs | Depth | 0.70 | 0.95 | 0.95 |
| Real transits up to 9.2 h | Duration | 1.06 | 1.03 | 1.02 |
| Real transits up to 9.2 h | Depth | 5.46 | 0.96 | 0.96 |
| Real transits longer than 9.2 h | Duration | 0.45 | 0.98 | 0.93 |
| Real transits longer than 9.2 h | Depth | 5.50 | 0.99 | 0.95 |

## Right dip? (mid-time within half a duration of the truth)

| Sample | Physics head | Simple fit (box + trapezoid) | Fit started from the physics head |
|---|---|---|---|
| Artificial transits of M dwarfs | 97.4% | 87.4% | 96.7% |
| Real transits up to 9.2 h | 90.5% | 86.2% | 91.6% |
| Real transits longer than 9.2 h | 76.0% | 94.5% | 80.4% |

## By strength (typical error of the duration)

| Sample | Strength | number | Physics head | Simple fit (box + trapezoid) | Fit started from the physics head |
|---|---|---|---|---|---|
| Artificial transits of M dwarfs | 7-10 | 131 | 10.9% | 30.2% | 20.8% |
| Artificial transits of M dwarfs | 10-15 | 97 | 9.8% | 16.6% | 14.5% |
| Artificial transits of M dwarfs | 15-25 | 114 | 7.5% | 9.9% | 9.4% |
| Artificial transits of M dwarfs | > 25 | 159 | 3.7% | 4.8% | 5.3% |
| Real transits up to 9.2 h | 7-10 | 58 | 14.7% | 15.4% | 11.0% |
| Real transits up to 9.2 h | 10-15 | 44 | 10.8% | 8.8% | 8.9% |
| Real transits up to 9.2 h | 15-25 | 45 | 10.6% | 6.6% | 6.2% |
| Real transits up to 9.2 h | > 25 | 70 | 6.0% | 5.0% | 5.2% |

## Reading (AI-assisted, Claude; written by hand, rerunning the script with the same --md deletes it)

1. **Length and time of the dip are right, also on real planets** (up to 9.2 hours): typical errors 9.8% and 7 minutes. The head points at the right dip slightly more often than the simple fit.
2. **The depth, and with it the planet's size, is useless.** On real transits the head says 5.5 times too deep; on artificial ones it is not measurably better than always saying the same number.
   Rule 1 fails.
3. **Cause: our design, not bad luck.** The network sees the light curve divided by its noise and is never told the noise. A 0.1% dip on a quiet star and a 1% dip on a noisy star look the same to
   it. The depth error of the head follows the noise of the star (slope -0.92 on real stars in logarithms, -1 = it knows nothing about the noise); the fit's error does not follow it.
4. **Against a simple fit** (strongest box, then a trapezoid): the head names the length better on artificial transits (6.9% against 9.9%; for faint dips 10.9% against 30.2%), the fit is better on real
   ones (7.2% against 9.8%) and for long transits. So the head is no replacement for a fit.
5. **No result of the search changes**: planet sizes in the vetting always came from the trapezoid fit, never from the head. Detection does not use the depth either.
6. **Limits.** The catalogue's values have errors of their own, and most come from box or transit fits, which may favour the simple fit. The real stars are mostly bigger and brighter than our M dwarfs.

The cure is tested in `results/physics_head_repair_2026-12-17.md`.
