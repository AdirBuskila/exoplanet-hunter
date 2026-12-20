# Repaired physics head (run 20, depth_in_noise) on real transits

AI-assisted (Claude), `scripts/42_physics_head_check.py`; run 20's five `unet_detloc_noise_s0-4` (`--models`; same rules and transits as `results/physics_head_2026-12-17.md`), clear transits (signal-to-noise ratio >= 7); real transits: TOI list of 2026-12-16.
Typical error = median of |estimate / truth - 1|, for the mid-time in minutes. A negative difference means that the physics head is better.

## Artificial transits of M dwarfs (501)

| Quantity | Method | Typical error | 95% range | Physics head minus this | 95% range |
|---|---|---|---|---|---|
| Duration | Physics head | 7.2% | 6.3% to 8.1% | | |
| Duration | Simple fit (box + trapezoid) | 9.9% | 8.5% to 11.0% | -2.7 | -4.0 to -1.4 |
| Duration | Fit started from the physics head | 9.3% | 8.3% to 10.4% | -2.1 | -3.3 to -1.1 |
| Duration | Constant guess | 25.8% | 23.5% to 27.9% | -18.6 | -20.9 to -16.1 |
| Depth | Physics head | 9.8% | 8.6% to 10.9% | | |
| Depth | Simple fit (box + trapezoid) | 9.7% | 8.5% to 10.9% | +0.1 | -1.3 to +1.4 |
| Depth | Fit started from the physics head | 10.2% | 8.8% to 11.5% | -0.4 | -1.7 to +0.9 |
| Depth | Constant guess | 55.3% | 51.0% to 60.1% | -45.6 | -50.5 to -41.0 |
| Mid-time (min) | Physics head | 5.9 | 5.3 to 6.7 | | |
| Mid-time (min) | Simple fit (box + trapezoid) | 5.3 | 4.4 to 6.2 | +0.6 | -0.1 to +1.4 |
| Mid-time (min) | Fit started from the physics head | 4.9 | 4.0 to 5.6 | +1.0 | +0.4 to +1.8 |

## Real transits up to 9.2 h (217)

| Quantity | Method | Typical error | 95% range | Physics head minus this | 95% range |
|---|---|---|---|---|---|
| Duration | Physics head | 9.8% | 8.6% to 11.2% | | |
| Duration | Simple fit (box + trapezoid) | 7.2% | 6.1% to 9.0% | +2.6 | +0.9 to +4.0 |
| Duration | Fit started from the physics head | 6.5% | 5.6% to 7.9% | +3.3 | +2.0 to +4.6 |
| Duration | Constant guess | 26.4% | 23.8% to 30.8% | -16.6 | -20.9 to -13.8 |
| Depth | Physics head | 12.0% | 10.3% to 14.2% | | |
| Depth | Simple fit (box + trapezoid) | 11.6% | 10.2% to 14.7% | +0.5 | -2.7 to +2.5 |
| Depth | Fit started from the physics head | 12.2% | 10.5% to 14.9% | -0.2 | -2.6 to +1.9 |
| Depth | Constant guess | 1176.7% | 829.2% to 1492.2% | -1164.6 | -1479.9 to -817.3 |
| Mid-time (min) | Physics head | 6.6 | 5.7 to 7.9 | | |
| Mid-time (min) | Simple fit (box + trapezoid) | 5.2 | 3.8 to 6.6 | +1.5 | +0.3 to +3.1 |
| Mid-time (min) | Fit started from the physics head | 4.2 | 3.0 to 5.5 | +2.4 | +1.3 to +3.6 |

## Real transits longer than 9.2 h (55)

| Quantity | Method | Typical error | 95% range | Physics head minus this | 95% range |
|---|---|---|---|---|---|
| Duration | Physics head | 52.0% | 35.5% to 63.4% | | |
| Duration | Simple fit (box + trapezoid) | 3.6% | 2.2% to 5.1% | +48.4 | +32.4 to +59.5 |
| Duration | Fit started from the physics head | 9.5% | 5.6% to 16.5% | +42.5 | +27.7 to +51.1 |
| Duration | Constant guess | 63.1% | 58.8% to 65.1% | -11.1 | -26.2 to -0.9 |
| Depth | Physics head | 67.5% | 43.5% to 82.6% | | |
| Depth | Simple fit (box + trapezoid) | 16.1% | 10.4% to 22.2% | +51.4 | +27.8 to +66.6 |
| Depth | Fit started from the physics head | 21.0% | 14.1% to 32.3% | +46.5 | +23.3 to +60.7 |
| Depth | Constant guess | 2066.1% | 1234.5% to 3987.5% | -1998.6 | -3927.8 to -1173.8 |
| Mid-time (min) | Physics head | 107.5 | 63.3 to 191.8 | | |
| Mid-time (min) | Simple fit (box + trapezoid) | 9.8 | 4.9 to 22.9 | +97.7 | +55.0 to +180.0 |
| Mid-time (min) | Fit started from the physics head | 38.8 | 14.1 to 70.7 | +68.7 | +34.2 to +131.1 |

## Too long or too short on average? (median of estimate / truth)

| Sample | Quantity | Physics head | Simple fit (box + trapezoid) | Fit started from the physics head |
|---|---|---|---|---|
| Artificial transits of M dwarfs | Duration | 0.97 | 0.97 | 0.96 |
| Artificial transits of M dwarfs | Depth | 0.94 | 0.95 | 0.95 |
| Real transits up to 9.2 h | Duration | 1.06 | 1.03 | 1.02 |
| Real transits up to 9.2 h | Depth | 0.98 | 0.96 | 0.96 |
| Real transits longer than 9.2 h | Duration | 0.48 | 0.98 | 0.93 |
| Real transits longer than 9.2 h | Depth | 0.45 | 0.99 | 0.96 |

## Right dip? (mid-time within half a duration of the truth)

| Sample | Physics head | Simple fit (box + trapezoid) | Fit started from the physics head |
|---|---|---|---|
| Artificial transits of M dwarfs | 97.4% | 87.4% | 97.0% |
| Real transits up to 9.2 h | 90.8% | 86.2% | 91.7% |
| Real transits longer than 9.2 h | 79.6% | 94.5% | 82.5% |

## By strength (typical error of the duration)

| Sample | Strength | number | Physics head | Simple fit (box + trapezoid) | Fit started from the physics head |
|---|---|---|---|---|---|
| Artificial transits of M dwarfs | 7-10 | 131 | 10.6% | 30.2% | 21.3% |
| Artificial transits of M dwarfs | 10-15 | 97 | 9.8% | 16.6% | 13.2% |
| Artificial transits of M dwarfs | 15-25 | 114 | 7.3% | 9.9% | 9.5% |
| Artificial transits of M dwarfs | > 25 | 159 | 4.4% | 4.8% | 5.3% |
| Real transits up to 9.2 h | 7-10 | 58 | 14.0% | 15.4% | 10.7% |
| Real transits up to 9.2 h | 10-15 | 44 | 10.8% | 8.8% | 8.9% |
| Real transits up to 9.2 h | 15-25 | 45 | 11.0% | 6.6% | 5.8% |
| Real transits up to 9.2 h | > 25 | 70 | 7.2% | 5.0% | 5.0% |

## Reading (written by hand, daily task 20 Dec)

- The repair works on REAL transits too: depth error 445% (old head, 17 Dec) -> **12.0%** (217 real transits up to 9.2 h), as good as the simple box + trapezoid fit (11.6%).
  On artificial M dwarf transits 9.8%. So the 17 Dec rule 1 ("works on real transits": duration and depth better than a constant guess) now holds for depth too.
- Duration (9.8%) and mid-time (6.6 min) are as before: the simple fit is still a little better on real transits; starting the fit from the head is best.
- Nothing downstream changes: vetting takes sizes from the trapezoid fit. The head is now a usable second size estimate, and the custom part of the network is honest about size.
