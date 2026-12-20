# Run 20: the repaired physics head at full scale (19 Dec 2026)

Written by the daily task (Claude), run 09:30. Kaggle run 20 finished 19 Dec 06:22 UTC (2.76 GPU h, all 10 models complete, 270 tests passed on Kaggle).

## What was tested
The physics head (the part of the network that estimates the planet's size Rp/Rs, the impact parameter b, the transit duration and
the mid-time t0) was never told how noisy the star is, so it could not turn "how strong is the dip" into "how deep is the dip":
its planet size was useless (`results/physics_head_2026-12-17.md`). The cure, `model_kw: {depth_in_noise: true}`, gives it the noise
level (`results/physics_head_repair_2026-12-17.md`, small scale). Run 20 tests it at full scale, 5 seeds each:
- `unet_detloc_noise_s0-4`: chosen detector + `depth_in_noise`;
- `unet_detloc_noise_norecon_s0-4`: the same without the "redraw the dip" loss (the old ablation of that loss used the faulty head).

Rule, fixed on 17 Dec before the run: `depth_in_noise` becomes the recommended detector if findable recall is not more than 1 point lower
(mean of 5) and the Rp/Rs error is below half of the old one. The redraw loss is called useful only if recall, duration or Rp/Rs is
better with it over the whole 95% range. The searches are not repeated.

## Against the chosen detector (`scripts/26_compare_runs.py`, mean of 5 seeds, lowest-highest, Welch p)

| metric (test split) | chosen detector `unet_detloc_inv` | + depth_in_noise | + depth_in_noise, no redraw loss |
|---|---|---|---|
| findable recall at 1% false alarms | 0.897 (0.892-0.906) | 0.897 (0.886-0.904), -0.001, p = 0.84 | 0.897 (0.886-0.904), -0.000, p = 0.93 |
| findable AUC | 0.977 | 0.975, p = 0.42 | 0.976, p = 0.73 |
| calibration error (ECE) | 0.027 | 0.026 | 0.027 |
| **Rp/Rs error (median, relative)** | **0.282 (0.269-0.295)** | **0.064 (0.057-0.071), p = 1e-8** | **0.064 (0.054-0.075), p = 4e-10** |
| b error (median, absolute) | 0.165 | 0.178, +0.013, p = 0.0006 | 0.173, +0.008, p = 0.017 |
| duration error (median, relative) | 0.069 | 0.071, p = 0.14 | 0.071, p = 0.5 |
| t0 error (median, hours) | 0.100 | 0.098, p = 0.53 | 0.106, p = 0.09 |

## The redraw loss (with it minus without it, 95% interval of the difference)

| metric | difference | 95% interval | p |
|---|---|---|---|
| findable recall | -0.000 | (overlapping ranges) | 0.93 |
| Rp/Rs error | +0.0004 | -0.010 to +0.011 | 0.94 |
| duration error | +0.0009 | -0.004 to +0.006 | 0.70 |
| t0 error (h) | -0.0074 (0.4 min better) | -0.0138 to -0.0010 | 0.03 |
| b error | +0.0049 | -0.001 to +0.011 | 0.10 |

## Decisions (by the fixed rule)
1. **`depth_in_noise` passes**: recall unchanged (-0.1 point, limit 1 point) and the Rp/Rs error falls from 28.2% to 6.4%,
   far below half of the old one (14.1%). It becomes the recommended detector setting.
   Cost: b (where the planet crosses the star) gets slightly worse (+0.013); b is the hardest parameter and is not used by the search or vetting.
2. **The redraw loss is not called useful**: none of recall, duration or Rp/Rs is better with it. Only t0 is better, by 0.4 minutes
   (p = 0.03 among 9 metrics: "maybe", and t0 is not one of the rule's metrics). It stays switched on (it is the default and does no harm).
3. **The searches are not repeated** (fixed before the run): they used the detection score, which is unchanged. Planet sizes of
   candidates still come from the trapezoid fit, not the head.

## Not done (Adir's pause: no heavy work on this PC)
Script 27 and script 42 (the head's estimates on real known transits) need model scoring on the CPU; to run when the PC is free.

## Update 20 Dec (run 21:30): drawing the test stars again (`scripts/27_star_bootstrap.py`)
AI-assisted (Claude), daily task. The t-test above is over seeds only; all seeds see the same test stars. Script 27 scores every model
on the test split again on this PC, then draws the 1,184 test stars (and the 5 seeds of each group) again with replacement, 2,000 times.
Each draw gives the difference in findable recall at 1% false alarms against the chosen detector.

| group | findable R@1% | difference | 95% interval | share of draws <= 0 |
|---|---|---|---|---|
| chosen detector `unet_detloc_inv` (n=5) | 0.898 | reference | | |
| + depth_in_noise (n=5) | 0.897 | -0.001 | -0.013 to +0.013 | 0.50 |
| + depth_in_noise, no redraw loss (n=5) | 0.897 | -0.001 | -0.015 to +0.013 | 0.52 |

Every rescored model matches its Kaggle metrics.json (within 0.002). Result: the repaired size head costs nothing measurable in
detection, also when the test stars change: the interval is centred on zero. The decision of 19 Dec stands.
Cache: `results/kaggle/2026-12-20/star_bootstrap_run19_20.npz` (git-ignored).
