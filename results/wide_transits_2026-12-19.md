# Run 19: longer transits in training (19 Dec 2026)

Written by the daily task (Claude), run 05:30. Kaggle run 19 finished 19 Dec 03:00 UTC (3.0 GPU h, all 10 models complete).

## What was tested
On 272 clear real single transits found by other teams (`results/known_single_transits_2026-12-16.md`) both networks miss most transits
longer than 9.2 hours. Our artificial training transits belong to small, dense M dwarfs, so 99% of them are shorter than that.
Run 19 trains with `p_wide_rho 0.3`: 30% of the artificial training transits get the length they would have around a less dense star.
Detector (TransitUNet, `detach_locator`, flipped negatives) and the batch-norm AstroNet baseline, 5 seeds each; all else as in runs 11 and 17.

Rule, fixed on 16 Dec before the run: the wide training becomes the recommended one only if (1) more long REAL transits are found AND
(2) the recall on the M dwarf test set (findable dips, 1% false alarms) falls by at most 1 point. The finished searches are not repeated either way.

## M dwarf test set (`scripts/26_compare_runs.py`, mean of 5 seeds, lowest-highest)

| model | normal training | wide training | difference | Welch p |
|---|---|---|---|---|
| Detector, findable R@1% | 0.897 (0.892-0.906) | 0.887 (0.882-0.892) | -1.04 points | 0.008 |
| AstroNet, findable R@1% | 0.862 (0.850-0.882) | 0.842 (0.826-0.858) | -2.0 points | 0.047 |
| Detector, findable AUC | 0.977 | 0.976 | -0.000 | 0.84 |
| Detector, duration error | 0.069 | 0.069 | 0.000 | 0.78 |
| Detector, t0 error (h) | 0.100 | 0.101 | +0.001 | 0.8 |

References: `unet_detloc_inv_s0-4` (run 11, 15 Dec) and `astronet_norm_inv_s0-4` (run 17, 16 Dec); same test split and code.
The test set has 501 findable windows, so one window is 0.2 points: the detector's drop of 1.04 points is about 5 windows per model.
Every wide detector seed (0.882-0.892) is below four of the five normal seeds.

## Decision
Condition (2) fails for the detector (1.04 > 1 point, narrowly) and clearly for AstroNet. So, by the fixed rule, **the normal training stays
the recommended one**, whatever the long real transits show. Nothing that is finished changes (the searches used the normal models).

Not done yet (heavy CPU work is paused at Adir's request of 17 Dec): condition (1), `scripts/38_known_single_transits.py` with the wide
models on the 272 real transits (all and > 9.2 h), and the star bootstrap (`scripts/27_star_bootstrap.py`). They are still worth running as
information for the report: if wide training finds clearly more long real transits, that is a trade-off worth naming in "future work"
(e.g. a separate model for longer transits), even though it does not change the detector.

## What this means in plain words
Teaching the networks that transits can be longer made them a little worse at the short M dwarf transits they are built for.
Whether it bought anything on long transits is still to be measured.

## Update 20 Dec (run 21:30): drawing the test stars again (`scripts/27_star_bootstrap.py`)
AI-assisted (Claude), daily task. Same method as in `results/physics_head_run20_2026-12-19.md` (1,184 test stars, 2,000 draws).

| group | findable R@1% | difference | 95% interval | share of draws <= 0 |
|---|---|---|---|---|
| chosen detector `unet_detloc_inv` (n=5) | 0.898 | reference | | |
| wide transits `unet_detloc_wide` (n=5) | 0.887 | -0.010 | -0.026 to +0.005 | 0.89 |

The wide training loses about 1 point on M dwarfs; over stars the loss is not certain (the interval reaches +0.5 points), but in 89% of
draws it is a loss. Together with the real-transit test (`results/known_single_transits_wide_2026-12-20.md`: long transits 17% -> 61%,
shorter ones unchanged) the decision stands: normal training for the M dwarf search; wide training is a "future work" point for longer transits.
