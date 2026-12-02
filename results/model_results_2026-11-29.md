# First model results — 29 Nov 2026

AI-assisted (Claude): runs, numbers and this summary. All numbers are on the **test split** (2,119
light curves of 1,376 clean M dwarfs that no model saw in training; 4,536 windows of 7.1 days, about half
with an injected transit). "Findable" = injected transits with SNR >= 7; "R@1%" = fraction of injected
transits recovered when only 1% of empty windows are allowed to score higher (recall at 1% false-positive
rate). "Flare FPR" = fraction of transit-free test windows with synthetic flares (+ spots on half) that
score above that same 1% threshold.

## Main result: TransitUNet vs the box search

| Model | ROC AUC | R@1% | Findable AUC | Findable R@1% | ECE | Flare FPR |
|---|---|---|---|---|---|---|
| Box search (matched filter, 25 Nov) | 0.609 | 0.13 | — | — | — | — |
| TransitUNet, one model (5 seeds: range) | 0.637–0.652 | 0.205–0.219 | 0.974–0.985 | 0.854–0.872 | 0.013–0.050 | 0.006–0.009 |
| **TransitUNet, ensemble of 5** | **0.654** | **0.217** | **0.986** | **0.876** | **0.010** | **0.006** |
| AstroNet-style CNN baseline | not valid yet (see below) | | | | | |

Recovered at 1% FPR, by SNR:

| SNR | 0-4 | 4-6 | 6-8 | 8-10 | 10-15 | 15-25 | > 25 |
|---|---|---|---|---|---|---|---|
| Box search | ≤ 0.03 | ≤ 0.03 | ≤ 0.03 | ≤ 0.03 | 0.11 | 0.73 | 0.99 |
| Ensemble | 0.01 | 0.13 | 0.47 | 0.69 | 0.87 | 0.97 | 0.99 |

The overall AUC stays modest (0.65) because 69% of the injections have SNR < 4, which no method can find.
Caveat: the box-search numbers used the same test stars but different random injections (3 passes,
non-deterministic, seed 123); the distribution of injections is the same.

Physics head (ensemble mean, findable transits, n = 501): median errors Rp/Rs 30%, impact parameter 0.18,
duration 8.5%, mid-time 0.1 h (6 min). Duration and mid-time are good; Rp/Rs and b are degenerate in a
single noisy transit (a grazing big planet and a central small one look alike), as expected.

## Ablations (one seed each; compare with the 5-seed range of the full model above)

| Variant | Findable R@1% | R@1% | ECE | Flare FPR |
|---|---|---|---|---|
| Full model (seeds 0-4) | 0.854–0.872 | 0.205–0.219 | 0.013–0.050 | 0.006–0.009 |
| No reconstruction loss (parameter loss only) | 0.874 | 0.225 | 0.013 | 0.007 |
| **No physics head at all** | **0.912** | **0.241** | 0.029 | 0.008 |
| No synthetic flares/spots in training | 0.884 | 0.217 | 0.010 | 0.006 |

What this says (honestly):
1. **The physics head does not help detection; it costs some.** Without it, findable recall is 0.912,
   above the whole 5-seed range of the full model (0.854–0.872). This is the test of the claim in the
   design, and the answer is "no" for detection. The physics head is still useful for its parameters
   (duration 8.5%, t0 6 min) for vetting. Options for Adir: keep it with its gradient cut off from the
   detector (`detach_locator: true`, already implemented), or train detector and physics head in two
   stages. Needs more seeds before a final claim.
2. **Synthetic flares/spots did not change the flare false-alarm rate** (0.6% with and without). The
   real light curves already contain real flares, and the pipeline clips flare peaks, so the model
   learns them anyway. Not a reason to drop them yet (one seed), but not a result to claim.
3. The reconstruction loss adds nothing over the parameter loss alone.

## Bugs found and fixed on the way (details in `results/kaggle/2026-11-29/run1_nan_bug/NOTE.md`)
- Run 1: synthetic spot amplitudes scaled with the star's noise without a cap; on the faintest stars
  (25% noise) the flux went through zero, values reached 47,000 sigma, fp16 overflowed to NaN and broke
  BatchNorm. Fixed (spots <= 5%, flares <= 100%), and bad batches are now skipped and counted.
- AstroNet baseline: its conv layers die (all outputs exactly 0) when trained in fp16 on the GPU (runs
  1-2), but it trains in fp32 on CPU. The fp32 GPU test in run 3 never started because cold data loading
  on Kaggle took 65 min and counted against the 1 h budget. Fixed (threaded loading; the budget now
  counts training only). **The baseline is queued for the 09:00 run on 30 Nov.**

## Files
- Run 2 (unet_full_s0): `results/kaggle/2026-11-29/run2/outputs/`
- Run 3 (ablations, seeds 1-4): `results/kaggle/2026-11-29/outputs/`
- Ensemble: `results/ensemble_unet_full.json` (`scripts/08_evaluate_ensemble.py`)
- GPU used this week (from Sat 28 Nov): 4.4 h of 25 h.

## Update 30 Nov 2026: AstroNet baseline (run 4) and physics-head seeds (run 5)

AI-assisted (Claude): runs, numbers and this summary.

**AstroNet-style CNN baseline, fp32, 1 seed, 20 epochs (best epoch 19):** ROC AUC 0.608, R@1% 0.169,
findable AUC 0.930, findable R@1% 0.693, ECE 0.058, flare FPR 0.013. Files:
`results/kaggle/2026-11-30/run4/outputs/`. One seed, and it was still improving at the end, so a longer
multi-seed run is needed for a like-for-like comparison with TransitUNet.

**Physics head: 5 seeds with it vs 5 seeds without it** (same settings, seeds 0-4, single models, same
test split). Files: `results/kaggle/2026-11-30/outputs/` (seeds 1-4), seed 0 from run 3.

| Metric | With physics head (mean, range) | Without (mean, range) | Welch t-test p |
|---|---|---|---|
| Findable R@1% | 0.868 (0.854–0.872) | **0.908 (0.900–0.916)** | 0.00003 |
| R@1% (all) | 0.214 (0.205–0.219) | **0.240 (0.237–0.244)** | 0.00008 |
| Findable AUC | 0.982 (0.974–0.985) | 0.986 (0.985–0.987) | 0.085 |
| ROC AUC (all) | 0.647 (0.637–0.652) | 0.659 (0.655–0.663) | 0.007 |

Every run without the physics head beats every run with it on recall at 1% FPR. The difference in
findable recall is 0.04, about 20 of the 501 findable test transits. So the 29 Nov finding holds: **the
physics head, trained jointly as it is now, costs detection.** Caveats: all runs share one test set (the
seeds change the start weights and the training injections, not the test windows); 5 seeds per group;
the no-physics ensemble has not been evaluated yet. Not tested: whether `detach_locator: true` or
two-stage training removes the cost while keeping the duration/t0 estimates.

GPU used this week (from Sat 28 Nov): 5.75 h of 25 h.
