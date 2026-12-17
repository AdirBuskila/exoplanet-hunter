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

## Update 2 Dec 2026: detached physics head and longer AstroNet (run 6)

AI-assisted (Claude): runs, numbers and this summary. Files: `results/kaggle/2026-12-02/outputs/`.
Test split, 5 seeds per group (seeds 0-4), single models; mean (range). p = Welch t-test.

| Model | Findable R@1% | R@1% (all) | Findable AUC | AUC (all) | ECE | Dice (findable) |
|---|---|---|---|---|---|---|
| TransitUNet, physics head trained jointly | 0.867 (0.854–0.872) | 0.214 | 0.982 | 0.647 | 0.029 | 0.907 |
| TransitUNet, no physics head | 0.908 (0.900–0.916) | 0.240 | 0.986 | 0.659 | 0.017 | 0.929 |
| **TransitUNet, `detach_locator`** | **0.906 (0.892–0.920)** | **0.239** | 0.984 | 0.659 | 0.021 | **0.931** |
| AstroNet CNN, fp32, 40 epochs | 0.867 (0.840–0.886) | 0.217 | 0.974 | 0.645 | 0.025 | – |
| (AstroNet, 20 epochs, 1 seed, run 4) | 0.693 | 0.169 | 0.930 | 0.608 | 0.058 | – |

Physics-head estimates on the 501 findable test transits (median errors, mean over seeds):

| | Rp/Rs (relative) | b (absolute) | Duration (relative) | t0 (hours) |
|---|---|---|---|---|
| Trained jointly | 0.313 | 0.184 | 0.093 | 0.123 |
| `detach_locator` | **0.280** | **0.167** | **0.069** | **0.103** |

Findings:
1. **Detaching the locator removes the detection cost.** `detach_locator` vs no head: findable R@1%
   −0.002 (p = 0.74), i.e. no difference; vs joint training: +0.039 (p = 0.0002).
2. **It also makes the physics estimates better**, not worse: duration error 6.9% vs 9.3%, t0 6.2 vs
   7.4 minutes, and every parameter improves. Likely explanation (not yet tested directly): with joint
   training, the physics loss moved the per-step
   transit logits (the "where is the dip" weights) toward what helps the redraw rather than what marks
   the transit, which hurt both jobs. So the harm came through the locator path.
3. **The AstroNet baseline was under-trained before.** With 40 epochs and 5 seeds it reaches 0.867,
   equal to the jointly trained TransitUNet, and 0.039 below `detach_locator` (p = 0.005). Our model's
   real advantage over this baseline is about 4 points of findable recall (and it also gives per-step
   transit masks and physical parameters, which AstroNet does not); the earlier gap (0.876 vs 0.693)
   was mostly an under-trained baseline.
4. Choice for the detector: **TransitUNet with `detach_locator: true`** (detection of the no-head model
   plus duration/t0 estimates for vetting).

Not done yet: `detach_trunk` (crashed: Kaggle attached the previous dataset version; rerun as run 6b);
the ensemble of the chosen variant; all comparisons share one test split.

## Update 4 Dec 2026: `detach_trunk` (run 6b)

AI-assisted (Claude): runs, numbers and this summary. Files: `results/kaggle/2026-12-04/outputs/`.
`detach_trunk` stops the physics loss from reaching ANY shared layer (encoder, transformer, decoder,
seg logits): only the physics head itself learns from it. Test split, seeds 0-4, mean (range).

| Model | Findable R@1% | R@1% (all) | Findable AUC | ECE | Dice (findable) |
|---|---|---|---|---|---|
| No physics head | 0.908 (0.900–0.916) | 0.240 | 0.986 | 0.017 | 0.929 |
| `detach_locator` | 0.906 (0.892–0.920) | 0.239 | 0.984 | 0.021 | 0.931 |
| `detach_trunk` | 0.907 (0.898–0.914) | 0.240 | 0.986 | 0.020 | 0.929 |

Physics-head median errors on the 501 findable test transits (p = Welch t-test, detloc vs dettrunk):

| | Rp/Rs | b | Duration | t0 (hours) |
|---|---|---|---|---|
| `detach_locator` | **0.280** | **0.167** | **0.069** | **0.103** |
| `detach_trunk` | 0.320 | 0.186 | 0.096 | 0.150 |
| p | 0.008 | 0.0009 | 0.0001 | 0.001 |

Findings:
1. **Detection is the same for all three** (dettrunk vs detloc p = 0.94, vs no head p = 0.73). Once the
   locator path is cut, letting the physics loss also train the shared layers costs nothing.
2. **Those shared layers are what make the physics estimates good.** Cutting them off (dettrunk) makes
   every parameter worse: duration error 9.6% vs 6.9%, t0 9.0 vs 6.2 minutes, about as bad as joint
   training (9.3%, 7.4 min). So the physics loss helps the shared features for parameter estimation;
   the only harmful path was the one into the per-step transit logits.
3. This confirms the choice: **TransitUNet with `detach_locator: true`**. The physics head is now a
   justified second head: no detection cost, and better parameters than either alternative.

## Update 15 Dec 2026: ablations of the chosen detector (run 10)

AI-assisted (Claude): runs, numbers and this summary. Files: `results/kaggle/2026-12-15/outputs/`; scripts
`26_compare_runs.py` (seeds) and `27_star_bootstrap.py` (stars). Replaces the one-seed ablations of 29 Nov.
Reference: TransitUNet + `detach_locator`, seeds 0-4 of run 6. The same model trained again with today's code (seed 0) gave the same
test numbers, so the comparison is clean. Test split, mean (range), p = Welch t-test over seeds against the reference.

| | Chosen detector (n=5) | No transformer (n=5) | No redraw loss (n=5) | No flares / spots / time reversal (n=4) |
|---|---|---|---|---|
| Findable R@1% | 0.906 (0.892-0.920) | 0.886 (0.882-0.892), p = 0.010 | 0.913 (0.910-0.916), p = 0.25 | 0.905 (0.896-0.912), p = 0.87 |
| R@1% (all) | 0.239 | 0.228, p = 0.005 | 0.241, p = 0.55 | 0.235, p = 0.20 |
| Findable AUC | 0.984 | 0.981, p = 0.024 | 0.984, p = 0.54 | 0.981, p = 0.011 |
| Dice (findable) | 0.931 | 0.892, p = 8e-7 | 0.931, p = 0.89 | 0.928, p = 0.06 |
| ECE | 0.021 | 0.018, p = 0.25 | 0.016, p = 0.19 | 0.030, p = 0.09 |
| Rp/Rs error | 0.280 | 0.311, p = 0.003 | 0.263, p = 0.033 | 0.271, p = 0.28 |
| Duration error | 0.069 | 0.071, p = 0.21 | 0.065, p = 0.37 | 0.070, p = 0.83 |
| Flare windows flagged | 0.88% | 0.64%, p = 0.008 | 0.78% | 0.89%, p = 0.93 |
| Parameters | 1.59 M | 1.06 M | 1.59 M | 1.59 M |

A t-test over seeds ignores that all models share the same test stars. So the stars (and the seeds) were also drawn again, 2,000
times (1,184 stars, 501 findable transits). Difference in findable R@1% from the chosen detector:

| | Difference | 95% interval |
|---|---|---|
| No transformer | -0.019 | -0.039 to +0.002 |
| No redraw loss | +0.007 | -0.009 to +0.021 |
| No flares / spots / time reversal | -0.001 | -0.021 to +0.021 |
| AstroNet, 40 epochs (run 6) | -0.039 | -0.066 to -0.007 |

Findings:
1. **The transformer probably helps detection, by about 2 points.** The seeds say yes (p = 0.010), but with other test stars the interval just
   includes zero. It clearly helps to mark WHERE the dip is (Dice 0.931 vs 0.892). Two limits: without it the network is
   also a third smaller, so this does not separate "attention" from "more parameters"; and the plain U-Net flags slightly fewer flare windows.
2. **The redraw-the-dip loss shows no benefit.** Detection, duration and mid-time are the same without it, and the planet-size error is
   if anything smaller (p = 0.033, one of many tests, so weak evidence). The physics head learns from the parameter loss alone.
3. **Synthetic flares, spots and time reversal show no detection benefit**, and flare false alarms are equal (0.88% vs 0.89%). AUC and
   calibration are slightly worse without them.
4. **The lead over AstroNet (about 4 points) also holds when the test stars change.**
5. About 27 tests were made here; p-values between 0.01 and 0.05 are "maybe". No ablation shows that a part can be removed at NO cost, only
   that any cost is smaller than about 2 points (no flares / spots / reversal) or 1 point (no redraw loss).

## Update 15 Dec 2026 (evening): detector and AstroNet on equal terms (run 11)

AI-assisted (Claude): runs, numbers and this summary. Files: `results/kaggle/2026-12-15/outputs/{unet_detloc_inv,astronet_inv}_s*`; scripts 26, 27 and
`29_flipped_windows_groups.py`. "+ flipped" = 25% of the empty training windows are turned upside down and labelled "no transit"
(`p_neg_invert` 0.25), as in the 15 models of the search. Standard split, 5 seeds each, mean (range).

| | Detector | AstroNet | Detector + flipped | AstroNet + flipped |
|---|---|---|---|---|
| Findable R@1% | 0.906 (0.892-0.920) | 0.867 (0.840-0.886) | 0.897 (0.892-0.906) | 0.851 (0.846-0.862) |
| R@1% (all) | 0.239 | 0.217 | 0.238 | 0.215 |
| Findable AUC | 0.984 | 0.974 | 0.977 | 0.970 |
| Flipped noise windows that pass | 11.2% (10.7-11.9%) | 8.8% (7.6-10.0%) | 2.1% (1.7-2.4%) | 2.9% (2.1-3.3%) |
| Flare windows that pass | 0.88% | 0.75% | 1.32% | 1.43% |

Detector + flipped against AstroNet + flipped: findable R@1% +4.6 points (p = 4e-6 over seeds; +2.5 to +7.1 points when the test stars and
seeds are drawn again); flipped windows p = 0.02; flare windows p = 0.35.

Findings:
1. **On equal terms the detector finds about 4.6 points more clear dips than AstroNet**, and this holds for other test stars.
2. **The drop in flipped false alarms comes from the training data, not from our architecture.** AstroNet gains in the same way (8.8% -> 2.9%).
   Without flipped training our model was even worse than AstroNet (11.2% vs 8.8%, p = 0.002). Afterwards it is slightly better (p = 0.02, weak).
3. **Flipped training has a price.** Flare false alarms rise (detector 0.88% -> 1.32%, p = 0.004; AstroNet 0.75% -> 1.43%) and findable AUC falls
   a little (0.984 -> 0.977, p = 0.004). Findable R@1% falls by about 1 point, which seeds alone can explain (p = 0.15).

## Update 15 Dec 2026 (night): attention or just size? (run 12)

AI-assisted (Claude): runs, numbers and this summary. Files: `results/kaggle/2026-12-15/outputs/unet_detloc_notrans_wide_s*`; scripts 26 and 27.
The network without a transformer in run 10 was also a third smaller. Here it gets wider channels until it is as big as the full model.
5 seeds each, test split, mean (range), p against the full model.

| | Full model | No transformer, same size | No transformer, small (run 10) |
|---|---|---|---|
| Parameters | 1.586 M | 1.571 M | 1.056 M |
| Findable R@1% | 0.906 (0.892-0.920) | 0.888 (0.870-0.900), p = 0.03 | 0.886 (0.882-0.892), p = 0.01 |
| R@1% (all) | 0.239 | 0.229, p = 0.015 | 0.228, p = 0.005 |
| Findable AUC | 0.984 | 0.980, p = 0.004 | 0.981, p = 0.02 |
| Dice (findable) | 0.931 | 0.891, p = 1e-7 | 0.892, p = 8e-7 |
| Flare windows flagged | 0.88% | 0.67% | 0.64% |
| Difference when stars are drawn again (95%) | reference | -3.8 to +0.5 points | -3.9 to +0.4 points |

Findings:
1. **Size does not explain the gain.** 49% more parameters without attention change nothing (0.888 vs 0.886, p = 0.79; over stars -1.8 to +1.5 points).
2. **So the advantage of the full model comes from the transformer:** clear for marking where the dip is (Dice 0.93 vs 0.89), and about 2 points for detection.
   The detection part is still not certain for other test stars: both intervals just include zero. The two comparisons use the same full
   models and the same stars, so they are not two independent proofs.

## Update 16 Dec 2026: why the AstroNet baseline sometimes does not start to learn (run 16 and a CPU trial)

AI-assisted (Claude): code, runs, numbers and this summary. Small scale only (the course notebook's size); the full-scale answer is run 17.

Run 16 (GPU, about 560 stars, 40 epochs): findable R@1% on the test stars, seeds 0-3. Learning rate 0.001: 0.66 / 0.00 / 0.00 / 0.02; 0.0003: 0.02 / 0.07 / 0.11 / 0.25.
A lower learning rate is not the cure.

Cause: the spread between windows shrinks from 0.08 after the first block to 0.0001 after the fourth and about 0.00001 at the output of the untrained network.

CPU trial (`scripts/31_astronet_start.py`, 457 light curves of sector 108, 23 findable test dips, so one dip is 4 points):

| Start | Epoch at which the loss leaves 0.693 (seeds 0-3) | Findable R@1% (seeds 0-3) |
|---|---|---|
| PyTorch standard | 5, never, 8, 4 | 0.61, 0.00, 0.74, 0.48 |
| He weights | 3, 2, 2, 2 | 0.61, 0.57, 0.61, 0.61 |
| Batch normalization | 1, 2, 2, 1 | 0.61, 0.70, 0.52, 0.57 |

Both cures make the start reliable. Whether they also make the full-scale baseline better is not known yet.

## Update 16 Dec 2026 (run 17): the strongest AstroNet we can train

AI-assisted (Claude): runs, numbers and this summary. Files: `results/kaggle/2026-12-16/outputs/astronet_{he,norm}_inv_s*`; scripts 26 and 27.
Two cures for AstroNet's vanishing signal, at full scale: He starting weights, and batch normalization after every convolution. Everything else is as in run 11
(both networks trained with flipped noise, 40 epochs, 5 seeds, test split). Mean (range), p against the detector (Welch, over seeds).

| | Detector | AstroNet, standard start | AstroNet, He weights | AstroNet, batch norm |
|---|---|---|---|---|
| Findable R@1% (test) | 0.897 (0.892-0.906) | 0.851 (0.846-0.862), p = 4e-6 | 0.854 (0.844-0.864), p = 8e-6 | 0.862 (0.850-0.882), p = 0.001 |
| Findable R@1% (validation) | 0.918 | 0.873 | 0.872 | 0.866 |
| Detector's lead, test stars drawn again (95%) | reference | +2.4 to +7.0 points | +2.4 to +6.8 points | +1.4 to +5.7 points |
| Findable AUC | 0.977 | 0.970 | 0.962 | 0.968 |
| Flipped noise windows that pass | 2.1% | 2.9%, p = 0.02 | 1.9% | 2.1%, p = 0.85 |
| Flare windows that pass | 1.32% | 1.43%, p = 0.35 | 1.03%, p = 0.03 | 1.08%, p = 0.10 |

Share of injected transits found at 1% false alarms, by strength of the dip (mean of 5 seeds; box search from `results/baseline_mdwarf.json`, same test stars, more
windows per star):

| Strength of the dip | Detector | AstroNet, batch norm | Box search |
|---|---|---|---|
| SNR 0-4 | 2.3% | 1.4% | 1.4% |
| SNR 4-6 | 20.0% | 13.7% | 0.7% |
| SNR 6-8 | 62.0% | 44.7% | 1.9% |
| SNR 8-10 | 74.2% | 68.1% | 3.4% |
| SNR 10-15 | 86.6% | 82.1% | 10.8% |
| SNR 15-25 | 97.0% | 95.6% | 73.3% |
| SNR > 25 | 99.7% | 99.7% | 99.4% |

Findings:
1. **The cures do not clearly make AstroNet find more.** Batch norm is 1.0 point better on the test stars (p = 0.14; -1.2 to +3.6 points over stars) and 0.7 points
   *worse* on the validation stars. At full scale even the standard start wakes up in time. So our baseline was not weak because of its start.
2. **The report compares with the batch-norm version anyway**, because it has the highest test score. Choosing the rival by its test score favours the rival,
   so the lead of **3.6 points (1.4 to 5.7)** is the careful number. Against the standard start it was 4.6.
3. **Correction to the 15 Dec update:** there our detector looked slightly better at rejecting flipped noise (2.1% vs 2.9%). That advantage is gone: both cured AstroNets reach
   1.9-2.1%, and they pass slightly fewer flares. Our advantage is finding dips, not rejecting noise.
4. **The lead sits at faint dips**: SNR 6-8 (81 transits): 62% against 45%. From SNR 15 on, both networks find nearly everything.

**Run 18 (16 Dec, the public course notebook on a Kaggle T4, 16 minutes):** all 15 code cells ran. AstroNet with He weights learned in 4 of 4 trainings: findable R@1% 0.57, 0.50, 0.68, 0.52
(with the standard start 1 of 4 learned in run 16). TransitUNet, one training: 0.64; box search 0.14. With 84 test stars and 44 findable dips the two networks cannot be ranked there.

## Update 17 Dec 2026: the physics head's size estimate was never usable

The Rp/Rs errors of the physics head in this file (about 30%) are not noise but a design fault: the network never sees the star's noise level, so it cannot know the real depth. Duration and
mid-time are right, also on real transits. Details: `physics_head_2026-12-17.md`; cure (`depth_in_noise`): `physics_head_repair_2026-12-17.md`. The ablation "no redraw loss" used the faulty head and is repeated in run 20.
