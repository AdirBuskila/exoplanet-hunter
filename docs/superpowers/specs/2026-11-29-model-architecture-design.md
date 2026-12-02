# Model architecture design: TransitUNet with a physics head

Date: 29 Nov 2026. Written by Claude from the design conversation of 27-29 Nov 2026 with Adir.
Literature behind it: `docs/research_notes/architecture_literature.md`.

Who decided what:
- **Adir decided:** the physics decoder is a second head next to the detector (option B), not the
  detector itself and not dropped. Adir then handed the remaining choices to Claude ("I'm counting on you").
- **Claude proposed, Adir accepted:** everything else below. Adir must be able to defend each choice in
  the oral exam, so every choice has its reason next to it.

## Why
Find single and duo transits around M dwarfs in TESS sectors 99-108 that the standard pipelines miss,
and produce a vetted list of candidates that are not on ExoFOP yet. The course also needs a custom
architecture with a justification, a baseline, and an analysis.

## Goals
1. Beat the box-search baseline (ROC AUC 0.61, recall 0.13 at 1% FPR) on the clean test split, especially
   for SNR 7-25, where the baseline falls from 0.73 to 0.11.
2. Say **where** the dip is (per-time-step output), so that duo transits and the vetting checks get a
   mid-time.
3. Estimate physical transit parameters (Rp/Rs, b, duration, t0) for each detection.
4. Produce calibrated scores with an uncertainty.
5. A clean ablation that tests the scientific claim: **does redrawing the transit with a physics model
   make the detector better at rejecting flares and spots?**

Non-goals: eclipsing-binary classification (left to vetting), centroid/background inputs (the .npz
files don't hold them; a re-download is out of scope for now), period estimation.
Anti-goals: claiming "discoveries"; reporting performance on SNR < 4 injections as if they were findable.

## Approaches considered
1. **1D U-Net + transformer bottleneck + three heads (chosen).** Per-time-step output follows the
   strongest single-transit evidence (PANOPTICON, arXiv:2409.03466; Deep-Transit, arXiv:2108.00670) and
   gives the mid-time for free. Clearly different from Salinas 2025 (window classifier).
   Cost: most complex.
2. CNN tokenizer + transformer + window classifier + physics head (the original plan). Simpler, but close to
   Salinas 2025 (arXiv:2502.07542), which found almost no small planets, and gives no location.
3. Self-supervised stellar-flux predictor + matched filter on the residual (ExoVeil, arXiv:2606.02778).
   Targets variability directly, but two training stages and one unreviewed preprint as evidence.

## The model (`src/transit_hunter/model.py`, `TransitUNet`)
Input: 2 channels x 1024 points (10-min bins, 7.1 days): flux in units of the noise sigma, and a 0/1
"valid" channel (missing points are 0 in the flux channel; the model must know they are missing, not flat).

1. **Encoder:** a stem conv, then 4 stages of residual conv blocks, each halving the length:
   1024 -> 512 -> 256 -> 128 -> 64. Channels 32, 48, 64, 96, 128 (widths are set in `config.py`).
   Why: transits last 3-15 h = 18-90 points; convolutions see the local dip shape.
2. **Transformer bottleneck:** 4 pre-LN layers over the 64 tokens (each token is about 2.7 h), d = 128,
   4 heads, learned position embeddings. Why: 64 tokens see the whole 7 days at once, which is where a
   lone dip can be told from spot wiggles and flares. Salinas 2025 found 4 layers best (2 was worse, 8 no gain).
3. **Decoder:** 4 upsampling stages with skip connections back to 1024 points (U-Net).
4. **Heads:**
   - (a) **Segmentation head:** a transit logit for every time step.
   - (b) **Window head:** a logit for "this window has a transit", from the max and top-k mean of the
     segmentation logits plus pooled transformer tokens.
   - (c) **Physics head (Adir's decision):** a soft-argmax over the segmentation logits gives the
     mid-time t0; decoder features pooled with the same weights go through an MLP to Rp/Rs, b,
     log-duration and a small t0 correction. A differentiable transit model (`torch_transit.py`) redraws
     the transit on the window's time grid in sigma units.

About 1-2M parameters (exact count printed by the training script).

## Differentiable transit model (`src/transit_hunter/torch_transit.py`)
Quadratic limb darkening. The star's disk is split into thin rings; the blocked light is the sum over
rings of ring brightness x (overlap area of the planet's disk with the ring). The circle-overlap area
has a closed form, so everything is differentiable in PyTorch and runs batched on the GPU.
The planet moves on a straight line across the disk (fine for single transits, period > 20 d:
a/Rs > 30 for M dwarfs). Exposure time is handled by averaging 5 sub-samples per 10-min bin, like the
batman injection. Limb darkening is fixed at u1 = 0.4, u2 = 0.25 (middle of the injection ranges).
A test checks it against batman.

## Training data changes (`dataset.py`, new `augment.py`)
- **Labelled negatives (Claude's call, accepted):** synthetic M-dwarf flares (Davenport 2014 template;
  random size and number) and spot modulation (1-2 sinusoids, rotation period 0.2-5 d) are added to
  windows independently of the transit label, before detrending. Flare points that the real pipeline
  would have clipped (> 5 sigma) are removed in the same way. EBs are NOT a class; vetting handles them.
- **SNR curriculum:** in early epochs, an injected transit below the current SNR floor is made bigger
  until it reaches the floor. The floor goes linearly from 15 to 0 over the first 60% of epochs; after
  that, the natural distribution. (Gravitational-wave searches use this: arXiv:1711.07966.)
- **Augmentation:** time reversal (p = 0.5, skipped when a synthetic flare was added, because a
  reversed flare is not a real shape).
- **Gap channel** as above.

## Loss
`L = BCE(window) + BCE(per step) + Dice(per step, positives) + lambda_phys * L_phys`, where
`L_phys` (on windows with a transit only) = MSE between the redrawn transit and the data, plus L1 on the
parameters (log Rp/Rs, b, log duration, t0). lambda_phys = 0.5.

## Baseline (`AstroNetCNN`)
An AstroNet-style 1D CNN (Shallue & Vanderburg 2018: conv blocks 16-256 with max-pooling, then dense
layers), on the same non-folded 2-channel windows, window loss only. Plus the box search already done.

## Evaluation (`metrics.py`, in the training script)
On the validation split during training, and the test split at the end:
ROC AUC; recall at 1% FPR; completeness by SNR bin; the same restricted to SNR >= 7 ("findable");
per-step Dice; parameter errors on detected transits; ECE before and after temperature scaling.

## Uncertainty
Ensemble of 5 models with different seeds (separate Kaggle runs), averaged after temperature scaling.
The spread across members is the uncertainty.

## Ablations (the scientific claim)
1. Full model.
2. No reconstruction loss (parameter loss only).
3. No physics head (lambda_phys = 0).
4. No synthetic flares/spots.
Compare false positives on real windows with flares, and completeness at SNR 7-25.

## Compute
Kaggle T4, mixed precision, 25 GPU-h/week. One training run is planned at <= 3 h, so the full plan
(baseline + full model + 3 ablations + 4 more ensemble members) fits in about 2 weeks.
The job runs from `kaggle/job/job.yaml` (`job: train` with a `train:` block), like the smoke job.

## Left to the builder
Exact widths and learning rate are in config and may be tuned. The search over whole sectors
(sliding windows + merging the per-step curves) is the next step after training and is not part of
this design.
