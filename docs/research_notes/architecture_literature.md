# Architecture literature scan (27 Nov 2026)

AI-assisted (Claude): a research subagent searched arXiv/ADS on 27 Nov 2026. Claims are as reported
in the abstracts/papers it could open; items marked "unverified" were not checked in full.

## Non-folded / single-transit DL
- Olmschenk+ 2021 (arXiv:2101.10919): 1D CNN on whole 1000-pt FFI light curves, balanced batches of
  negatives/EBs/planets + injections. 181 candidates. No AUC reported.
- Malik+ 2022 PlaNet (arXiv:2211.06903): residual 1D CNN, ~1.05M params, 2500 pts at 14 min, soft labels
  from Planet Hunters volunteers. ROC AUC 0.835. Synthetic-only training was worse than real labels.
- Salinas+ 2025 (arXiv:2502.07542): 2 conv + 4-layer transformer (d=512), 3 channels (flux, centroid,
  background). AUC 0.88; 214 candidates (88 single). Ablations: d=128 -> 0.80, no background -> 0.85,
  no injections -> 0.86. Found almost no small planets.
- Dvash+ 2022 (arXiv:2203.08017): 1D U-Net segmentation, Dice + adversarial loss; poor below S/N ~10.
- Vivien+ 2025 PANOPTICON (arXiv:2409.03466): U-Net-type single-transit segmenter for PLATO;
  >85% recovery at FAR < 0.01%. Strongest evidence for per-time-step output.
- Cui+ 2022 Deep-Transit (arXiv:2108.00670): YOLO-style detection on LC images; ~90% P/R at SNR > 6.
- ExoVeil 2026 (arXiv:2606.02778, single author, unreviewed): masked transformer predicts stellar flux,
  matched filter on residuals, conformal prediction.
- Salinas+ Oct 2026 (arXiv:2610.24882): CNN estimates depth/duration/t0 of single transits with
  calibrated uncertainties; 169 new candidates in S27-60. **Adjacent to our physics head: cite and differentiate.**
- Javed 2026 (arXiv:2608.01101, single author): period from single-transit duration via Kepler's law.
- Non-DL: Montalto+ 2020 (arXiv:2008.09832), Gill+ 2020 NGTS-11b (arXiv:2005.00006),
  Hawthorn+ 2024 duotransits (arXiv:2310.17268).
- No S4/Mamba transit paper found (novel but unproven).

## Window score vs per-time-step
- Per-step evidence: PANOPTICON, Deep-Transit, FCN4Flare (arXiv:2407.21240, masked Dice for flares),
  PhaseNet/EQTransformer in seismology. No head-to-head low-SNR comparison found.
- Nothing beats the matched-filter limit: injections at SNR < 4 are not recoverable by any shown method.

## Physics decoders
- Differentiable transit models exist: PyLightcurve-torch (arXiv:2011.02030), exoplanet/jaxoplanet.
- No published evidence that a physics decoder improves DETECTION; evidence is for parameter estimation.
  Plausible benefit: reconstruction residual rejects flares/spots. Testable as an ablation.

## Training tricks
- Injection into real noise (all of the above); keep real-data validation (PlaNet).
- SNR curriculum, high to low: gravitational-wave work (arXiv:1711.07966, arXiv:1903.03105).
- Augment: time reversal (not for flare negatives), roll, segment swap, dropout, noise transplant.
- Balanced batches; Dice for per-point output; focal loss untested in transit work.
- Calibration: temperature scaling (arXiv:1706.04599), deep ensembles (arXiv:1612.01474), conformal;
  ExoMiner already well calibrated (arXiv:2111.10009); PlaNet lists calibration as missing.
- Flares: stella (arXiv:2005.07710), ~250k TESS 2-min flares (arXiv:2409.02540). Inject flares/spots as negatives.
- Extra channels (centroid, background) helped Salinas 2025; our SPOC files carry MOM_CENTR and SAP_BKG
  (unverified whether our .npz kept them).

## Size
- 1-5M params CNN/U-Net or CNN + 2-4-layer transformer (d=128-256) with mixed precision: a few T4 hours
  per run (estimate). Leaves room for ablations and a 5-member ensemble in 25 h/week.
