# Vetting checks on injected planets - 2026-12-08

AI-assisted (Claude), daily task. Script: `scripts/11_vet_events.py --injection-test`.

Fake planets put into 2000 real clean M-dwarf light curves (one each, seed 2026; star's own TIC
radius and density; Rp 0.8-12 Earth radii, P 20-400 d, b 0-0.9; only SNR >= 7). Each is vetted with its
true start and end. **Every flag here is a real planet the checks would wrongly reject.**

- Passed every check: **92.8%** (1857 of 2000)

| Flag | Share of planets flagged |
|---|---|
| `vanishes_local_detrend` | 5.9% |
| `too_big_for_planet` | 0.0% |
| `too_long_for_star` | 0.0% |
| `v_shaped` | 0.8% |
| `flux_step` | 0.4% |
| `asymmetric` | 0.4% |
| `not_vettable` | 0.0% |

| SNR | n | passed |
|---|---|---|
| 7-10 | 415 | 76.6% |
| 10-15 | 391 | 91.0% |
| 15-25 | 399 | 98.2% |
| 25-50 | 411 | 99.5% |
| 50-inf | 384 | 99.5% |

Medians: local-detrend SNR 16.1, implied radius 6.58 R_earth (true 6.43), minimum period 60 d, trapezoid shape 0.43, red-noise factor beta 1.34.

Thresholds: `VetThresholds(max_radius_earth=22.0, max_min_period_d=3650.0, v_shape=0.9, v_shape_min_snr=10.0, step_frac=0.5, asym_frac=0.5, min_sigma=3.0, depth_mismatch_sigma=3.0, min_local_snr=5.0)`.
## Notes (daily task, 8 Dec)
- **Red-noise fix.** The first run of this test (same 2000 planets) used white-noise error bars for the
  flux-step and asymmetry checks: they wrongly flagged 4.2% and 2.1% of the planets, and only 89.8% passed.
  M-dwarf light curves have correlated ("red") noise from spots and instrument drifts, so averages over a
  few hours scatter more than sigma/sqrt(n). The errors are now multiplied by the red-noise factor beta
  (Pont, Zucker & Queloz 2006), measured on each light curve; median beta = 1.34. Flags fell to 0.4% each.
- **Biggest remaining cost: `vanishes_local_detrend` (5.9%), almost all at search SNR 7-10.** The local
  quadratic detrend and the local noise give a lower SNR than the search's whole-light-curve numbers. A
  threshold of 5 keeps 76.6% of planets at SNR 7-10; Adir may prefer to lower it (e.g. 4) and accept more
  noise events.
- `too_big_for_planet` and `too_long_for_star` never fire on planets (by construction they should not:
  all injected planets are <= 12 Earth radii with physical orbits). Their job is to reject eclipsing
  binaries and blends; that side (how many false positives each check removes) is measured on the real
  search events and on known eclipsing binaries, next.
- The planets were vetted with their TRUE start and end. Real events come with the search's start/end,
  which can be off by ~10-30 minutes; that will cost a little more.
