# Vetting checks on injected planets - 2026-12-13

AI-assisted (Claude), daily task. Script: `scripts/11_vet_events.py --injection-test`.

Fake planets put into 2000 real clean M-dwarf light curves (one each, seed 2026; star's own TIC
radius and density; Rp 0.8-12 Earth radii, P 20-400 d, b 0-0.9; only SNR >= 7). Each is vetted with its
true start and end. **Every flag here is a real planet the checks would wrongly reject.**

- Passed every check: **91.8%** (1836 of 2000)

| Flag | Share of planets flagged |
|---|---|
| `vanishes_local_detrend` | 5.9% |
| `too_big_for_planet` | 0.0% |
| `too_long_for_star` | 0.0% |
| `v_shaped` | 0.8% |
| `flux_step` | 0.4% |
| `asymmetric` | 0.4% |
| `secondary_dip` | 1.1% |
| `duo_no_period` | 0.0% |
| `not_vettable` | 0.0% |

| SNR | n | passed |
|---|---|---|
| 7-10 | 415 | 75.2% |
| 10-15 | 391 | 90.8% |
| 15-25 | 399 | 98.2% |
| 25-50 | 411 | 97.8% |
| 50-inf | 384 | 97.7% |

Medians: local-detrend SNR 16.1, implied radius 6.58 R_earth (true 6.43), minimum period 60 d, trapezoid shape 0.43, red-noise factor beta 1.34.

Thresholds: `VetThresholds(max_radius_earth=22.0, max_min_period_d=3650.0, v_shape=0.9, v_shape_min_snr=10.0, step_frac=0.5, asym_frac=0.5, min_sigma=3.0, depth_mismatch_sigma=3.0, min_local_snr=5.0, secondary_min_snr=10.0, secondary_depth_sigma=3.0)`.
