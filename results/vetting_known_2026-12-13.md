# Vetting checks on known objects - 2026-12-13

AI-assisted (Claude), daily task. Script: `scripts/11_vet_events.py --known-objects`.

Real signals in our own sector 99-108 M-dwarf light curves. `planet` = transits of confirmed/known
planets (TOI disposition CP/KP) at their ephemeris times: **every flag is a real planet wrongly
rejected**. `eb` = the deepest dip (>= 7 sigma) of each light curve of a catalogued eclipsing binary:
**every pass is an eclipse the checks missed**. `false_positive` = TOIs ruled FP/FA by TFOPWG.
`candidate` = open TOIs (PC/APC), no ground truth.

| Group | events | stars | passed | `vanishes_local_detrend` | `too_big_for_planet` | `too_long_for_star` | `v_shaped` | `flux_step` | `asymmetric` | `secondary_dip` | `duo_no_period` | `not_vettable` | `depth_mismatch` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| planet | 1260 | 52 | 30% | 60% | 0% | 0% | 0% | 2% | 1% | 5% | 0% | 5% | 0% |
| eb | 48 | 27 | 38% | 0% | 21% | 10% | 27% | 0% | 10% | 8% | 8% | 0% | 4% |
| false_positive | 307 | 6 | 65% | 34% | 0% | 0% | 0% | 0% | 2% | 0% | 0% | 0% | 0% |
| candidate | 938 | 46 | 27% | 67% | 0% | 0% | 1% | 0% | 2% | 4% | 0% | 0% | 0% |

Planet transits by local-detrend SNR (how deep the dip is compared with the noise around it):

| local SNR | n | passed |
|---|---|---|
| 0-5 | 740 | 0% |
| 5-7 | 192 | 91% |
| 7-10 | 69 | 81% |
| 10-15 | 56 | 86% |
| 15-25 | 67 | 91% |
| 25-inf | 58 | 67% |

Median re-centring shift of the planet transits: 7 min (90th percentile 33 min).

Duo depth check on pairs of consecutive transits of the same planet (both local SNR >= 5, red-noise errors): 8 of 392 pairs (2.0%) wrongly called inconsistent; median 0.6 sigma.

Duo period test on the same pairs of consecutive transits (392 pairs, 40 planets, all our sectors of each star): the true period was wrongly ruled out for 5 (1.3%); median 2 of 3 periods P = gap/n (P >= 1 d) survive; 1.0% of pairs keep none (`duo_no_period`).

Eclipsing binaries with 2+ real dips (deepest per sector, treated as a duo): 38 dips; `duo_no_period` on 11% of them.

Thresholds: `VetThresholds(max_radius_earth=22.0, max_min_period_d=3650.0, v_shape=0.9, v_shape_min_snr=10.0, step_frac=0.5, asym_frac=0.5, min_sigma=3.0, depth_mismatch_sigma=3.0, min_local_snr=5.0, secondary_min_snr=10.0, secondary_depth_sigma=3.0)`.
