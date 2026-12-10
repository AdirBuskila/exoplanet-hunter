# Vetting checks on known objects - 2026-12-09

AI-assisted (Claude), daily task. Script: `scripts/11_vet_events.py --known-objects`.

Real signals in our own sector 99-108 M-dwarf light curves. `planet` = transits of confirmed/known
planets (TOI disposition CP/KP) at their ephemeris times: **every flag is a real planet wrongly
rejected**. `eb` = the deepest dip (>= 7 sigma) of each light curve of a catalogued eclipsing binary:
**every pass is an eclipse the checks missed**. `false_positive` = TOIs ruled FP/FA by TFOPWG.
`candidate` = open TOIs (PC/APC), no ground truth.

| Group | events | stars | passed | `vanishes_local_detrend` | `too_big_for_planet` | `too_long_for_star` | `v_shaped` | `flux_step` | `asymmetric` | `not_vettable` | `depth_mismatch` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| planet | 1260 | 52 | 34% | 60% | 0% | 0% | 0% | 2% | 1% | 5% | 0% |
| eb | 48 | 27 | 50% | 0% | 21% | 10% | 27% | 0% | 10% | 0% | 4% |
| false_positive | 307 | 6 | 65% | 34% | 0% | 0% | 0% | 0% | 2% | 0% | 0% |
| candidate | 938 | 46 | 31% | 67% | 0% | 0% | 1% | 0% | 2% | 0% | 0% |

Planet transits by local-detrend SNR (how deep the dip is compared with the noise around it):

| local SNR | n | passed |
|---|---|---|
| 0-5 | 740 | 0% |
| 5-7 | 192 | 99% |
| 7-10 | 69 | 97% |
| 10-15 | 56 | 95% |
| 15-25 | 67 | 96% |
| 25-inf | 58 | 98% |

Median re-centring shift of the planet transits: 7 min (90th percentile 33 min).

Duo depth check on pairs of consecutive transits of the same planet (both local SNR >= 5, red-noise errors): 8 of 392 pairs (2.0%) wrongly called inconsistent; median 0.6 sigma.

Thresholds: `VetThresholds(max_radius_earth=22.0, max_min_period_d=3650.0, v_shape=0.9, v_shape_min_snr=10.0, step_frac=0.5, asym_frac=0.5, min_sigma=3.0, depth_mismatch_sigma=3.0, min_local_snr=5.0)`.
## Notes (daily task, 9 Dec)
- **Real planets pass.** Transits of confirmed/known planets that are real dips on their own (local SNR >= 5)
  pass every single-event check 95-99% of the time in every SNR bin (on fake planets, 8 Dec: 92.8% overall).
  The 0% at local SNR < 5 is expected: those are small planets whose single transits are too shallow to see
  without folding many transits together; the search could not report them either. `not_vettable` (5%) are
  transits at the edge of a data gap.
- **Duo depth check fixed.** The first run of this control flagged 7% of planet transits as `depth_mismatch`
  (and 71 of 181 transits with local SNR >= 10). Two reasons: (1) it compared every pair of a star's events,
  so a star with 2 planets of different sizes, or a planet with 30 transits (435 pairs), always found a pair
  > 3 sigma apart; (2) the errors ignored red noise. Now the control compares consecutive transits of the same
  planet, like a duo, with red-noise errors: **8 of 392 pairs (2.0%)** are wrongly called inconsistent
  (white-noise errors: 2.3%). The search's own duo check (two events of one star) now also uses red-noise errors.
- **Eclipsing binaries: the single-event checks catch half.** Of 48 deep dips (>= 7 sigma) in 27 catalogued
  eclipsing binaries, 24 are flagged (mostly `v_shaped` 27%, `too_big_for_planet` 21%, `too_long_for_star` 10%,
  `asymmetric` 10%). The 24 that pass are shallower (median depth 4% vs 16%), U-shaped and longer (5.5 h vs
  2.2 h): implied radius ~10 Earth radii, i.e. they look like giant planets. They are probably eclipses diluted
  by light from another star, or catalogue entries where the deepest dip in this sector is not an eclipse.
  Single-event shape checks cannot tell these apart; this is the job of the checks not built yet:
  secondary eclipse / odd-even at the possible periods, centroid shift, and Gaia neighbours.
- `false_positive` (6 TOIs ruled FP/FA): 65% pass. Same lesson: most TESS false positives are blends that
  single-event shape checks cannot see.
- `candidate` (open TOIs): 31% pass overall, close to the planets' 34%; no ground truth.
- TOI ephemerides from earlier years are off by a median 7 min (90th percentile 33 min) by sectors 99-108; each
  predicted transit was re-centred on the deepest box within one duration.
