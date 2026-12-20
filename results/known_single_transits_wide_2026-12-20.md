# Known single transits with run 19's WIDE models (trained with longer transits)

Same script, sample and rules as `results/known_single_transits_2026-12-16.md`; only the networks differ: `unet_detloc_wide_s0-4` and `astronet_norm_wide_s0-4` (run 19, `p_wide_rho` 0.3). Information, not a decision (see the end).

CAUTION: the section "With the thresholds from the M dwarf test set" uses the thresholds of the NORMAL final networks (run 17's saved scores), so it does not apply to these networks; ignore it here.

AI-assisted (Claude), `scripts/38_known_single_transits.py`, TOI list of 2026-12-16.

Sample (TOI = official TESS candidate; one transit each):

| Group | 2-minute data | TOIs |
|---|---|---|
| long | no 2-minute data of a transit | 87 |
| long | ok | 274 |
| single | no 2-minute data of a transit | 14 |
| single | ok | 80 |

318 transits in a searchable window, 272 of them clear (expected strength >= 7); 1458 empty windows of the same 328 stars.

## Found when 1% of these stars' empty windows give a false alarm

| Method | Clear transits found | 95% range | TransitUNet's lead | 95% range |
|---|---|---|---|---|
| TransitUNet | 64.4% | 23.6% to 81.5% | | |
| AstroNet | 65.7% | 17.0% to 81.6% | -1.3 points | -12.7 to +15.0 |
| Box search | 37.9% | 5.5% to 50.0% | +26.5 points | +7.5 to +42.9 |

## By group and by strength (same thresholds)

| Transits | number | TransitUNet | AstroNet | Box search |
|---|---|---|---|---|
| strength 0-5 | 20 | 1% | 0% | 0% |
| strength 5-7 | 26 | 9% | 4% | 0% |
| strength 7-10 | 69 | 33% | 33% | 1% |
| strength 10-15 | 55 | 55% | 57% | 5% |
| strength 15-25 | 56 | 74% | 75% | 21% |
| strength > 25 | 92 | 91% | 92% | 95% |
| clear, one transit known | 66 | 63% | 65% | 45% |
| clear, period >= 27 d | 206 | 66% | 67% | 35% |

## With the thresholds from the M dwarf test set

| Method | Clear transits found | Empty windows that pass (should be 1%) | Flipped windows that pass |
|---|---|---|---|
| TransitUNet | 87.2% | 4.7% | 4.2% |
| AstroNet | 89.9% | 7.4% | 6.7% |

## Added after seeing the result: threshold from the upside-down windows

Some of the "empty" windows hold strong dips that no catalogue lists, so they are a bad measure of false alarms. Upside-down windows
cannot hold a transit. Threshold: 1% of them pass. The split: 99% of the artificial training transits are shorter than 9.2 hours.

| Clear transits | number | Method | Found | 95% range | TransitUNet's lead | 95% range |
|---|---|---|---|---|---|---|
| all | 272 | TransitUNet | 76.8% | 60.4% to 83.4% | | |
| all | 272 | AstroNet | 73.2% | 58.0% to 81.8% | +3.5 points | -5.4 to +11.9 |
| all | 272 | Box search | 38.2% | 27.4% to 48.9% | +38.5 points | +19.9 to +50.6 |
| up to 9.2 h | 217 | TransitUNet | 80.7% | 54.6% to 87.4% | | |
| up to 9.2 h | 217 | AstroNet | 78.2% | 62.1% to 86.0% | +2.6 points | -6.5 to +10.6 |
| up to 9.2 h | 217 | Box search | 36.4% | 24.9% to 48.0% | +44.3 points | +22.1 to +57.2 |
| longer than 9.2 h | 55 | TransitUNet | 61.1% | 41.3% to 73.7% | | |
| longer than 9.2 h | 55 | AstroNet | 53.8% | 28.8% to 70.9% | +7.3 points | -5.5 to +22.7 |
| longer than 9.2 h | 55 | Box search | 45.5% | 30.9% to 59.5% | +15.6 points | -2.4 to +31.2 |
| up to 9.2 h, strength 7-10 | 58 | TransitUNet | 55.9% | 24.3% to 71.7% | | |
| up to 9.2 h, strength 7-10 | 58 | AstroNet | 50.3% | 25.2% to 67.6% | +5.5 points | -9.8 to +22.0 |
| up to 9.2 h, strength 7-10 | 58 | Box search | 1.7% | 0.0% to 6.8% | +54.1 points | +23.3 to +70.7 |

## Reading (written by hand, daily task 20 Dec)

Compared with the normal networks (threshold from the upside-down windows, the same 272 clear real transits):

| Clear transits | TransitUNet normal | TransitUNet wide | AstroNet normal | AstroNet wide |
|---|---|---|---|---|
| all (272) | 66.9% | 76.8% | 72.2% | 73.2% |
| up to 9.2 h (217) | 79.5% | 80.7% | 83.3% | 78.2% |
| longer than 9.2 h (55) | 17.1% | 61.1% | 28.4% | 53.8% |

- Training with longer transits does what it was meant to do: long real transits found 17% -> 61% (detector), with no loss on the shorter ones (79.5% -> 80.7%).
- It does not change the run 19 decision: that rule was fixed beforehand on the M dwarf test set (the search's own stars), where the wide training costs
  1.04 points. Around M dwarfs transits longer than 9.2 hours need very long periods, so they are rare in our search; the gain here is mostly on Sun-like stars.
- For "future work": a search of Sun-like stars should use the wide training (or both networks side by side).
- Not compared over the same stars for each pair with a test; the ranges in the tables above are wide (55 long transits).
