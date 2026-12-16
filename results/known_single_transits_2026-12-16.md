# Known single transits: does the detector find real ones?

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
| TransitUNet | 56.5% | 29.6% to 71.5% | | |
| AstroNet | 60.8% | 18.5% to 75.0% | -4.3 points | -13.9 to +17.9 |
| Box search | 37.9% | 5.5% to 50.0% | +18.7 points | +5.6 to +34.4 |

## By group and by strength (same thresholds)

| Transits | number | TransitUNet | AstroNet | Box search |
|---|---|---|---|---|
| strength 0-5 | 20 | 4% | 0% | 0% |
| strength 5-7 | 26 | 8% | 5% | 0% |
| strength 7-10 | 69 | 37% | 35% | 1% |
| strength 10-15 | 55 | 53% | 53% | 5% |
| strength 15-25 | 56 | 59% | 67% | 21% |
| strength > 25 | 92 | 76% | 83% | 95% |
| clear, one transit known | 66 | 45% | 52% | 45% |
| clear, period >= 27 d | 206 | 62% | 65% | 35% |

## With the thresholds from the M dwarf test set

| Method | Clear transits found | Empty windows that pass (should be 1%) | Flipped windows that pass |
|---|---|---|---|
| TransitUNet | 77.4% | 4.3% | 3.3% |
| AstroNet | 82.3% | 4.1% | 3.0% |

## Added after seeing the result: threshold from the upside-down windows

Some of the "empty" windows hold strong dips that no catalogue lists, so they are a bad measure of false alarms. Upside-down windows
cannot hold a transit. Threshold: 1% of them pass. The split: 99% of the artificial training transits are shorter than 9.2 hours.

| Clear transits | number | Method | Found | 95% range | TransitUNet's lead | 95% range |
|---|---|---|---|---|---|---|
| all | 272 | TransitUNet | 66.9% | 55.0% to 75.0% | | |
| all | 272 | AstroNet | 72.2% | 53.6% to 80.1% | -5.3 points | -12.1 to +5.5 |
| all | 272 | Box search | 38.2% | 27.4% to 48.9% | +28.7 points | +14.0 to +41.9 |
| up to 9.2 h | 217 | TransitUNet | 79.5% | 64.1% to 87.5% | | |
| up to 9.2 h | 217 | AstroNet | 83.3% | 62.2% to 89.4% | -3.8 points | -11.2 to +6.4 |
| up to 9.2 h | 217 | Box search | 36.4% | 24.9% to 48.0% | +43.1 points | +26.9 to +56.9 |
| longer than 9.2 h | 55 | TransitUNet | 17.1% | 5.3% to 28.4% | | |
| longer than 9.2 h | 55 | AstroNet | 28.4% | 8.6% to 47.4% | -11.3 points | -27.0 to +1.0 |
| longer than 9.2 h | 55 | Box search | 45.5% | 30.9% to 59.5% | -28.4 points | -45.2 to -12.5 |
| up to 9.2 h, strength 7-10 | 58 | TransitUNet | 57.9% | 36.7% to 74.5% | | |
| up to 9.2 h, strength 7-10 | 58 | AstroNet | 58.6% | 29.8% to 75.3% | -0.7 points | -14.4 to +16.0 |
| up to 9.2 h, strength 7-10 | 58 | Box search | 1.7% | 0.0% to 6.8% | +56.2 points | +33.6 to +73.8 |

## The real search (15 models, event rules of search 2)

272 clear transits at searched times.

| Event with a score of at least | All | Up to 9.2 h | Longer |
|---|---|---|---|
| 0.1 | 90.4% | 94.5% | 74.5% |
| 0.5 | 87.5% | 93.5% | 63.6% |
| 0.9 | 68.4% | 81.6% | 16.4% |
| 0.96 | 53.3% | 64.1% | 10.9% |

## Reading (AI-assisted, Claude)

1. **Both networks find real single transits, and far more than the box search**: up to 9.2 hours, 79.5% and 83.3% against 36.4% (upside-down threshold).
2. **TransitUNet has no measurable lead over AstroNet here.** AstroNet is 4 to 5 points ahead, but every range includes zero. So the 3.6-point lead on the
   M dwarf test set is a statement about artificial transits of small stars, and must be reported as such.
3. **Long transits are missed**: 17% and 28% above 9.2 hours, where the simple box search finds 45%. The networks hardly ever saw such transits in training. Run 19 tests
   whether training with longer ones cures this.
4. **The rule fixed beforehand (first table) was a poor one**: 1% of 1,458 "empty" windows is 15 windows, and 9 to 12 of them (depending on the model)
   come from three stars with strong dips that the catalogue does not list. The table stays in the report; the upside-down threshold was chosen after seeing this.
5. **Limits.** These are mostly Sun-like, bright stars (only 17 of the 272 clear transits belong to stars below 4,000 K, our real targets). Most TOIs were found by box-like
   searches or by eye, so dips that all methods miss are not in the sample. Some TOIs may still turn out to be false positives.
