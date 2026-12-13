# Flipped light curves: per-window false-alarm test (13 Dec 2026)

AI-assisted (Claude), daily task. Numbers: `results/inverted_window_fpr_2026-12-13.csv`, made by
`scripts/12_inverted_window_fpr.py` on CPU. No star IDs here.

## Question

Search 1 (9 Dec) found 3,230 confident events (score >= 0.9) on the flipped (upside-down) light curves and only
174 on the real ones (clean stars). So the flipped curves, our planned noise estimate, say every confident event
could be noise. Is this a property of the model itself (it was never shown flipped data), and how big is it?

## Test

For each of the 15 cross-fit models: take 3,000 random windows of the model's own held-out stars, with NO
injected transit (pure noise and star variability), once upright and once flipped upside down (around the
median, as in the search). Set the threshold that lets through 1% (and 0.1%) of the upright windows, then count
how many flipped windows pass it. A model that treats noise the same both ways gives ~1% (~0.1%). The upright and
flipped windows are the same stretches of data, so this is a paired comparison.

## Result (current models, trained without flipped data)

| threshold (upright noise passing) | flipped windows passing, mean of 15 | range | ratio |
|---|---|---|---|
| 1% | 10.7% | 9.1-13.0% | ~11x |
| 0.1% | 3.4% | 0.8-6.6% | ~34x |

By fold (mean of the fold's 3 models), 1% / 0.1% thresholds: f0 9.8% / 5.2%, f1 9.8% / 2.2%, f2 11.3% / 1.2%,
f3 12.5% / 5.2%, f4 9.9% / 3.4%. Every one of the 15 models shows it.

**Meaning.** The models are strongly asymmetric: a flipped noise window looks 10-30 times more "transit-like" to
them than the same window upright. This is the per-window version of the 18x excess in search 1, and it rules
out explanations that depend on the event rules or merging. Upright noise is what the real search sees, so the
flipped curves overstate the real false-alarm rate by roughly this factor: as built, they are not a usable noise
estimate for this detector. (Flipping is a fair noise test for a box search, which is symmetric by construction;
a learned detector is only symmetric if it was trained to be.)

## Run 8: does training with flipped negatives fix it? Mostly yes

Trial on Kaggle (13 Dec, 2.1 GPU h): `cf_inv_f0_s{0,1,2}` = `cf_f0_s{0,1,2}` (same seeds, same held-out fold 0)
with `p_neg_invert: 0.25`: a quarter of the training windows without a transit are flipped upside down and
labelled "no transit". Same 3,000 held-out noise windows per model as above (`scripts/12_inverted_window_fpr.py`,
`results/inverted_window_fpr_cf_inv_2026-12-13.csv`); recall from each model's metrics.json (held-out test stars).

| fold 0, seeds 0/1/2 | flipped windows passing, 1% threshold | at 0.1% threshold | findable recall at 1% FPR |
|---|---|---|---|
| cf_f0 (no flipped negatives) | 9.4 / 9.2 / 10.9% (mean **9.8%**) | 3.7 / 5.6 / 6.2% (mean **5.2%**) | 0.911 / 0.914 / 0.913 (mean **0.912**) |
| cf_inv_f0 (p_neg_invert 0.25) | 1.6 / 2.8 / 2.4% (mean **2.3%**) | 0.7 / 1.0 / 0.7% (mean **0.8%**) | 0.905 / 0.908 / 0.907 (mean **0.907**) |

The training-time metric on all 17,364 flipped test windows agrees: 1.5 / 2.5 / 2.2% (mean 2.1%).
Every flipped-negative model is better than every old model on flipped noise (paired by seed: 4-6x fewer at 1%,
5-9x fewer at 0.1%). Recall drops by 0.5 points (every seed lower by 0.3-0.7 points, smaller than the gap to
AstroNet).
A fair detector would give 1% and 0.1%: the flipped test still overstates false alarms ~2x (1%) to ~8x (0.1%),
but now in a usable, conservative direction instead of 10-30x.

**Decision (Adir, 13 Dec):** the pre-set rule asked for <= 2% at the 1% threshold; 2.3% misses it narrowly. Adir
chose option (c) anyway: train the other 12 `cf_inv` models (runs 9a + 9b, ~4 GPU h each), then search 2 with
the 15 cf_inv models and the flipped light curves as a (still conservative) noise estimate.
