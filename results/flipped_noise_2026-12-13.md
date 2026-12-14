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

## Run 8: does training with flipped negatives fix it? (measured 13 Dec, evening)

Trial on Kaggle (13 Dec, 2.1 GPU h): `cf_inv_f0_s{0,1,2}` = `cf_f0_s{0,1,2}` (same seeds, same held-out fold 0)
with `p_neg_invert: 0.25`: a quarter of the training windows without a transit are flipped upside down and
labelled "no transit". Same test as above (3,000 held-out noise windows per model, upright vs flipped). Numbers:
`results/inverted_window_fpr_run8_2026-12-13.csv`.

| fold 0, mean of 3 seeds | flipped passing at 1% threshold | at 0.1% threshold | held-out findable R@1% |
|---|---|---|---|
| before (`cf_f0_s*`) | 9.8% | 5.2% | 0.913 |
| with flipped negatives (`cf_inv_f0_s*`) | **2.3%** (1.6-2.8%) | **0.8%** (0.7-1.0%) | 0.907 (0.905-0.908) |

The Kaggle-side metric (17,364 flipped test windows) agrees: 2.1% (1.5-2.5%).

**Meaning.** Training with flipped negatives removes most of the asymmetry (4x fewer flipped false alarms at 1%,
6-7x fewer at 0.1%) for a recall cost of 0.006, within seed noise. It is not fully symmetric yet: 2.3% vs the
ideal 1%. Against the rule set beforehand (pass = flipped <= 2% AND recall >= 0.90) this is a narrow FAIL on the
first part (2.3% > 2%), so the rule as written says option (b). Because the miss is small and the gain large,
the choice is put back to Adir (13 Dec) instead of applying the rule automatically.

**Decision (Adir, 13 Dec ~23:00, asked in chat):** option (c) anyway: a 4x reduction at no real recall cost, and the
remaining ~2x excess only makes the flipped-noise false-alarm estimate pessimistic (safe). Next: train the other 12
`cf_inv` models (runs 9a + 9b, ~4 GPU h each), then search 2 with the 15 cf_inv models.

## Run 9a: six more flipped-negatives models (measured 14 Dec, 05:30)

Run 9a (Kaggle, 3.9 GPU h) trained `cf_inv_f{1-4}_s0` and `cf_inv_f{1,2}_s1`. Same test as above (3,000 held-out
noise windows per model, `results/inverted_window_fpr_run9a_2026-12-14.csv`), each model compared with the old model
of the same fold and seed.

| | flipped passing at 1% threshold | at 0.1% threshold | held-out findable R@1% |
|---|---|---|---|
| old models, same 6 fold/seed pairs (`cf_f*`) | 10.6% | 2.6% | 0.926 |
| run 9a (`cf_inv_f*`) | **2.3%** (1.7-2.9%) | **0.27%** (0.0-0.6%) | 0.917 (0.894-0.933) |
| all 9 `cf_inv` models so far (runs 8 + 9a) | 2.3% (1.6-2.9%) | 0.44% | 0.914; paired change -0.008 |

The Kaggle-side metric (about 18,000 flipped test windows per model) agrees: 2.2% (1.5-2.5%).

**Meaning.** The trial on fold 0 repeats on the other four folds: about 4.5x fewer flipped false alarms at the 1%
threshold and about 10x fewer at 0.1%, for a recall cost of 0.008 (8 of 9 pairs lower, the largest -0.020 for
`cf_inv_f1_s0`, the only model below 0.90 at 0.894). Nothing here argues for stopping: run 9b (the last 6 models) was
pushed 14 Dec 05:31 local.

## Run 9b: the last six models; all 15 flipped-negatives models (measured 14 Dec, 13:30)

Run 9b (Kaggle, 3.9 GPU h) trained `cf_inv_f{3,4}_s1` and `cf_inv_f{1-4}_s2`. Same test (3,000 held-out noise
windows per model, `results/inverted_window_fpr_run9b_2026-12-14.csv`), each model compared with the old model of
the same fold and seed.

| | flipped passing at 1% threshold | at 0.1% threshold | held-out findable R@1% |
|---|---|---|---|
| old models, same 6 fold/seed pairs (`cf_f*`) | 11.1% (9.1-13.0%) | 3.4% | 0.931 (0.913-0.942) |
| run 9b (`cf_inv_f*`) | **1.9%** (1.3-2.4%) | **0.34%** (0.2-0.6%) | 0.920 (0.901-0.935) |
| all 15 old models (`cf_f*`) | 10.7% (9.1-13.0%) | 3.4% (0.8-6.6%) | 0.925 (0.911-0.942) |
| **all 15 new models (`cf_inv_f*`)** | **2.1%** (1.3-2.9%) | **0.40%** (0.0-1.0%) | **0.916** (0.894-0.935) |

The Kaggle-side metric (about 18,000 flipped test windows per model) agrees: 2.1% (1.5-2.7%) over the 15 models.

**Meaning.** With all 15 models in: training with flipped light curves as negatives cuts the flipped false alarms
5.0x at the 1% threshold and 8.5x at the 0.1% threshold. The price is 0.009 of recall on clear transits (0.925 ->
0.916; 14 of 15 pairs lower; paired t-test p = 0.005, Wilcoxon p = 0.0002), so the cost is real but small: about one
clear transit in a hundred. One model (`cf_inv_f1_s0`, 0.894) is below 0.90; the search averages three models per
fold, so it is kept. A flipped window still passes about twice as often as an upright one (2.1% vs 1% by
construction), which makes the flipped-noise estimate of search 2 somewhat pessimistic, on the safe side; part of
that remainder is the data, not the models (more bumps than dips, `results/dip_bump_symmetry_2026-12-14.md`).

Search 2 (the whole-sector search with these 15 models) was pushed to Kaggle on 14 Dec.
