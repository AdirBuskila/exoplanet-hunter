# Does training with two transits per window cure the weakness? - 2026-12-24

AI-assisted (Claude), daily task. Script: `scripts/63_two_transit_training.py` (method and rule at its top). Counts only.

| trained with | score cut | stars | first dip found, alone | with an equal one 1-3 days away | change (95%) |
|---|---|---|---|---|---|
| at most one transit per window (now) | 0.96 | 340 | 0.65 | 0.23 | -0.42 (-0.48 to -0.37) |
| sometimes two (run 23) | 0.95 | 340 | 0.65 | 0.67 | +0.02 (-0.01 to +0.05) |

Two minus one, with the neighbour: +0.45 (+0.39 to +0.50). By the fixed rule the cure WORKS.

Two minus one, alone: +0.00 (-0.02 to +0.03).

## The normal test: is it free? (scripts 26 and 27, 5 networks each, 501 findable transits)

| | at most one (run 20) | sometimes two (run 23) | difference |
|---|---|---|---|
| findable recall at 1% false alarms | 0.897 (0.886-0.904) | 0.878 (0.874-0.888) | -0.019; other test stars: -0.045 to +0.003; other seeds: p = 0.002 |
| error of the transit time (hours) | 0.098 | 0.109 | +0.011, p = 0.01 |

The limit, fixed before the run, was 0.887. So the cure is NOT FREE by its rule.

## Reading (written by hand, Claude; a rerun of the script deletes it)
- The training was the cause. One change in the training data removes the weakness: with an equal neighbour the share of dips found goes from 23% to 67%, the same as for a dip that is alone (65%).
- It seems to cost about 2 points on ordinary single dips. The five new networks are lower on average, but with other test stars the loss could also be zero, so its size is not well known.
- In the search-like test (planted dips, own score cut) dips that are alone are found as often as before (0.65 and 0.65). The loss shows only in the normal test of single windows.
- By the fixed rule the recommended training does not change, and no search is repeated.
- Limits: artificial transits only, one strength of the dips (SNR 10-20), and a second dip equal to the first. The change was tried with one setting (30% of the transit windows). Run 24 tries 10%.
