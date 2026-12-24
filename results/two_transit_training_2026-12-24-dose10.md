# Does training with two transits per window cure the weakness? - 2026-12-24-dose10

AI-assisted (Claude), daily task. Script: `scripts/63_two_transit_training.py` (method and rule at its top). Counts only.

| trained with | score cut | stars | first dip found, alone | with an equal one 1-3 days away | change (95%) |
|---|---|---|---|---|---|
| at most one transit per window (now) | 0.96 | 340 | 0.65 | 0.23 | -0.42 (-0.48 to -0.37) |
| two in 10% of the transit windows (run 24) | 0.95 | 340 | 0.66 | 0.58 | -0.09 (-0.12 to -0.06) |

Two minus one, with the neighbour: +0.35 (+0.30 to +0.40). By the fixed rule the cure WORKS.

Two minus one, alone: +0.01 (-0.01 to +0.04).

## All three trainings side by side (5 networks each; scripts 26 and 27, 501 findable transits)

| | one per window (run 20) | two in 10% (run 24) | two in 30% (run 23) |
|---|---|---|---|
| found with an equal neighbour | 0.23 | 0.58 | 0.67 |
| found alone | 0.65 | 0.66 | 0.65 |
| findable recall at 1% false alarms | 0.897 (0.886-0.904) | 0.888 (0.870-0.906) | 0.878 (0.874-0.888) |
| difference from run 20, other test stars | - | -0.027 to +0.008 | -0.045 to +0.003 |
| upside-down windows that pass | 2.1% | 1.9% | 1.8% |

## Reading (written by hand, Claude; a rerun of the script deletes it)
- By the rule fixed before run 23, the smaller dose WORKS and is FREE (0.888, limit 0.887), so it becomes the recommended training setting.
- It passes the second part by one tenth of a point. The five networks differ by more than that (0.870 to 0.906), so "free" means "no loss shown", not "no loss". The true loss could be up to about 3 points, or none.
- The dose was chosen after seeing run 23, and tested on the same stars. It is a follow-up, not an independent confirmation.
- The cure is large but not complete: a dip with an equal neighbour is still found less often than one that is alone (-0.09, range -0.12 to -0.06).
- The candidate lists come from the 15 older search networks, trained with one transit per window. They keep this weakness; no search is repeated.
