# Does training with two transits per window cure the weakness? - 2026-12-24

AI-assisted (Claude), daily task. Script: `scripts/63_two_transit_training.py` (method and rule at its top). Counts only.

| trained with | score cut | stars | first dip found, alone | with an equal one 1-3 days away | change (95%) |
|---|---|---|---|---|---|
| at most one transit per window (now) | 0.96 | 340 | 0.65 | 0.23 | -0.42 (-0.48 to -0.37) |

## Reading (written by hand, Claude; a rerun of the script deletes it)
- This is only the "before" half. Run 23 on Kaggle trains the same detector with two transits in some windows; its row is added when it is collected.
- The weakness is there on new stars and with other networks (the 5 of run 20, not the 15 of the searches): alone 65% of the dips are found, with an equal neighbour 23%.
  The loss is bigger than in script 60 (61% to 39%). The two tests differ in networks, stars, dip strength and score cut, so the two numbers should not be compared closely.
