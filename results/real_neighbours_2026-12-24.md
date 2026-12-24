# Two transits in one window: does the new training also help with REAL planets? - 2026-12-24

AI-assisted (Claude), daily task. Script: `scripts/64_real_neighbours.py` (method and rule at its top). Counts only.

154 known planets and planet candidates of other teams, one real transit each (strength 8-20, period 1.5-3.5 days). Left out: 144 strength outside the range, 2 no pair of covered transits.

| the chosen real transit | trained with at most one transit (run 20) | two in 10% of the windows (run 24) | difference (95%) |
|---|---|---|---|
| alone (all others taken out) | 0.69 | 0.71 | +0.02 (-0.02 to +0.06) |
| with its nearest neighbour | 0.39 | 0.67 | +0.28 (+0.21 to +0.35) |
| nothing taken out | 0.09 | 0.42 | +0.32 (+0.25 to +0.40) |
| cost of the neighbour (pair minus alone) | -0.30 (-0.37 to -0.23) | -0.04 (-0.09 to +0.01) | |
| cost of all others (nothing taken out minus alone) | -0.60 (-0.68 to -0.52) | -0.29 (-0.37 to -0.21) | |

By the fixed rule the cure WORKS on real transits.

Events above the cut in the same light curves upside down, without transits: 0.032 and 0.039 per light curve (0.01 on M dwarfs, by the choice of the cut).
Depth found / depth in the catalogue, median: 1.00.

## Reading (written by hand, Claude; a rerun of the script deletes it)
- **The cure also works on real transits.** With the nearest neighbour in place, the new training finds 67% of the chosen transits instead of 39%. When nothing is taken out (a planet of 1.5-3.5 days shows 2-5 transits in a 7-day window) it finds 42% instead of 9%.
- **It costs nothing visible here:** transits left alone are found equally often (71% and 69%, range of the difference -2 to +6 points).
- **Not complete:** with three or more transits in the window it still loses 29 points, because it was trained with two at most.
- **It does not depend on the cut.** Looked at afterwards, with the same cut for both, "with its nearest neighbour": 0.42 and 0.67 at 0.95, 0.39 and 0.62 at 0.96, 0.34 and 0.51 at 0.98.
- **False alarms:** on these stars both groups see more in upside-down light curves than on M dwarfs, by about the same amount (5 and 6 events in 154 light curves). So the shares above are for a looser false-alarm level than in our searches, for both groups alike.
- **Limits.** The stars are mostly Sun-like, the planets mostly large and many are unconfirmed candidates; the dose of run 24 was chosen on artificial transits, not on these. The filled-in stretches of "alone" and "pair" are the same for both groups.
- **What it does not mean:** planets that repeat every few days are found much better by a normal periodic search. The point is a slow planet next to a fast one.
