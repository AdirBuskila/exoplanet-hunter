# Which networks search sectors 31-36? (run 25, 26 Dec 2026)

(AI-assisted: written by Claude, the scheduled task.)

Fifteen new networks (5 groups of stars x 3 starting seeds) were trained with the setting recommended since 24 Dec: the size head knows the noise, and 10% of the training windows with a transit
get a second one. The rule was written down before the training: the new set searches the sectors only if both limits hold over all 15 networks. Script: `scripts/65_search_set_rule.py`.

| mean of 15 networks, on stars they never saw | new set | old set | limit | passed |
|---|---|---|---|---|
| findable transits found at 1% false alarms | 0.917 | 0.916 | at least 0.906 | yes |
| upside-down windows with a false alarm | 2.0% | 2.1% | at most 3% | yes |

**The new set searches sectors 31-36.** It is as good as the old one on single dips, not better: single networks differ by up to 3.6 points in both directions. Nobody looked at the new sectors before
this decision. The older searches are not repeated.
