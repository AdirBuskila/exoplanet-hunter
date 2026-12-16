# Two weaker dips that match - weak_pairs_2026-12-16_both

AI-assisted (Claude), daily task. Script: `scripts/35_weak_pairs.py`. Counts only; star numbers stay private.

A planet that crossed twice leaves two matching dips. Do such pairs help below the score cut of 0.96? Searches used: 2.
Both dips: score >= 0.7, depths within a factor 1.25, lengths within 20%; clean stars only (14,697).

| light curves | stars with a matching pair | both dips pass the checks | of these, no dip above the cut |
|---|---|---|---|
| real | 32 | 11 | 6 |
| flipped | 65 | 30 | 25 |

Flipped light curves hold no planets, so their row is what noise makes. Rule fixed beforehand: worth a look if the real stars in the last column
are at least twice the flipped ones. Verdict: **NOT worth it: noise alone makes about as many** (6 against 25).
