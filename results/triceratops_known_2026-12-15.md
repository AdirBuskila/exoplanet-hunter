# TRICERATOPS on known objects - 2026-12-15

AI-assisted (Claude), daily task. Script: `scripts/28_triceratops.py --known`; method: `src/transit_hunter/fpp.py`.

TRICERATOPS (Giacalone et al. 2021) gives each dip a false-positive probability (FPP): the chance that it is not a
planet of our star. Here it gets ONE dip of each known object and is not told the period (1-400 days allowed), as for
a real single transit. Only dips of 7-40 sigma that pass our own light-curve checks. 200,000 random draws, median of the repeats.

| true nature | stars | median FPP | validated like | likely planet | unclear | false positive | neighbour | failed |
|---|---|---|---|---|---|---|---|---|
| confirmed planets | 28 | 0.237 | 1 | 8 | 11 | 3 | 5 | 0 |
| known eclipsing binaries | 3 | 0.769 | 0 | 1 | 2 | 0 | 0 | 0 |
| known eclipsing binaries, dip smaller than the error bar of one point | 5 | 0.759 | 0 | 1 | 3 | 0 | 1 | 0 |

Planets up to 7 Earth radii: 18, median FPP 0.124, 3 above 0.5. Bigger planets: 10, median FPP 0.819, 7 above 0.5.

Classes: validated like = FPP < 0.015 and NFPP < 0.001; likely planet = FPP < 0.5 and NFPP < 0.001; neighbour = NFPP > 0.1
(limits of the paper); false positive = FPP > 0.9 (our own limit); unclear = the rest.
