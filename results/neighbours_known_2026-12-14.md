# Nearby-star (blend) check on known objects - 2026-12-14

AI-assisted (Claude), daily task. Script: `scripts/13_neighbour_check.py --known`; test in
`src/transit_hunter/neighbours.py`.

For each real dip of a known object in our light curves (same events as the vetting control, local-detrend
depth), we ask whether a TIC neighbour within N TESS pixels (21" each) is bright enough to have made it:
it would need to dim by D = depth / flux ratio, and D must be <= the limit (1 = vanish completely; 0.5 =
a typical deep eclipsing-binary eclipse). **Share of events where at least one neighbour COULD be the
source** (128 stars, neighbours from TIC v8 via MAST, artifacts/duplicates removed):

| Group | events | stars | 1 px, D<=1 | 2 px, D<=1 | 3 px, D<=1 | 2 px, D<=0.5 | 3 px, D<=0.5 |
|---|---|---|---|---|---|---|---|
| planet | 1195 | 51 | 30% | 81% | 95% | 78% | 93% |
| eb (all dips) | 48 | 27 | 23% | 48% | 67% | 21% | 42% |
| eb, passed the other checks | 18 | 14 | 11% | 33% | 67% | 6% | 33% |
| eb, flagged by the other checks | 30 | 20 | 30% | 57% | 67% | 30% | 47% |
| false_positive | 307 | 6 | 24% | 98% | 99% | 98% | 99% |
| candidate | 934 | 46 | 66% | 87% | 92% | 73% | 91% |

Per star: median 8 TIC neighbours within 3 px; median TIC contamination ratio 0.033. Median local depth: planets 0.32%, eclipsing-binary dips 6.03%.

How to read this: the test can only RULE OUT a nearby source (when no neighbour is bright enough).
Shallow dips (most planets) can almost always be explained by some faint neighbour, so a 'possible
blend' is the normal case and cannot be a reason to reject; deep dips often rule all neighbours out.
A higher share for planets than for eclipsing binaries is therefore expected (depth, not nature).
Use: an event with NO possible neighbour is on the target (or an unresolved companion star); one
with possible neighbours needs the centroid test (pixel data) or follow-up imaging.
