# Can the star's own flickering explain a dip? A second look that did not help

AI-assisted (Claude), `scripts/52_star_noise_check.py`, `src/transit_hunter/variability.py`, daily task 21 Dec 2026. Counts only; star tables stay private.

**Question.** In the blind test (`results/blind_look_2026-12-20.md`) half of the artificial planets ended as "unclear", often on spotted stars where a low point of the
star's brightness wave looks like a transit. Can a noise model of each star settle such cases?

**How.** A Gaussian process (a noise model that knows how strongly two moments of the light curve are linked) is fitted to each light curve without the dip: rotation wave,
slow drift, measurement noise. Then the dip's strength is measured against that model. The *margin* is this strength divided by that of the strongest other dip of the same
length in the same light curve. Test: 257 upside-down noise dips from the four searches that passed all light-curve checks, and 257 artificial planets that the search found,
chosen so that both groups have the same signal-to-noise ratio (median 10.3).

| Measure | noise, median | planet, median | AUC (0.5 = coin toss, 1 = perfect), 95% range |
|---|---|---|---|
| strength against the star's noise model | 7.6 | 8.2 | 0.53 (0.47-0.57) |
| margin over the strongest other dip | 1.76 | 1.88 | 0.55 (0.50-0.60) |

The rule was written down before the open dips were measured: "supported" above the margin that only 10% of the noise reaches (3.83), "noise-like" below the margin that
95% of the planets reach (0.69). It has almost no power: 17% of the planets are "supported" (noise: 10%), and 9% of the noise is "noise-like" (planets: 5%).

**Reading (written by hand).**
- **It does not work as a judge.** Noise dips that reach this point stand out from their star's flickering just as much as planets do. So they are not low points
  of the brightness wave that the search mistook; the earlier steps already removed those.
- On the 11 open dips of the real searches: 0 supported, 1 noise-like, 10 open. **No verdict was changed**, because each answer shifts the odds by less than a factor of 2.
- As a side check, ten measures that the vetting already has (shape, length, score, lopsidedness ...) were combined: AUC 0.71 (cross-validated, 514 planets). Part of that is only the choice
  of planets we inject, so it is not used either.
- What can still settle an "unclear" dip is new information: another sector, another telescope, or the pixels. Not another look at the same light curve.
- Limits: upside-down noise contains no asteroids or stray light, which only make dips. The artificial planets sit in light curves with an unchanged star.
- Changed while testing on small samples (60, then 56 dips), before the final run and before the open dips were measured: first the dip was compared with the strongest dip OR
  bump. Flares are bumps, and upside down they become dips, which treated the two groups differently. Now both are compared with the dips of the light curve as TESS saw it.

## Update of the expected number of planets (with sectors 79-84)
All four searches together should find **19.1** planets with one or two transits (5.9 + 6.4 + 3.7 + 3.1, from `results/expected_yield_2026-12-17_all_checks_*.md` and
`..._2026-12-20_all_checks_s79_84.md`). Found: 7 known ones and 1 good new dip. Chance alone gives 8 or fewer in 0.4% of cases, or 0.9% when a 14% error of the planet
frequencies is included (the same calculation gives the earlier 2.2% and 3.5% for 16 planets). Planets among the "unclear" dips would close part of the gap.
