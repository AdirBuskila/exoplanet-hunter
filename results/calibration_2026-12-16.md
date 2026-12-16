# Ensemble and calibration of the final networks (2026-12-16)

AI-assisted (Claude), `scripts/40_calibration.py`. The questions and rules are in the script's header, written before the scores were seen.

Test: 1184 stars, 4,536 windows, half with an artificial transit, 501 of them clear (signal-to-noise ratio >= 7). Both kinds of network: 5 trainings each, with flipped noise in the training.

## Do five networks together find more?

| Networks | Clear transits found at 1% false alarms | Flipped noise windows that pass |
|---|---|---|
| TransitUNet, one network | 89.8% | 2.1% |
| TransitUNet, 5 together | 89.8% | 2.2% |
| AstroNet, one network | 86.2% | 2.1% |
| AstroNet, 5 together | 87.6% | 1.8% |
| both kinds, 10 together | 89.4% |  |

| Comparison | Difference | 95% range (test stars drawn again) |
|---|---|---|
| TransitUNet, 5 together minus TransitUNet, one network | +0.0 points | -0.5 to +1.5 |
| AstroNet, 5 together minus AstroNet, one network | +1.4 points | +0.2 to +3.0 |
| TransitUNet, one network minus AstroNet, one network | +3.6 points | +1.7 to +5.3 |
| TransitUNet, 5 together minus AstroNet, 5 together | +2.2 points | +0.2 to +4.6 |
| both kinds, 10 together minus TransitUNet, 5 together | -0.4 points | -1.7 to +1.1 |

## Are the probabilities honest?

ECE = average distance between the probability a network gives and the share of windows that really have a transit. A perfect model does not get 0 either.

| Networks | ECE | a perfect model gets on average | and at most (95%) | honest? |
|---|---|---|---|---|
| TransitUNet, one network, as trained | 0.029 | 0.013 | 0.021 | no |
| TransitUNet, one network, with temperature | 0.028 | 0.013 | 0.021 | no |
| TransitUNet, 5 together (as the search does) | 0.024 | 0.013 | 0.021 | no |
| TransitUNet, 5 together, with one more temperature | 0.025 | 0.013 | 0.021 | no |
| AstroNet, one network, as trained | 0.046 | 0.013 | 0.021 | no |
| AstroNet, one network, with temperature | 0.018 | 0.013 | 0.021 | yes |
| AstroNet, 5 together (as the search does) | 0.007 | 0.013 | 0.020 | yes |
| AstroNet, 5 together, with one more temperature | 0.014 | 0.013 | 0.020 | yes |

![Reliability](calibration_2026-12-16.png)

TransitUNet, 5 together, as the search uses them:

| Probability given | windows | mean probability | really a transit |
|---|---|---|---|
| 0.0-0.1 | 2 | 4% | 50% |
| 0.1-0.2 | 10 | 15% | 70% |
| 0.2-0.3 | 1 | 28% | 100% |
| 0.3-0.4 | 642 | 38% | 38% |
| 0.4-0.5 | 2859 | 45% | 42% |
| 0.5-0.6 | 355 | 53% | 50% |
| 0.6-0.7 | 90 | 64% | 64% |
| 0.7-0.8 | 44 | 74% | 64% |
| 0.8-0.9 | 41 | 84% | 88% |
| 0.9-1.0 | 492 | 99% | 98% |

## What is a score worth when transits are rare?

In the test half of the windows have a transit. In the real search it is about 0.6% (see the reading below).

| Score at least | transits found (all strengths) | empty windows that pass | alarms that are real, test mix (50%) | alarms that are real at 0.6% |
|---|---|---|---|---|
| 0.5 | 35.0% | 240 of 2301 | 77% | 2% |
| 0.7 | 24.5% | 30 of 2301 | 95% | 10% |
| 0.9 | 21.6% | 9 of 2301 | 98% | 25% |
| 0.96 | 19.3% | 4 of 2301 | 99% | 40% |

| One window with the score | means, at 0.6% |
|---|---|
| 0.5 | 0.6% |
| 0.9 | 5.2% |
| 0.96 | 12.7% |
| 0.99 | 37.4% |

## Reading (AI-assisted, Claude)

1. **Five TransitUNets together find no more than one** (0.0 points, -0.5 to +1.5). AstroNet does gain (+1.4, +0.2 to +3.0). So between the two groups of five the lead is
   **2.2 points (0.2 to 4.6)** instead of 3.6. Our five networks probably make the same mistakes, so averaging removes little. The report's main number stays
   single network against single network, as fixed before the test, but the 2.2 has to stand next to it.
   (Here the networks stay fixed and only the stars are drawn again; the 1.4 to 5.7 in the results file also draws the trainings again.)
2. **TransitUNet's probabilities are close to honest, but fail the strict test**: error 0.024 to 0.029, where luck alone explains at most 0.021. AstroNet passes after the
   temperature. Our error sits mainly between 0.4 and 0.5: the networks say 45%, and 42% is true. High scores are right: 99% said, 98% true. The temperature cannot repair the rest.
   Nothing in the search depends on it, because the score limit comes from upside-down light curves, not from the probability.
3. **The networks almost never say "surely empty".** Nearly all scores are above 0.3. That is correct: most artificial transits here are too weak to see, so a window that looks empty
   still hides one in about 4 of 10 cases in this test.
4. **A score of 0.96 is not "96% planet".** Half of the test windows have a transit. In the search we expect about 345 transits of planets that cross once or twice
   (`results/expected_yield_2026-12-16.md`) in about 56,500 separate windows: 0.6%. At that rate one window with exactly 0.96 is worth 13%, and 40% of all windows with 0.96 or more would be real.
   - The 40% rests on only 4 false alarms: 21% to 71% from counting alone.
   - It is also too kind: the artificial planets go up to 12 Earth radii, real ones are mostly smaller and their dips weaker.
   - Check against the real search: 4 false alarms in 2,301 windows mean about 80 (22 to 210) in the 47,000 windows of the clean stars. The search has 39 events with 0.96 or more there,
     and 122 when the light curves are upside down. **So noise alone can explain the number of events.** A high score only says "look at this one".

Not tested: the 15 networks of the search itself (same recipe, other stars; 3 vote on a clean star, not 5), and real transits.
