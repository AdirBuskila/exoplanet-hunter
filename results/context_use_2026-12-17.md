# Do the networks use the context, and which clear dips do they miss? (2026-12-17)

AI-assisted (Claude), `scripts/41_context_use.py`. The rules are in the script's header, written before the scores were seen.

1184 test stars, 501 findable artificial transits (signal-to-noise ratio >= 7), 2,301 empty windows, 5 trainings per network.

## Reading (written by hand; running the script again with the same --md deletes it)

- **The control changed the story.** Shuffling alone seems to say that every network needs the far light curve. But reversing the far part in time,
  which keeps the waves of the star, costs the two networks without a transformer just as much (differences -0.3 and +2.2 points, both ranges include zero).
  Their loss comes from the cut at 12 hours, which they never saw in training.
- **Only TransitUNet clearly uses the order of the light curve beyond 12 hours.** It loses 10 (without flipped noise in the training) to 23 points (final training) more
  when the order is destroyed than when it is reversed. That is 11 points more than the equally big network without transformer (4 to 19) and 21 more than AstroNet
  (12 to 28). This is the first direct evidence for the reason the transformer was built in.
- **What this does not say.** It does not prove that the lead over AstroNet (3.6 points) comes from the context; it fits that idea. Using the context also has a price: when
  the far light curve is strange, TransitUNet suffers more than AstroNet. On shuffled light curves it raises many false alarms: a star's slow wave looks like a
  transit when the rest of the window looks quiet.
- **The control was added after the first scores were seen**, so the rules written beforehand cover only the first two tables. The control made the claims weaker, not stronger.
- **Missed dips.** TransitUNet misses 51 of 501 "clear" dips, and AstroNet misses 48 of the same 51. Most are not clear in the data: the signal-to-noise ratio is
  computed from the planet that was put in, but noise or our detrending filled part of the dip, or points are missing. If less than about 58% of the depth is left, only 47% are found
  (signal-to-noise 7 to 10), otherwise 84-90%. So a better network can win little here; cleaning the light curves better could win more. Length, grazing path, slow noise and
  position in the window show no measurable effect of their own.

## Part 1: the order of the light curve far from the dip is destroyed

| Findable transits found (1% false alarms) | everything as it is | order kept within 48 h | order kept within 24 h | order kept within 12 h | order kept within 6 h |
|---|---|---|---|---|---|
| TransitUNet | 90.6% | 84.6% | 74.7% | 58.2% | 47.3% |
| the same size without transformer | 88.8% | 83.5% | 81.4% | 70.2% | 57.1% |
| TransitUNet, final training | 89.8% | 82.4% | 72.7% | 53.7% | 44.8% |
| AstroNet, final training | 86.2% | 77.8% | 75.8% | 70.5% | 65.4% |

![Context](context_use_2026-12-17.png)

Loss when only the order within 12 hours is kept (points):

| | loss | 95% range |
|---|---|---|
| TransitUNet | +32.4 | +26.6 to +40.5 |
| the same size without transformer | +18.6 | +13.1 to +25.8 |
| TransitUNet, final training | +36.0 | +29.0 to +41.8 |
| AstroNet, final training | +15.6 | +10.0 to +24.5 |
| TransitUNet loses more than the same size without transformer by | +13.9 | +7.7 to +20.4 |
| TransitUNet, final training loses more than AstroNet, final training by | +20.4 | +12.4 to +25.8 |

Control: beyond 12 hours the light curve is reversed in time instead of shuffled (same seams, the waves of the star survive):

| | found | loss | 95% range | shuffling loses more by | 95% range |
|---|---|---|---|---|---|
| TransitUNet | 68.5% | +22.1 | +16.2 to +27.3 | +10.3 | +3.8 to +19.2 |
| the same size without transformer | 69.9% | +18.9 | +13.0 to +25.0 | -0.3 | -8.1 to +8.8 |
| TransitUNet, final training | 76.9% | +12.9 | +8.6 to +16.9 | +23.2 | +16.0 to +29.6 |
| AstroNet, final training | 72.7% | +13.5 | +9.3 to +18.9 | +2.2 | -5.3 to +11.7 |

| Loss beyond the control | points | 95% range |
|---|---|---|
| TransitUNet minus the same size without transformer | +10.6 | +3.8 to +18.5 |
| TransitUNet, final training minus AstroNet, final training | +21.0 | +12.4 to +28.1 |

Empty windows that pass the threshold of the untouched light curves, after the far points are shuffled (1.0% before):

| | within 48 h | within 24 h | within 12 h | within 6 h |
|---|---|---|---|---|
| TransitUNet | 2.2% | 6.2% | 15.0% | 21.0% |
| the same size without transformer | 2.2% | 4.4% | 8.6% | 16.5% |
| TransitUNet, final training | 2.9% | 8.0% | 16.1% | 21.6% |
| AstroNet, final training | 3.3% | 5.6% | 8.3% | 13.6% |

## Part 2: what do the missed clear dips have in common?

501 of 501 findable transits can be measured. Final training, whole light curve. Change of the odds of being found when one property grows by one standard deviation and the others stay the same (above 1 = easier to find; 95% range over stars):

| Property | TransitUNet | AstroNet |
|---|---|---|
| signal-to-noise ratio | x22.31 (11.62 to 84.10) | x27.85 (13.71 to 97.15) |
| length of the dip | x1.00 (0.59 to 1.67) | x0.92 (0.59 to 1.37) |
| grazing path (impact parameter) | x0.94 (0.64 to 1.33) | x0.95 (0.70 to 1.27) |
| slow noise of the star | x1.05 (0.77 to 1.46) | x0.95 (0.71 to 1.25) |
| share of the depth that is left | x1.90 (1.36 to 3.17) | x2.09 (1.55 to 3.16) |
| missing points in the dip | x0.48 (0.34 to 0.59) | x0.44 (0.32 to 0.55) |
| distance to the window's edge | x0.87 (0.55 to 1.25) | x0.86 (0.62 to 1.18) |

The same without a model: share found, in thirds of each property, only dips with a signal-to-noise ratio of 7 to 10:

| Property | thirds at | TransitUNet low / middle / high | AstroNet low / middle / high |
|---|---|---|---|
| length (hours) | 4.14, 5.17 | 77% / 78% / 66% | 64% / 76% / 54% |
| impact parameter | 0.24, 0.55 | 68% / 81% / 72% | 60% / 72% / 62% |
| slow noise (1 = white) | 1.27, 2.73 | 78% / 67% / 77% | 70% / 62% / 61% |
| share of the depth left | 0.58, 0.80 | 47% / 84% / 90% | 32% / 80% / 81% |

Missed by most of the 5 TransitUNets: 51 of 501. With the depth that is really left and the star's own slow noise counted, 98% of them have a signal-to-noise ratio below 7, against 48% of the found ones (median 2.6 against 7.4).
Of those 51, AstroNet misses 48 too.
