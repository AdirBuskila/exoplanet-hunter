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
- **Missed dips.** TransitUNet misses 51 of 501 "clear" dips, and AstroNet misses 48 of the same 51. They are unlucky more than special: the signal-to-noise ratio is computed from
  the planet that was put in, but in the missed ones the noise left only 80% of the depth (found ones: 100%), and points are missing more often (20% of them lost more than a fifth of the
  dip, against 3%). With signal-to-noise 7 to 10, 54% are found in the third with the shallowest measured dips and 90% in the deepest third. Length, grazing path, slow noise and position in the
  window show no measurable effect of their own.
- **Our cleaning is not the problem.** It removes 4% of a typical dip and 8% of the missed ones. A slower running median (3 or 4 days) would give back 1 to 4 points of depth and let more of the
  star's own waves through, so it is not worth a new training.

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
| signal-to-noise ratio | x20.51 (10.52 to 75.07) | x25.64 (12.97 to 85.94) |
| length of the dip | x1.03 (0.61 to 1.75) | x0.97 (0.61 to 1.44) |
| grazing path (impact parameter) | x0.84 (0.57 to 1.19) | x0.84 (0.61 to 1.11) |
| slow noise of the star | x1.04 (0.76 to 1.45) | x0.94 (0.71 to 1.23) |
| share of the depth that is left | x1.83 (1.29 to 2.93) | x2.07 (1.55 to 3.05) |
| missing points in the dip | x0.47 (0.34 to 0.59) | x0.43 (0.32 to 0.54) |
| distance to the window's edge | x0.88 (0.56 to 1.27) | x0.86 (0.61 to 1.19) |

The same without a model: share found, in thirds of each property, only dips with a signal-to-noise ratio of 7 to 10:

| Property | thirds at | TransitUNet low / middle / high | AstroNet low / middle / high |
|---|---|---|---|
| length (hours) | 4.14, 5.17 | 77% / 78% / 66% | 64% / 76% / 54% |
| impact parameter | 0.24, 0.55 | 68% / 81% / 72% | 60% / 72% / 62% |
| slow noise (1 = white) | 1.27, 2.73 | 78% / 67% / 77% | 70% / 62% / 61% |
| share of the depth left | 0.83, 1.10 | 54% / 78% / 90% | 38% / 72% / 84% |

Missed by most of the 5 TransitUNets: 51 of 501. With the depth that is really left and the star's own slow noise counted, 82% of them have a signal-to-noise ratio below 7, against 31% of the found ones (median 3.5 against 10.5).

What our cleaning removes (the same light curve cleaned with and without the planet, so no noise in this number; medians):

| Running median | dip left, missed ones | dip left, found ones |
|---|---|---|
| 2 days (ours) | 92% | 96% |
| 3 days | 95% | 97% |
| 4 days | 96% | 98% |

Measured depth, noise included: 80% of the true one for the missed dips, 100% for the found ones. More than a fifth of the dip's points are missing in 20% of the missed dips and 3% of the found ones.

Of those 51, AstroNet misses 48 too.
