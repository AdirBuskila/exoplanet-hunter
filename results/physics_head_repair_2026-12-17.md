# Physics head: repaired by telling it the noise level?

AI-assisted (Claude), `scripts/43_physics_head_repair.py`. Only the physics head was trained again, on frozen networks (5 final detectors).
Typical error = median of |estimate / truth - 1|; a negative difference means that the cure is better. Tilt = median estimate / truth.

| Sample | Quantity | Version | Typical error | 95% range | Cure minus this (points) | 95% range | Tilt |
|---|---|---|---|---|---|---|---|
| Artificial transits of M dwarfs (501) | Depth | Depth in noise units (the cure) | 10.5% | 9.5% to 11.6% | | | 0.98 |
| Artificial transits of M dwarfs (501) | Depth | As it was (control) | 46.3% | 41.0% to 51.0% | -35.7 | -40.7 to -30.5 | 0.92 |
| Artificial transits of M dwarfs (501) | Depth | Noise as an extra input | 15.1% | 13.6% to 16.7% | -4.6 | -6.0 to -3.0 | 0.96 |
| Artificial transits of M dwarfs (501) | Duration | Depth in noise units (the cure) | 6.3% | 5.5% to 7.1% | | | 0.99 |
| Artificial transits of M dwarfs (501) | Duration | As it was (control) | 6.1% | 5.5% to 7.0% | +0.1 | -0.2 to +0.4 | 0.99 |
| Artificial transits of M dwarfs (501) | Duration | Noise as an extra input | 6.0% | 5.3% to 6.7% | +0.3 | -0.2 to +0.8 | 0.99 |
| Real transits up to 9.2 h (217) | Depth | Depth in noise units (the cure) | 14.5% | 12.6% to 16.9% | | | 1.04 |
| Real transits up to 9.2 h (217) | Depth | As it was (control) | 653.2% | 503.1% to 795.8% | -638.8 | -782.3 to -488.7 | 7.53 |
| Real transits up to 9.2 h (217) | Depth | Noise as an extra input | 25.8% | 22.4% to 29.3% | -11.4 | -14.9 to -7.7 | 0.91 |
| Real transits up to 9.2 h (217) | Duration | Depth in noise units (the cure) | 10.7% | 8.9% to 12.3% | | | 1.07 |
| Real transits up to 9.2 h (217) | Duration | As it was (control) | 10.8% | 9.0% to 12.6% | -0.1 | -0.7 to +0.5 | 1.07 |
| Real transits up to 9.2 h (217) | Duration | Noise as an extra input | 7.7% | 6.4% to 9.0% | +3.0 | +1.2 to +4.7 | 1.00 |
| Real transits longer than 9.2 h (55) | Depth | Depth in noise units (the cure) | 74.7% | 59.4% to 85.3% | | | 0.27 |
| Real transits longer than 9.2 h (55) | Depth | As it was (control) | 446.1% | 240.8% to 681.0% | -371.4 | -607.5 to -163.5 | 5.46 |
| Real transits longer than 9.2 h (55) | Depth | Noise as an extra input | 29.1% | 22.1% to 39.0% | +45.6 | +30.2 to +57.6 | 0.88 |
| Real transits longer than 9.2 h (55) | Duration | Depth in noise units (the cure) | 56.8% | 46.4% to 63.9% | | | 0.43 |
| Real transits longer than 9.2 h (55) | Duration | As it was (control) | 56.3% | 46.1% to 63.6% | +0.5 | -1.7 to +1.6 | 0.44 |
| Real transits longer than 9.2 h (55) | Duration | Noise as an extra input | 51.8% | 41.4% to 61.0% | +5.0 | +1.0 to +8.2 | 0.48 |

## Reading (AI-assisted, Claude; written by hand, rerunning the script with the same --md deletes it)

1. **The cause is proven.** Training the old head again changes nothing (46% error). If the head names the depth in units of the noise and the known noise turns it into a real depth, the error is 10.5% on
   artificial and 14.5% on real transits, about as good as the simple fit (9.7% and 11.6%). The length does not change. The rule written beforehand is met.
2. **"Noise as an extra input" also helps, but less** up to 9.2 hours (15.1% and 25.8%): the network then has to learn the conversion, and bright stars have less noise than any it trained on.
3. **Transits longer than 9.2 hours stay wrong** (depth 4 times too small, length half): the head hardly saw any. There the extra-input version has the smaller depth error; not explained, not used.
4. **Not shown yet:** whether the whole network, trained with the cure from the start, detects better or worse. That is run 20. The old claim that the redraw-the-dip loss brings nothing was
   measured with a head that could not know the depth, so run 20 tests it again.
