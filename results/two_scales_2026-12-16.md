# A second, coarser look for long transits

AI-assisted (Claude), `scripts/39_two_scales.py`, 2026-12-16. No new training.

## Real known single transits

272 clear transits (strength >= 7), 204 of them also fit in a coarse window; noise: 2973 fine and 1095 coarse windows upside down.

| Transits | number | Network | Fine look (as now) | Coarse look only | Both looks | Both minus fine | 95% range |
|---|---|---|---|---|---|---|---|
| all | 272 | TransitUNet | 68.4% | 51.7% | 70.9% | +2.5 points | -8.6 to +10.0 |
| up to 9.2 h | 217 | TransitUNet | 81.4% | 51.3% | 76.1% | -5.3 points | -17.2 to +1.5 |
| longer than 9.2 h | 55 | TransitUNet | 17.1% | 53.1% | 50.2% | +33.1 points | +16.5 to +48.5 |
| all | 272 | AstroNet | 72.1% | 54.7% | 74.7% | +2.6 points | -6.6 to +9.7 |
| up to 9.2 h | 217 | AstroNet | 83.2% | 54.7% | 79.2% | -4.1 points | -15.0 to +2.7 |
| longer than 9.2 h | 55 | AstroNet | 28.4% | 54.5% | 57.1% | +28.7 points | +13.6 to +45.6 |

Both networks together (fine look, 1% of the upside-down windows pass):

| Pair | all | up to 9.2 h | longer than 9.2 h |
|---|---|---|---|
| two copies of TransitUNet | 70.2% | 83.4% | 18.2% |
| two copies of AstroNet | 74.7% | 85.0% | 34.0% |
| TransitUNet + AstroNet | 72.9% | 85.6% | 22.5% |

## Artificial transits, M dwarf test stars

502 clear transits (strength >= 7), 294 of them also fit in a coarse window; noise: 9676 fine and 3126 coarse windows upside down.

| Transits | number | Network | Fine look (as now) | Coarse look only | Both looks | Both minus fine | 95% range |
|---|---|---|---|---|---|---|---|
| all | 502 | TransitUNet | 85.9% | 44.4% | 83.0% | -2.9 points | -8.1 to -0.2 |
| up to 9.2 h | 493 | TransitUNet | 86.6% | 44.2% | 83.4% | -3.2 points | -8.5 to -0.7 |
| longer than 9.2 h | 9 | TransitUNet | 44.4% | 55.6% | 57.8% | +13.3 points | -10.0 to +40.0 |
| all | 502 | AstroNet | 81.6% | 40.6% | 75.0% | -6.6 points | -12.2 to -2.3 |
| up to 9.2 h | 493 | AstroNet | 81.9% | 40.2% | 75.3% | -6.7 points | -12.5 to -2.5 |
| longer than 9.2 h | 9 | AstroNet | 62.2% | 60.0% | 60.0% | -2.2 points | -26.7 to +30.0 |

Both networks together (fine look, 1% of the upside-down windows pass):

| Pair | all | up to 9.2 h | longer than 9.2 h |
|---|---|---|---|
| two copies of TransitUNet | 87.0% | 87.7% | 45.6% |
| two copies of AstroNet | 82.8% | 83.1% | 66.7% |
| TransitUNet + AstroNet | 85.0% | 85.6% | 55.6% |


## Reading (AI-assisted, Claude)

How it works: the points are averaged in pairs, so a 14-hour transit looks like a 7-hour one, a length the networks know. The total number of false-alarm windows
is the same in every column.

1. **The long transits come back without new training**: 17% -> 50% for TransitUNet, 28% -> 57% for AstroNet; both ranges are well above zero. So the networks missed
   them because of their length, not because the stars are of another kind. Only 41 of the 55 long ones fit into a coarse window (14 days, inside a 27-day sector); of those 41, TransitUNet finds 60%.
2. **On M dwarfs it costs 2.9 points** (0.2 to 8.1), because only half of the false-alarm budget is left for the normal look and nearly all transits there are short (493 of 502).
3. **By the rule written beforehand (at most 1 point lost) it is not used for the M dwarf search.** For a search around Sun-like stars it would be worth having.
4. **TransitUNet + AstroNet together** are no better than two copies of the better one: the two networks find mostly the same dips.
5. These M dwarf transits are new draws, with the upside-down threshold. The lead over AstroNet is 4.3 points here (-0.3 to +10.1): the same size as before (3.6), but this smaller test alone does not prove it.
6. Limits: the real sample was already used in the test earlier that day, where the problem was seen; only 9 artificial transits are longer than 9.2 hours, too few to read. The fine-look numbers of the
   real sample differ a little from script 38's (68.4% against 66.9%), because here all upside-down windows are the noise, not only the empty ones.
