# Dips vs bumps in the light curves themselves - 2026-12-14

AI-assisted (Claude), daily task. Script: `scripts/16_dip_bump_symmetry.py`. No neural network here:
the box search adds up the flux in a sliding window (1.5-18 h) and is exactly symmetric.

17284 light curves scored (0 too short or unreadable).

## All stars: 17284 light curves

| box SNR >= | light curves with such a dip | with such a bump | bumps / dips |
|---|---|---|---|
| 7 | 12940 | 14310 | 1.11 |
| 10 | 5872 | 8147 | 1.39 |
| 15 | 1864 | 2788 | 1.50 |
| 25 | 665 | 856 | 1.29 |

Median strongest dip 8.74, median strongest bump 9.73; the bump is the stronger of the two in 59% of light curves. Median length: dips 9.2 h, bumps 9.2 h.

## Stars with no catalogue flag (no TOI, CTOI, known planet, eclipsing binary); deep dips kept: 16987 light curves

| box SNR >= | light curves with such a dip | with such a bump | bumps / dips |
|---|---|---|---|
| 7 | 12684 | 14075 | 1.11 |
| 10 | 5710 | 8016 | 1.40 |
| 15 | 1776 | 2747 | 1.55 |
| 25 | 614 | 841 | 1.37 |

Median strongest dip 8.72, median strongest bump 9.74; the bump is the stronger of the two in 59% of light curves. Median length: dips 11.5 h, bumps 9.2 h.

## 'Clean' stars (also no dip above SNR 15: strong dips were removed by this choice): 14437 light curves

| box SNR >= | light curves with such a dip | with such a bump | bumps / dips |
|---|---|---|---|
| 7 | 10271 | 11716 | 1.14 |
| 10 | 3593 | 6089 | 1.69 |
| 15 | 0 | 1550 | - |
| 25 | 0 | 284 | - |

Median strongest dip 8.32, median strongest bump 9.39; the bump is the stronger of the two in 63% of light curves. Median length: dips 9.2 h, bumps 9.2 h.

How to read this: with symmetric noise the two columns are equal within counting noise (about the
square root of the count) and 'the bump is stronger' is 50%. Real transits and eclipses add dips, so
they push the ratio BELOW 1; only flares, their leftovers after clipping, and instrument effects push
it above 1.
