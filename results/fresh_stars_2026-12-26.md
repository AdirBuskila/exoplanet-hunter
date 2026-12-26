# The main results on stars never used before (26 Dec 2026)

AI-assisted (Claude), made by `scripts/66_fresh_stars.py`; the rules at the top of that file were written before any score.

7,074 clean M dwarfs of sectors 25-30, 73-98 and 109, 24,277 windows, 5,054 clear artificial transits (SNR >= 7), 12,033 empty windows.

| Question | first | second | difference | 95% range |
|---|---|---|---|---|
| **Main:** detector against AstroNet | 0.932 | 0.918 | +0.014 | +0.006 to +0.021 |
| **Second:** with against without transformer, same size | 0.937 | 0.931 | +0.006 | -0.002 to +0.015 |
| with against without transformer (smaller) | 0.937 | 0.933 | +0.005 | -0.002 to +0.012 |
| physics head told the noise against not | 0.930 | 0.932 | -0.003 | -0.008 to +0.004 |
| two-transit training against run 20's | 0.925 | 0.930 | -0.004 | -0.012 to +0.003 |
| detector against box search | 0.932 | 0.673 | +0.259 | +0.239 to +0.280 |

Share found at 1% false alarms, by strength of the dip (SNR):

| SNR | n | detector | astronet | detector_noise | detector_two10 | plain | no_transformer_wide | no_transformer | box |
|---|---|---|---|---|---|---|---|---|---|
| 0-4 | 5948 | 0.018 | 0.015 | 0.018 | 0.016 | 0.018 | 0.016 | 0.016 | 0.011 |
| 4-6 | 898 | 0.171 | 0.141 | 0.167 | 0.155 | 0.156 | 0.158 | 0.159 | 0.013 |
| 6-8 | 630 | 0.511 | 0.450 | 0.509 | 0.492 | 0.493 | 0.483 | 0.489 | 0.019 |
| 8-10 | 498 | 0.795 | 0.751 | 0.785 | 0.773 | 0.790 | 0.772 | 0.773 | 0.016 |
| 10-15 | 826 | 0.905 | 0.881 | 0.905 | 0.898 | 0.917 | 0.906 | 0.910 | 0.133 |
| 15-25 | 952 | 0.967 | 0.960 | 0.964 | 0.960 | 0.985 | 0.980 | 0.981 | 0.834 |
| 25-inf | 2492 | 0.995 | 0.994 | 0.993 | 0.992 | 0.997 | 0.996 | 0.997 | 0.997 |
