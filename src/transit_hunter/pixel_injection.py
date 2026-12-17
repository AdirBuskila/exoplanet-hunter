# AI-assisted (Claude): artificial transits in the PIXELS, to test the pixel checks on planets we know. Daily task, 17 Dec 2026.
"""The light-curve checks were tested on artificial planets, the pixel checks (centroid, background, source star) only on known ones,
which are mostly bright. To test them on the planets we search for, the same artificial dip must also be in the star's small pixel movie.

A transit takes away a share of OUR star's light only. So from every image we subtract

    (1 - m(t)) x rate x P

m(t) = the transit model (1 outside the dip), rate = the star's light in electrons per second, from its TESS magnitude (20.44 mag
gives 1 e-/s, TESS Instrument Handbook), P = how a point of light spreads over the pixels (the PRF; its sum is 1). Neighbours and noise are untouched:
the result is what TESS would have recorded.

P is a narrow plus a wide Gaussian, each averaged over the pixel. The four numbers were fitted to the 12 cleanest of 232 of our own stamps
(no bright neighbour; 17 Dec): the fit leaves 1% of the peak, and the light found is 0.94 (0.80-1.15) of what the magnitude predicts.
"""
from __future__ import annotations

import numpy as np

ZERO_POINT = 20.44                                   # TESS magnitude of a star that gives 1 e-/s
CORE_SIGMA, WING_SIGMA, WING_SHARE = 0.38, 0.94, 0.58   # pixels, pixels, share of the light in the wide part


def star_rate(tmag: float) -> float:
    """Electrons per second of a star of this TESS magnitude."""
    return float(10 ** (-0.4 * (float(tmag) - ZERO_POINT)))


def _gauss_pixels(centre: float, sigma: float, n: int) -> np.ndarray:
    """The share of a 1-D Gaussian that falls in each of the pixels 0 .. n-1 (pixel i spans i-0.5 .. i+0.5)."""
    from scipy.special import erf
    edges = (np.arange(n + 1) - 0.5 - centre) / (sigma * np.sqrt(2))
    return 0.5 * np.diff(erf(edges))


def star_image(shape: tuple[int, int], xy) -> np.ndarray:
    """P: the share of a star's light in each pixel of a (rows, columns) stamp; xy = (column, row), 0-based."""
    ny, nx = shape
    parts = [w * np.outer(_gauss_pixels(float(xy[1]), s, ny), _gauss_pixels(float(xy[0]), s, nx))
             for w, s in ((1 - WING_SHARE, CORE_SIGMA), (WING_SHARE, WING_SIGMA))]
    return parts[0] + parts[1]


def model_at(time, binned_time, ratio) -> np.ndarray:
    """The transit model at the times of the images, from the 10-minute ratio (light curve with dip / without); NaN steps are skipped.
    1 outside the binned light curve."""
    ok = np.isfinite(ratio)
    return np.interp(time, np.asarray(binned_time)[ok], np.asarray(ratio)[ok], left=1.0, right=1.0)


def inject_pixels(flux, model, target_xy, tmag: float) -> np.ndarray:
    """The pixel movie (images, rows, columns) with our star dimmed by `model` (one value per image)."""
    flux = np.asarray(flux)
    lost = ((1.0 - np.asarray(model)) * star_rate(tmag)).astype(np.float32)
    return (flux - lost[:, None, None] * star_image(flux.shape[1:], target_xy).astype(np.float32)).astype(flux.dtype)
