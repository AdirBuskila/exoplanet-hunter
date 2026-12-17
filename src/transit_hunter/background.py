# AI-assisted (Claude): is the dip only a jump of the background, for example a passing asteroid? Daily task, 16 Dec 2026.
"""Did the STAR get fainter, or did the sky around it get brighter?

TESS pixels also collect sky light. For a 2-minute target the pipeline measures that background in the dark pixels of the
star's own small image (the "stamp", about 11 x 11 pixels) and subtracts it from every pixel. When an asteroid drifts
through those dark pixels, the pipeline takes its light for background and subtracts too much EVERYWHERE, also from our star.
The light curve then shows a smooth dip of a few hours, as long as the asteroid needs to cross the stamp: just like a transit.

In the difference image (light before and after the dip minus light during it, see centroid.py) the two cases look different:
  a real dip       the missing light is one spot on a star; the empty pixels far from it stay at zero
  background jump  the same amount of light is missing in all pixels, also in empty ones; often the asteroid itself is
                   there as a bright (negative) streak

So we measure the missing light in the pixels far from our star (their median `b`: a streak covers only a few pixels and does
not move a median) and ask which part of the dip it explains:

    bkg_frac = b x (number of pixels in the aperture) / (missing light summed over the aperture)

0 = the dip is all on the star, 1 = the dip is all background. The flag `background_jump` needs both a large part
(>= max_frac) and a background change that is clearly real (>= min_sigma, from the same measurement at other times).

Limits: an asteroid that crosses the star itself adds light (a bump, not a dip). A change of the whole background that the
pipeline did correct leaves nothing here, as it should. A dip with bkg_frac just under the limit can still be partly fake.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .centroid import _robust_std, control_images, difference_image

BACKGROUND_FLAG = "background_jump"
UNEVEN_CAUTION = "uneven_sky"


@dataclass
class BackgroundThresholds:
    max_frac: float = 0.5     # at least half of the dip is background: it is not the star's dip any more
    min_sigma: float = 5.0    # the background change itself must be this clear (same limit as the centroid spot)
    min_dist_pix: float = 2.5  # "far from our star": beyond the bulk of its own light


def far_pixels(shape, target_xy, aperture, min_dist_pix: float) -> np.ndarray:
    """True for the pixels that are outside the aperture and at least min_dist_pix from our star."""
    ys, xs = np.mgrid[0:shape[0], 0:shape[1]]
    ap = np.asarray(aperture, bool)
    if target_xy is not None and np.all(np.isfinite(target_xy)):
        x, y = float(target_xy[0]), float(target_xy[1])
    else:
        x, y = float(xs[ap].mean()), float(ys[ap].mean())
    return ~ap & (np.hypot(xs - x, ys - y) >= min_dist_pix)


def background_test(time, flux, t_start: float, t_end: float, target_xy=None, aperture=None, n_control: int = 40,
                    seed: int = 0, th: BackgroundThresholds = BackgroundThresholds()) -> dict:
    """bkg_status ("ok", "background", "no_data") and the numbers behind it: bkg_frac (see above), bkg_sigma (strength of the
    background change), bkg_level (missing light per empty pixel, e-/s)."""
    nan = float("nan")
    res = dict(bkg_status="no_data", bkg_frac=nan, bkg_sigma=nan, bkg_level=nan)
    time, flux = np.asarray(time), np.asarray(flux)
    if flux.ndim != 3 or aperture is None or not np.any(aperture):
        return res
    d = difference_image(time, flux, t_start, t_end)
    if d is None:
        return res
    diff = d[0]
    ap = np.asarray(aperture, bool)
    far = far_pixels(diff.shape, target_xy, ap, th.min_dist_pix) & np.isfinite(diff)
    ctrl = control_images(time, flux, t_start, t_end, n_control, seed)
    if far.sum() < 10 or len(ctrl) < 10:
        return res
    level = float(np.median(diff[far]))
    noise = _robust_std(np.median(ctrl[:, far], axis=1))
    missing = float(np.nansum(diff[ap]))
    sigma = level / noise if noise > 0 else nan
    frac = level * int(ap.sum()) / missing if missing > 0 else nan
    bad = np.isfinite(sigma) and sigma >= th.min_sigma and np.isfinite(frac) and frac >= th.max_frac
    res.update(bkg_status="background" if bad else "ok", bkg_frac=frac, bkg_sigma=sigma, bkg_level=level)
    return res


# AI-assisted (Claude), 17 Dec
def uneven_sky_test(time, flux, t_start: float, t_end: float, target_xy=None, aperture=None, n_control: int = 40, seed: int = 0,
                    th: BackgroundThresholds = BackgroundThresholds()) -> dict:
    """Stray light after a data gap often lies across the image as a slope: too bright on one side, too dark on the other. Its median is
    near zero, so background_test does not see it. Here the SIZE of the change counts, whatever its sign: the median of |missing light| over
    the far pixels. Same two limits. A dip next to a gap is measured against its free side only (sky_side).
    sky_status: "ok", "uneven", "no_data"; sky_frac: that change x aperture pixels / missing light in the aperture; sky_sigma: its strength
    against the same measurement at other times. Used as a caution, not as a rejection: the dip may still be real under the stray light."""
    nan = float("nan")
    res = dict(sky_status="no_data", sky_frac=nan, sky_sigma=nan, sky_side="")
    time, flux = np.asarray(time), np.asarray(flux)
    if flux.ndim != 3 or aperture is None or not np.any(aperture):
        return res
    for side in (None, "before", "after"):
        d = difference_image(time, flux, t_start, t_end, side=side)
        if d is not None:
            break
    else:
        return res
    diff, ap = d[0], np.asarray(aperture, bool)
    far = far_pixels(diff.shape, target_xy, ap, th.min_dist_pix) & np.isfinite(diff)
    ctrl = control_images(time, flux, t_start, t_end, n_control, seed, side=side)
    if far.sum() < 10 or len(ctrl) < 10:
        return res
    level, usual = float(np.median(np.abs(diff[far]))), np.median(np.abs(ctrl[:, far]), axis=1)
    noise, missing = _robust_std(usual), float(np.nansum(diff[ap]))
    sigma = (level - float(np.median(usual))) / noise if noise > 0 else nan
    frac = level * int(ap.sum()) / missing if missing > 0 else nan
    bad = np.isfinite(sigma) and sigma >= th.min_sigma and np.isfinite(frac) and frac >= th.max_frac
    res.update(sky_status="uneven" if bad else "ok", sky_frac=frac, sky_sigma=sigma, sky_side=side or "both")
    return res
