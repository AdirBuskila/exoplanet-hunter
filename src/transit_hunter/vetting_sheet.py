# AI-assisted (Claude): one-page "vetting sheet" per dip from the TESS pixel data, daily task 14 Dec 2026.
"""A picture of one dip that a person can check by eye in a few seconds.

The centroid test (centroid.py) turns the pixel data into one verdict. Before we trust that verdict on a list of
candidates, someone should look at what it saw. The sheet has four panels, all from the target pixel file:

  1. light curve: the sum of the pixels SPOC used for our star (its "aperture"), 1 day either side of the dip,
     with the in-dip time (orange) and the two comparison stretches before / after (grey) shaded
  2. the star field: the mean image outside the dip; + = our star (catalogue position), white outline = aperture
  3. the difference image (before/after minus during): where light went missing; + = our star, o = where the test
     put the spot
  4. the same difference image in units of its noise (each pixel divided by its scatter in 40 control difference
     images made at other times): what is real and what is noise

What to look for: a planet of our star makes one spot on the +, in panels 3 and 4, and a dip in panel 1.
A neighbour makes the spot on another star of panel 2. A spot at the edge of the stamp, or a pattern of
positive and negative pixels, is usually the spacecraft's pointing jitter or a bright star moving, not a dip.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .centroid import centroid_xy, control_images, difference_image, find_spot, peak_pixel


def aperture_lightcurve(flux, aperture) -> np.ndarray:
    """Sum of the aperture pixels per image, divided by its median (so 1 = normal brightness)."""
    flux = np.asarray(flux, dtype=float)
    aper = np.asarray(aperture, dtype=bool)
    if not aper.any():                       # no aperture stored: use every pixel
        aper = np.ones(flux.shape[1:], dtype=bool)
    s = np.nansum(flux[:, aper], axis=1)
    med = np.nanmedian(s)
    return s / med if np.isfinite(med) and med != 0 else s


def pixel_snr_image(diff, controls) -> np.ndarray:
    """The difference image divided, pixel by pixel, by its robust scatter in the control difference images."""
    c = np.asarray(controls, dtype=float)
    mad = np.nanmedian(np.abs(c - np.nanmedian(c, axis=0)), axis=0) * 1.4826
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(mad > 0, np.asarray(diff, dtype=float) / mad, np.nan)


def event_sheet(time, flux, aperture, target_xy, t_start: float, t_end: float, out_path: Path,
                title: str = "", note: str = "", window_d: float = 1.0) -> bool:
    """Draw the four-panel sheet for one dip into out_path (PNG). False when the dip has no usable pixel data."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    time, flux = np.asarray(time), np.asarray(flux)
    d = difference_image(time, flux, t_start, t_end)
    if d is None:
        return False
    diff, out, _, _ = d
    ctrl = control_images(time, flux, t_start, t_end)
    snr = pixel_snr_image(diff, ctrl) if len(ctrl) >= 10 else np.full(diff.shape, np.nan)
    spot = centroid_xy(diff, find_spot(diff, ctrl) if len(ctrl) >= 10 else peak_pixel(diff))
    lc = aperture_lightcurve(flux, aperture)

    dur = t_end - t_start
    fig = plt.figure(figsize=(11, 6.2))
    gs = fig.add_gridspec(2, 3, height_ratios=(1, 1.35))
    ax = fig.add_subplot(gs[0, :])
    m = (time > t_start - window_d) & (time < t_end + window_d)
    ax.plot(time[m], (lc[m] - 1) * 1e3, ".", ms=1.5, color="0.35")
    ax.axvspan(t_start, t_end, color="tab:orange", alpha=0.25, lw=0)
    for a, b in ((t_start - 1.25 * dur, t_start - 0.25 * dur), (t_end + 0.25 * dur, t_end + 1.25 * dur)):
        ax.axvspan(a, b, color="0.6", alpha=0.18, lw=0)
    ax.set_xlabel("time (BTJD days)")
    ax.set_ylabel("aperture flux - 1 (ppt)")
    ax.set_title(title, fontsize=10)

    def show(k, img, label, cmap, sym):
        a = fig.add_subplot(gs[1, k])
        img = np.asarray(img, dtype=float)
        if sym:
            v = np.nanmax(np.abs(img)) if np.isfinite(img).any() else 1.0
            im = a.imshow(img, origin="lower", cmap=cmap, vmin=-v, vmax=v)
        else:
            im = a.imshow(img, origin="lower", cmap=cmap)
        fig.colorbar(im, ax=a, fraction=0.046, pad=0.03)
        if np.all(np.isfinite(target_xy)):
            a.plot(target_xy[0], target_xy[1], "+", color="lime", ms=14, mew=2)
        a.set_title(label, fontsize=9)
        a.set_xticks([])
        a.set_yticks([])
        return a

    a = show(0, np.log10(np.clip(out, 1, None)), "star field (log, + = our star)", "gray", False)
    aper = np.asarray(aperture, dtype=bool)
    if aper.any():
        a.contour(aper.astype(float), levels=[0.5], colors="white", linewidths=0.8)
    a = show(1, diff, "missing light (o = measured spot)", "RdBu_r", True)
    a.plot(spot[0], spot[1], "o", mfc="none", mec="k", ms=12, mew=1.5)
    show(2, snr, "missing light / noise (sigma)", "RdBu_r", True)
    if note:
        fig.text(0.01, 0.005, note, fontsize=8, va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    return True
