# AI-assisted (Claude): tests of the dipper check and of the full-frame cutout reader (no network), 15 Dec 2026.
import numpy as np
import pytest

from conftest import load_script
from transit_hunter.dippers import hourly, is_dipper, sector_stats


def month(rng, noise=3e-3):
    t = np.arange(0, 26, 10 / 1440)
    t = t[(t < 12) | (t > 13.5)]          # the mid-sector data gap
    return t, 1 + rng.normal(0, noise, t.size)


def test_a_star_with_irregular_deep_fadings_is_a_dipper():
    t, f = month(np.random.default_rng(0))
    for c, w, d in ((3.1, .3, .3), (6.4, .2, .15), (9.0, .4, .4), (16.2, .3, .1), (21.5, .5, .25)):
        f = f - d * np.exp(-0.5 * ((t - c) / w) ** 2)
    s = sector_stats(t, 800 * f)
    assert s["amp"] > 0.1 and s["asym"] > 0.25 and is_dipper(s)


def test_quiet_spotted_and_one_transit_stars_are_not():
    t, f = month(np.random.default_rng(1))
    assert not is_dipper(sector_stats(t, f))
    assert not is_dipper(sector_stats(t, f + 0.06 * np.sin(2 * np.pi * t / 2.7)))
    one = f - 0.1 * (np.abs(t - 8) < 3 / 24)             # a 10% deep, 6 hour long single transit
    assert not is_dipper(sector_stats(t, one))


def test_ramps_at_gap_edges_are_cut_and_short_data_is_not_judged():
    t, f = month(np.random.default_rng(2))
    f = f - 0.3 * np.exp(-np.abs(t - 13.5) / 0.1) * (t >= 13.5)
    assert sector_stats(t, f)["amp"] < 0.02
    th, _ = hourly(t, f)
    assert th.min() >= 0.5 and not ((th > 11.5) & (th < 14.0)).any()
    s = sector_stats(t[:300], f[:300])
    assert np.isnan(s["amp"]) and not is_dipper(s)


def test_cutout_background_is_removed_and_bad_images_dropped():
    fits = pytest.importorskip("astropy.io.fits")
    import io
    mod = load_script("24_cutout_dip.py")
    rng = np.random.default_rng(3)
    n, sky = 60, np.linspace(100, 300, 60)
    flux = sky[:, None, None] + rng.normal(0, 0.1, (n, 11, 11))
    flux[:, 5, 5] += 1000
    q = np.zeros(n, int)
    q[:4] = 8
    flux[4] = 0                                           # an empty image
    tab = fits.BinTableHDU.from_columns([
        fits.Column(name="TIME", format="D", array=2000 + np.arange(n) / 400),
        fits.Column(name="FLUX", format="121E", dim="(11,11)", array=flux),
        fits.Column(name="QUALITY", format="J", array=q)])
    b = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU(), tab, fits.ImageHDU(np.ones((11, 11), np.int32))]).writeto(b)
    d = mod.read_cutout(b.getvalue())
    assert len(d["time"]) == n - 5
    assert np.abs(d["flux"][:, 0, 0]).max() < 1 and np.allclose(d["flux"][:, 5, 5], 1000, atol=1)
