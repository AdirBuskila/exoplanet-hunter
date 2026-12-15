# AI-assisted (Claude): tests of the source-star step (no network), daily task 15 Dec 2026.
import numpy as np
import pandas as pd
import pytest

from transit_hunter.source_star import (aperture_header_text, combine_positions, gaia_tmag, load_wcs, pixel_to_sky_offset,
                                        rank_sources, star_min_period, star_offsets, verdict)

RA, DEC = 100.0, 60.0


def gaia(rows):
    """rows: (east arcsec, north arcsec, gmag) at epoch 2016"""
    c = np.cos(np.deg2rad(DEC)) * 3600
    return pd.DataFrame([dict(source_id=i, ra=RA + e / c, dec=DEC + n / 3600, pmra=0.0, pmdec=0.0, gmag=g, bp_rp=np.nan,
                              radius=0.5, logg=4.8, eb_freq=np.nan) for i, (e, n, g) in enumerate(rows)])


def test_tmag_of_a_sun_like_star():
    assert gaia_tmag(4.65 + 5, 0.82) == pytest.approx(4.26 + 5, abs=0.06)      # the Sun: T is ~0.4 mag below G
    assert gaia_tmag(10.0, np.nan) == pytest.approx(9.57)


def test_proper_motion_moves_the_star():
    g = gaia([(0, 0, 12)]).assign(pmra=1000.0, pmdec=-500.0)
    e, n = star_offsets(g, RA, DEC, 2026.0)
    assert e[0] == pytest.approx(10.0, abs=1e-6) and n[0] == pytest.approx(-5.0, abs=1e-6)


def test_verdicts():
    stars = gaia([(0, 0, 13), (25, 0, 13), (0, 8, 22)])           # us, an equal neighbour, a very faint star close by
    t = float(gaia_tmag(13, np.nan))

    def v(place, depth=0.02):
        return verdict(rank_sources(stars, place, depth, t, RA, DEC, 2016.0))
    assert v((1, 0, 4))["src_status"] == "target_only"            # the faint star fits in place but needs depth > 1
    assert v((24, 1, 4))["src_status"] == "other" and v((24, 1, 4))["src_best_other_dist"] == pytest.approx(25, abs=.01)
    assert v((12, 0, 5))["src_status"] == "target_or_other"
    assert v((0, -60, 4))["src_status"] == "none"
    assert verdict(rank_sources(stars.iloc[1:], (24, 1, 4), 0.02, t, RA, DEC, 2016.0))["src_status"] == "no_target"


def test_combining_dips_shrinks_only_the_noise():
    e, n, s = combine_positions([0, 10], [0, 0], [10, 10], floor=3.0)
    assert e == pytest.approx(5) and n == 0
    assert s == pytest.approx(np.sqrt((100 - 9) / 2 + 9))
    assert combine_positions([0] * 100, [0] * 100, [3.0] * 100, floor=3.0)[2] >= 3.0


def test_long_transits_need_a_big_star():
    p = star_min_period(5 / 24, [0.17, 1.0, np.nan], [5.12, 4.44, 4.4])
    assert p[0] > 200                # 5 hours on a tiny M dwarf: the period must be very long
    assert p[1] == pytest.approx(365 * (5 / 24 / 0.54) ** 3, rel=0.05) and np.isnan(p[2])
    assert star_min_period(0.54, 1.0, 4.438)[0] == pytest.approx(365, rel=0.05)      # Earth and the Sun


def test_sky_map_from_the_end_of_a_file(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    h = fits.Header()
    for k, v in dict(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRPIX1=6.0, CRPIX2=6.0, CRVAL1=RA, CRVAL2=DEC,
                     CDELT1=-21 / 3600, CDELT2=21 / 3600).items():
        h[k] = v
    p = tmp_path / "x.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.zeros((300, 300))),
                  fits.ImageHDU(np.zeros((11, 11), np.int32), header=h)]).writeto(p)
    text = aperture_header_text(p.read_bytes()[-60000:])
    (tmp_path / "h.hdr").write_text(text, encoding="ascii")
    e, n = pixel_to_sky_offset(load_wcs(tmp_path / "h.hdr"), (4.0, 6.0), RA, DEC)    # one pixel left = east, one up
    assert e == pytest.approx(21, abs=0.05) and n == pytest.approx(21, abs=0.05)
    assert aperture_header_text(b"nothing here") is None


def test_dips_of_different_depth_are_not_combined():
    from conftest import load_script
    mod = load_script("22_source_star.py")
    assert mod.groups_of([0.02, 0.30, 0.025, 0.32]) == [0, 1, 0, 1]
    assert mod.groups_of([0.02]) == [0]
