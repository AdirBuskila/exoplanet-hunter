# AI-assisted (Claude): tests of the centroid test on synthetic pixel movies, daily task 14 Dec 2026.
import numpy as np
import pytest

from transit_hunter.centroid import (CentroidThresholds, centroid_test, centroid_xy, control_images,
                                     difference_image, parse_tp_script, peak_pixel, read_tpf)

CAD = 2.0 / 1440.0
TARGET = (5.3, 5.1)      # column, row
NEIGHBOUR = (8.0, 4.0)   # 2.9 pixels away


def psf(xy, flux, n=11, width=0.8):
    ys, xs = np.mgrid[0:n, 0:n]
    g = np.exp(-((xs - xy[0]) ** 2 + (ys - xy[1]) ** 2) / (2 * width ** 2))
    return flux * g / g.sum()


def movie(rng, dip_on="target", depth=0.02, days=6.0, noise=3.0, t0=2003.0, dur=0.1, drift=0.0):
    """An 11 x 11 pixel movie: our star (1000 e-/s) and a neighbour (300 e-/s); one of them dims by `depth`."""
    t = 2000.0 + np.arange(0, days, CAD)
    star, nb = psf(TARGET, 1000.0), psf(NEIGHBOUR, 300.0)
    dim = (np.abs(t - t0) <= dur / 2).astype(float) * depth
    slow = 1.0 + drift * (t - t0)                      # slow brightening of our star
    zero = np.zeros_like(t)
    f = (star[None] * (slow - (dim if dip_on == "target" else zero))[:, None, None]
         + nb[None] * (1.0 - (dim if dip_on == "neighbour" else zero))[:, None, None])
    return t, (f + rng.normal(0, noise, f.shape)).astype(np.float32), t0 - dur / 2, t0 + dur / 2


def test_parse_tp_script():
    text = ("#!/bin/sh\n"
            "curl -C - -L -o tess2026005125623-s0099-0000000000860419-0300-s_tp.fits "
            "https://mast.stsci.edu/api/v0.1/Download/file/?uri=mast:TESS/product/"
            "tess2026005125623-s0099-0000000000860419-0300-s_tp.fits\n")
    urls = parse_tp_script(text)
    assert list(urls) == [(860419, 99)]
    assert urls[(860419, 99)].endswith("-s_tp.fits") and urls[(860419, 99)].startswith("https://mast.stsci.edu")


def test_difference_image_shows_the_missing_light_only():
    t, f, a, b = movie(np.random.default_rng(0), noise=0.0)
    diff, out, n_in, n_out = difference_image(t, f, a, b)
    assert n_in == pytest.approx(72, abs=2) and n_out == pytest.approx(144, abs=4)
    np.testing.assert_allclose(diff, 0.02 * psf(TARGET, 1000.0), atol=1e-3)    # 2% of our star, no neighbour
    np.testing.assert_allclose(out, psf(TARGET, 1000.0) + psf(NEIGHBOUR, 300.0), atol=1e-2)


def test_difference_image_cancels_a_slow_drift():
    t, f, a, b = movie(np.random.default_rng(0), noise=0.0, depth=0.0, drift=0.05)
    diff = difference_image(t, f, a, b)[0]
    assert np.abs(diff).max() < 1e-2      # 5% per day of drift and no dip: nothing is left


def test_difference_image_needs_both_sides():
    t, f, a, b = movie(np.random.default_rng(0))
    keep = t < b + 0.01                    # the data end right after the dip
    assert difference_image(t[keep], f[keep], a, b) is None
    assert centroid_test(t[keep], f[keep], a, b, TARGET)["cen_status"] == "no_data"


def test_peak_and_centroid():
    img = psf(TARGET, 1000.0) + psf(NEIGHBOUR, 3000.0)
    assert peak_pixel(img) == (8, 4)                         # the brighter neighbour
    assert peak_pixel(img, near=TARGET, radius=1) == (5, 5)  # our star, when told where to look
    x, y = centroid_xy(img, (5, 5))
    assert abs(x - TARGET[0]) < 0.25 and abs(y - TARGET[1]) < 0.25
    assert np.isnan(centroid_xy(-np.ones((5, 5)), (2, 2))[0])


def test_control_images_stay_away_from_the_dip():
    t, f, a, b = movie(np.random.default_rng(1))
    ctrl = control_images(t, f, a, b, n=30)
    assert ctrl.shape == (30, 11, 11)
    # none of them holds the dip: their summed light near our star is noise around zero
    sums = ctrl[:, 4:7, 4:7].sum(axis=(1, 2))
    assert np.abs(np.median(sums)) < 3 * sums.std() / np.sqrt(30) + 1.0
    assert np.abs(sums).max() < 0.25 * (0.02 * 1000.0)


def test_dip_on_our_star_is_on_target():
    for seed in range(5):
        t, f, a, b = movie(np.random.default_rng(seed), dip_on="target")
        r = centroid_test(t, f, a, b, TARGET)
        assert r["cen_status"] == "on_target", r
        assert r["cen_snr"] > 10 and r["cen_offset_pix"] < 0.3


def test_dip_on_the_neighbour_is_off_target():
    for seed in range(5):
        t, f, a, b = movie(np.random.default_rng(seed), dip_on="neighbour", depth=0.1)
        r = centroid_test(t, f, a, b, TARGET)
        assert r["cen_status"] == "off_target", r
        true = np.hypot(NEIGHBOUR[0] - TARGET[0], NEIGHBOUR[1] - TARGET[1])
        assert abs(r["cen_offset_pix"] - true) < 0.4
        assert r["cen_offset_arcsec"] == pytest.approx(21.0 * r["cen_offset_pix"])
        assert r["cen_offset_sigma"] > 3


def test_faint_dip_is_weak_not_a_verdict():
    t, f, a, b = movie(np.random.default_rng(3), dip_on="neighbour", depth=0.0005)
    r = centroid_test(t, f, a, b, TARGET)
    assert r["cen_status"] == "weak" and np.isnan(r["cen_offset_pix"])


def test_without_a_catalogue_position_the_brightest_star_is_the_reference():
    t, f, a, b = movie(np.random.default_rng(4), dip_on="target")
    assert centroid_test(t, f, a, b, None)["cen_status"] == "on_target"
    assert centroid_test(t, f, a, b, (np.nan, np.nan))["cen_status"] == "on_target"


def test_thresholds_are_used():
    t, f, a, b = movie(np.random.default_rng(5), dip_on="target")
    assert centroid_test(t, f, a, b, TARGET, th=CentroidThresholds(min_snr=1e6))["cen_status"] == "weak"


def test_read_tpf_applies_proper_motion(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    n = 200
    t = 2000.0 + np.arange(n) * CAD
    flux = np.ones((n, 11, 11), dtype=np.float32)
    flux[3] = np.nan                                   # an empty image: dropped
    quality = np.zeros(n, dtype=np.int32)
    quality[:5] = 1                                    # flagged images: dropped
    cols = [fits.Column(name="TIME", format="D", array=t),
            fits.Column(name="FLUX", format="121E", dim="(11,11)", array=flux),
            fits.Column(name="QUALITY", format="J", array=quality)]
    scale = 21.0 / 3600.0
    ah = fits.Header()
    for k, v in dict(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRPIX1=6.0, CRPIX2=6.0, CRVAL1=100.0, CRVAL2=0.0,
                     CDELT1=-scale, CDELT2=scale).items():
        ah[k] = v
    aper = np.zeros((11, 11), dtype=np.int32)
    aper[5, 5] = 3

    def write(name, **pm):
        h0 = fits.Header()
        h0["RA_OBJ"], h0["DEC_OBJ"] = 100.0, 0.0
        for k, v in pm.items():
            h0[k] = v
        path = tmp_path / name
        fits.HDUList([fits.PrimaryHDU(header=h0), fits.BinTableHDU.from_columns(cols),
                      fits.ImageHDU(aper, header=ah)]).writeto(path)
        return read_tpf(path)

    d = write("still.fits")
    assert d["time"].size == n - 5 and d["flux"].shape == (n - 5, 11, 11)
    assert d["aperture"].sum() == 1 and d["aperture"][5, 5]
    np.testing.assert_allclose(d["target_xy"], [5.0, 5.0], atol=1e-6)      # the reference pixel, 0-based
    # 1 arcsec / year to the north for ~21.9 years (BTJD 2000 = mid 2020 + ...) = about one pixel up
    years = (np.median(t[5:]) + 2457000.0 - 2451545.0) / 365.25
    d = write("moving.fits", PMRA=0.0, PMDEC=1000.0)
    np.testing.assert_allclose(d["target_xy"], [5.0, 5.0 + years / 21.0], atol=1e-3)


def test_script_tables(tmp_path):
    """scripts/17_centroid_check.py: cen_* columns per row, one movie per (star, sector), counts per group."""
    import pandas as pd
    from conftest import load_script
    from transit_hunter.download import save_npz_atomic
    mod = load_script("17_centroid_check.py")
    t, f, a, b = movie(np.random.default_rng(0), dip_on="target")
    p = tmp_path / "TIC1_S099_tpf.npz"
    save_npz_atomic(p, time=t, flux=f, target_xy=np.array(TARGET), aperture=np.ones((11, 11), bool))
    ev = pd.DataFrame(dict(tic=[1, 1, 2], sector=[99, 99, 99], t_start=[a, a, a], t_end=[b, b, b],
                           local_snr=[20.0, 2.0, 20.0], group=["planet", "planet", "eb"]))
    df = mod.centroid_table(ev, {(1, 99): p, (2, 99): None}, min_snr=5.0)
    assert df["cen_status"].tolist() == ["on_target", "weak", "no_data"]     # measured, too weak, no pixel file
    assert len(df) == 3 and df.loc[0, "cen_offset_pix"] < 0.3
    c = mod.group_counts(df).set_index("group")
    assert c.loc["planet", "measured"] == 1 and c.loc["planet", "too weak"] == 1
    assert c.loc["eb", "no pixel data / no flank"] == 1 and c.loc["eb", "off target %"] == "-"
    text = mod.known_report(df, "2026-12-14", mod.CentroidThresholds(), 5.0)
    assert "TIC" not in text and "| planet |" in text


def test_reference_is_the_catalogue_position_not_the_brightest_pixel():
    """Our star is faint and sits next to a 30x brighter one (the usual case for M dwarfs in crowded fields):
    a dip on our star must still be on target."""
    rng = np.random.default_rng(7)
    t = 2000.0 + np.arange(0, 6.0, CAD)
    bright_nb = (6.6, 5.9)                                  # 1.5 pixels away
    dim = (np.abs(t - 2003.0) <= 0.05).astype(float) * 0.1
    f = psf(TARGET, 300.0)[None] * (1.0 - dim)[:, None, None] + psf(bright_nb, 9000.0)[None]
    f = (f + rng.normal(0, 3.0, f.shape)).astype(np.float32)
    r = centroid_test(t, f, 2002.95, 2003.05, TARGET)
    assert r["cen_status"] == "on_target", r
    assert r["cen_offset_pix"] < 0.35


def test_a_stronger_spot_far_away_does_not_reject_a_dip_on_our_star():
    """Our star dims AND a bright star at the stamp edge dims more at the same time (e.g. the pointing moved):
    on target, with the other spot reported. The same far star alone is off target."""
    rng = np.random.default_rng(8)
    t = 2000.0 + np.arange(0, 6.0, CAD)
    far = (9.6, 9.4)                                           # 6 pixels away
    dim = (np.abs(t - 2003.0) <= 0.05).astype(float)
    noise = rng.normal(0, 3.0, (t.size, 11, 11))
    both = psf(TARGET, 1000.0)[None] * (1 - 0.03 * dim)[:, None, None] + psf(far, 5000.0)[None] * (1 - 0.05 * dim)[:, None, None]
    r = centroid_test(t, (both + noise).astype(np.float32), 2002.95, 2003.05, TARGET)
    assert r["cen_status"] == "on_target" and r["cen_other_spot_pix"] > 5 and r["cen_offset_pix"] < 0.35, r
    only_far = psf(TARGET, 1000.0)[None] + psf(far, 5000.0)[None] * (1 - 0.05 * dim)[:, None, None]
    r = centroid_test(t, (only_far + noise).astype(np.float32), 2002.95, 2003.05, TARGET)
    assert r["cen_status"] == "off_target" and np.isnan(r["cen_other_spot_pix"]), r
    # the near neighbour of the other tests (2.9 pixels) still counts as off target
    t2, f2, a, b = movie(np.random.default_rng(0), dip_on="neighbour", depth=0.1)
    assert centroid_test(t2, f2, a, b, TARGET)["cen_status"] == "off_target"


def test_a_varying_edge_star_does_not_hide_the_spot():
    """A bright star at the stamp edge flickers all the time, so it has the largest difference pixel by chance. The
    dip on the neighbour is fainter but far above ITS noise: it must be found (before 15 Dec: "weak")."""
    from transit_hunter.centroid import find_spot
    rng = np.random.default_rng(9)
    t, f, a, b = movie(rng, dip_on="neighbour", depth=0.2)
    edge = psf((0.5, 9.5), 20000.0)
    hour = (t * 24).astype(int) - int(t[0] * 24)
    flicker = rng.normal(0, 0.02, hour.max() + 1)[hour]          # 2% brightness changes from hour to hour
    f = (f + edge[None] * (1 + flicker)[:, None, None]).astype(np.float32)
    f[(t >= a) & (t <= b)] -= (0.01 * edge).astype(np.float32)   # a bit fainter during the dip: an ordinary flicker
    diff = difference_image(t, f, a, b)[0]
    ctrl = control_images(t, f, a, b)
    assert peak_pixel(diff)[0] <= 1                              # the old rule picks the edge star
    assert np.hypot(*(np.array(find_spot(diff, ctrl)) - NEIGHBOUR)) < 1.1
    assert centroid_test(t, f, a, b, TARGET)["cen_status"] == "off_target"


def test_box_sums_match_the_slow_version():
    from transit_hunter.centroid import box_sum, box_sums
    img = np.random.default_rng(0).normal(size=(6, 7))
    fast = box_sums(img)
    assert all(fast[y, x] == pytest.approx(box_sum(img, (x, y))) for y in range(6) for x in range(7))
    np.testing.assert_allclose(box_sums(np.stack([img, 2 * img]))[1], 2 * fast)


def test_a_change_of_the_whole_background_has_no_place():
    """Scattered light: every pixel drops by the same amount. Strong, but nowhere in particular: no verdict."""
    t, f, a, b = movie(np.random.default_rng(11), depth=0.0)
    f[(t >= a) & (t <= b)] -= 1.5
    r = centroid_test(t, f, a, b, TARGET)
    assert r["cen_snr"] > 5 and r["cen_status"] == "weak" and r["cen_sigma_pix"] > 1, r


# AI-assisted (Claude), 26 Dec 2026
def test_sector_list_survives_a_cut_off_and_a_refused_download(tmp_path, monkeypatch):
    import http.client
    import io
    import urllib.error

    import pytest

    from transit_hunter import centroid as c

    line = "curl https://x/tess2020-s0031-0000000000000007-0198-s_tp.fits"
    answers = [http.client.IncompleteRead(b"half", 9), urllib.error.HTTPError("u", 503, "busy", None, None), io.BytesIO(line.encode())]

    def fake(req, timeout):
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    waits = []
    monkeypatch.setattr(c.urllib.request, "urlopen", fake)
    monkeypatch.setattr(c._read_url, "__defaults__", (10, 60, waits.append))
    assert list(c.sector_tp_urls(31, tmp_path)) == [(7, 31)] and waits == [60, 60]

    answers[:] = [urllib.error.HTTPError("u", 404, "no", None, None)]
    with pytest.raises(urllib.error.HTTPError):       # a file that does not exist is not asked for again
        c.sector_tp_urls(32, tmp_path)
    assert not (tmp_path / "tesscurl_sector_32_tp.sh").exists()
