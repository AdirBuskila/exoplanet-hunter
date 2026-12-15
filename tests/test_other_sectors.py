# AI-assisted (Claude): tests of scripts/23_other_sectors.py (no network), 15 Dec 2026.
import numpy as np
import pytest

from conftest import load_script
from transit_hunter.repeats import find_repeats


def ffi(rng, t_first, exp_min, dip_at=None, days=12.0, noise=1e-3):
    t = t_first + np.arange(0, days, exp_min / 1440)
    f = 500 * (1 + rng.normal(0, noise, t.size))
    if dip_at is not None:
        f[np.abs(t - dip_at) < 2.5 / 24] *= 0.99
    return t, f, exp_min / 1440


def test_thirty_minute_images_fill_the_grid():
    mod = load_script("23_other_sectors.py")
    t, f, e = ffi(np.random.default_rng(0), 100.0, 30)
    f[100:110] = np.nan
    tg, fg = mod.to_grid(t, f, e)
    assert np.allclose(np.diff(tg), 10 / 1440) and np.nanmedian(fg) == pytest.approx(1)
    assert np.isnan(fg).sum() == 30 and len(fg) == 3 * len(t)
    t, f, e = ffi(np.random.default_rng(0), 100.0, 200 / 60)      # 200-second images: three per bin
    assert len(mod.to_grid(t, f, e)[0]) == pytest.approx(len(t) / 3, abs=2)


def test_a_dip_in_an_old_sector_is_listed_and_gives_the_period():
    mod = load_script("23_other_sectors.py")
    rng = np.random.default_rng(1)
    new = mod.to_grid(*ffi(rng, 4000.0, 10, dip_at=4005.0))
    old = mod.to_grid(*ffi(rng, 3960.0, 30, dip_at=3965.0))
    empty = mod.to_grid(*ffi(rng, 3900.0, 30))
    b = mod.strong_boxes(*old, 5 / 24)
    assert len(b) == 1 and b[0]["t_mid"] == pytest.approx(3965.0, abs=0.03) and b[0]["depth"] == pytest.approx(.01, rel=.25)
    assert mod.strong_boxes(*empty, 5 / 24) == []
    rep = find_repeats([new, old, empty], 4005.0, 5 / 24, 0.01, n_random=50)
    assert rep["rep_n_seen"] == 1 and rep["rep_p"] > 0.05     # one other dip pairs with ANY start: no small p-value
    n = 40 / rep["rep_period"]                    # the period, or 40 days divided by a whole number
    assert n == pytest.approx(round(n), abs=0.02 * max(1, round(n)))


def test_both_file_formats_are_read(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    mod = load_script("23_other_sectors.py")
    t = 2000.0 + np.arange(50) / 144

    def write(name, **cols):
        hdu = fits.BinTableHDU.from_columns([fits.Column(name=k, format="D", array=np.asarray(v, float))
                                             for k, v in cols.items()])
        fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(tmp_path / name)
        return mod.read_ffi(tmp_path / name)
    q = np.zeros(50)
    q[:5] = 1
    a, f, e = write("qlp.fits", TIME=t, SAP_FLUX=np.ones(50), KSPSAP_FLUX=np.zeros(50), QUALITY=q)
    assert len(a) == 45 and (f == 1).all() and e == pytest.approx(1 / 144, rel=1e-3)
    a, f, _ = write("tars.fits", TIME=t + 2457000, FLUX=np.full(50, 2.0))
    assert len(a) == 50 and (f == 2).all() and a[0] == pytest.approx(2000.0, abs=1e-6)
