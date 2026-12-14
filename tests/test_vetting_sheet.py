# AI-assisted (Claude): tests for the vetting sheet (pixel-data pictures), daily task 14 Dec 2026.
import numpy as np
import pandas as pd

from conftest import load_script
from transit_hunter.vetting_sheet import aperture_lightcurve, event_sheet, pixel_snr_image


def _movie(dip_xy=(5, 5), depth=0.2, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    time = np.arange(n) * (2 / 1440) + 2000.0
    yy, xx = np.mgrid[:11, :11]
    star = 1000 * np.exp(-((xx - 5) ** 2 + (yy - 5) ** 2) / 2.0)
    other = 1000 * np.exp(-((xx - dip_xy[0]) ** 2 + (yy - dip_xy[1]) ** 2) / 2.0)
    flux = np.repeat(star[None] + (other[None] if dip_xy != (5, 5) else 0), n, axis=0).astype(float)
    t0, t1 = time[2000], time[2000 + 90]
    inside = (time >= t0) & (time <= t1)
    src = other if dip_xy != (5, 5) else star
    flux[inside] -= depth * src
    flux += rng.normal(0, 2.0, flux.shape)
    aper = (np.hypot(xx - 5, yy - 5) <= 1.5)
    return time, flux, aper, np.array([5.0, 5.0]), t0, t1


def test_aperture_lightcurve_normalised_and_dips():
    time, flux, aper, _, t0, t1 = _movie()
    lc = aperture_lightcurve(flux, aper)
    assert abs(np.median(lc) - 1) < 1e-3
    inside = (time >= t0) & (time <= t1)
    assert lc[inside].mean() < 0.9


def test_aperture_lightcurve_without_aperture_uses_all_pixels():
    flux = np.ones((10, 3, 3))
    assert np.allclose(aperture_lightcurve(flux, np.zeros((3, 3), bool)), 1.0)


def test_pixel_snr_peaks_where_light_went_missing():
    rng = np.random.default_rng(1)
    ctrl = rng.normal(0, 1.0, (40, 11, 11))
    diff = np.zeros((11, 11))
    diff[3, 8] = 20.0
    snr = pixel_snr_image(diff, ctrl)
    assert np.unravel_index(np.nanargmax(snr), snr.shape) == (3, 8)
    assert 10 < snr[3, 8] < 40


def test_event_sheet_writes_png_and_refuses_without_flanks(tmp_path):
    time, flux, aper, txy, t0, t1 = _movie(dip_xy=(8, 3))
    out = tmp_path / "a.png"
    assert event_sheet(time, flux, aper, txy, t0, t1, out, title="t", note="n")
    assert out.stat().st_size > 10_000
    # a dip at the very start has no "before" images -> no sheet
    assert not event_sheet(time, flux, aper, txy, time[0], time[50], tmp_path / "b.png")


def test_script_sheets_counts_missing_pixel_files(tmp_path):
    mod = load_script("18_vetting_sheets.py")
    time, flux, aper, txy, t0, t1 = _movie()
    np.savez(tmp_path / "TIC7_S101_tpf.npz", time=time, flux=flux, target_xy=txy, aperture=aper, tic=7, sector=101)
    ev = pd.DataFrame({"tic": [7, 8], "sector": [101, 101], "t_start": [t0, t0], "t_end": [t1, t1],
                       "cen_status": ["on_target", "off_target"]})
    idx = mod.sheets(ev, tmp_path / "out", tpf_dir=tmp_path)
    assert list(idx["status"]) == ["ok", "no_tpf"]
    assert (tmp_path / "out" / idx["sheet"][0]).exists()
