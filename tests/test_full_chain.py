# AI-assisted (Claude): tests of the artificial transits in the pixels and of the whole-chain test, 17 Dec 2026.
import numpy as np
import pandas as pd
import pytest
from conftest import load_script
from test_centroid import CAD, NEIGHBOUR, TARGET, movie, psf

from transit_hunter.background import background_test
from transit_hunter.centroid import centroid_test, difference_image
from transit_hunter.pixel_injection import inject_pixels, model_at, star_image, star_rate


def box_model(t, t0=2003.0, dur=0.1, depth=0.05):
    return 1.0 - depth * (np.abs(t - t0) <= dur / 2)


def test_star_image_holds_all_the_light_at_the_right_place():
    p = star_image((21, 21), (10.3, 9.8))
    ys, xs = np.mgrid[0:21, 0:21]
    assert p.sum() == pytest.approx(1.0, abs=1e-6)
    assert ((p * xs).sum(), (p * ys).sum()) == (pytest.approx(10.3, abs=0.01), pytest.approx(9.8, abs=0.01))   # a little off: whole pixels
    assert star_image((11, 11), (0.0, 5.0)).sum() < 0.8       # a star at the edge loses light


def test_star_rate():
    assert star_rate(20.44) == pytest.approx(1.0)
    assert star_rate(15.44) == pytest.approx(100.0)


def test_only_the_light_of_our_star_is_missing():
    t, f, _, _ = movie(np.random.default_rng(0), depth=0.0, noise=0.0)
    new = inject_pixels(f, box_model(t), TARGET, 20.44 - 2.5 * 3)      # 1000 e-/s
    diff = difference_image(t, new, 2002.95, 2003.05)[0]
    assert diff.sum() == pytest.approx(0.05 * 1000, rel=0.01)
    assert np.allclose(new[0], f[0])                                   # nothing changes outside the dip
    assert new.dtype == f.dtype


def test_the_pixel_checks_see_the_injected_dip():
    t, f, _, _ = movie(np.random.default_rng(1), depth=0.0)
    ap = np.zeros((11, 11), bool)
    ap[4:7, 4:7] = True
    new = inject_pixels(f, box_model(t), TARGET, 12.94)
    r = centroid_test(t, new, 2002.95, 2003.05, TARGET)
    assert r["cen_status"] == "on_target" and r["cen_snr"] > 10
    assert background_test(t, new, 2002.95, 2003.05, TARGET, ap)["bkg_status"] == "ok"
    wrong = inject_pixels(f, box_model(t), NEIGHBOUR, 12.94)           # the neighbour dims instead
    assert centroid_test(t, wrong, 2002.95, 2003.05, TARGET)["cen_status"] == "off_target"


def test_model_at_skips_missing_steps_and_is_1_outside():
    bt = np.arange(0, 1, 0.1)
    ratio = np.ones(10)
    ratio[4:7] = 0.9
    ratio[5] = np.nan
    m = model_at(np.array([-1.0, 0.0, 0.5, 2.0]), bt, ratio)
    assert m == pytest.approx([1.0, 1.0, 0.9, 1.0])


def test_found_injections_takes_the_best_event_on_the_injected_time():
    s = load_script("47_full_chain_injection.py")
    inj = pd.DataFrame(dict(lc_id=[0, 1, 2], t0=[5.0, 5.0, 5.0], snr=[9, 9, 9]))
    ev = pd.DataFrame(dict(lc_id=[0, 0, 1, 2], t_start=[4.9, 4.8, 7.0, 4.9], t_end=[5.1, 5.2, 7.2, 5.1], t_mid=[5, 5, 7.1, 5],
                           depth=0.01, score=[0.97, 0.99, 0.99, 0.5]))
    got = s.found_injections(inj, ev, 0.96)
    assert got["lc_id"].tolist() == [0] and got["score"].tolist() == [0.99]      # 1: elsewhere, 2: below the cut


def test_pass_curve_multiplies_the_two_stages():
    s = load_script("47_full_chain_injection.py")
    light = pd.DataFrame(dict(snr=[8, 8, 8, 8, 12, 12], rp_earth=[2, 2, 2, 2, 2, 9], passed=[True, True, True, False, True, False], is_eb=False))
    pixel = pd.DataFrame(dict(snr=[8, 8], tier=["candidate", "failed_vetting"]))
    c = s.pass_curve(light, pixel, np.array([7, 10, 15]))
    assert c["light"].tolist() == [0.75, 1.0] and c["both"].iloc[0] == pytest.approx(0.375)   # the 9 R_earth planet is left out
    assert np.isnan(c["both"].iloc[1])


def test_sample_has_one_row_per_star_and_only_survivors():
    s = load_script("47_full_chain_injection.py")
    df = pd.DataFrame(dict(tic=[1, 1, 2, 3, 4], snr=[8, 8, 8, 8, 20.0], rp_earth=[2, 2, 2, 2, 2], passed=[True, True, False, True, True]))
    got = s.choose_sample(df, per_bin=5)
    assert sorted(got["tic"]) == [1, 3, 4]


def test_wilson_range():
    s = load_script("47_full_chain_injection.py")
    lo, hi = s.wilson(9, 10)
    assert 0.7 < lo < 0.9 < hi < 1.0


def test_report_has_counts_only_and_the_yield_script_reads_the_curve():
    s, y = load_script("47_full_chain_injection.py"), load_script("33_expected_yield.py")
    light = pd.DataFrame(dict(tic=987654321, snr=[5, 8, 12, 20, 30.0], rp_earth=2.0, passed=True, is_eb=False, flags=None))
    pixel = light.assign(tier=["candidate"] * 4 + ["failed_vetting"], flags=[None] * 4 + ["centroid_off_target"], cautions="centroid_unmeasured",
                         cen_status="on_target", cen_snr=6.0, local_snr=6.0)
    known = pd.DataFrame(dict(group=["planet"], cen_status=["on_target"], cen_snr=[5.0], local_snr=[10.0]))
    text, curve = s.report(light, pixel, known, "2026-12-17")
    assert "987654321" not in text and "`centroid_off_target`" in text
    share = y.full_chain_share(curve)
    assert len(share) == len(y.SNR_EDGES) - 1
    assert share.tolist() == [1, 1, 1, 1, 1, 1, 1, 0]          # 0-7 is one measured range, above 25 nothing passed


def test_blind_look_score_and_flip():
    b = load_script("48_blind_look.py")
    key = pd.DataFrame(dict(case=[1, 2, 3], truth=["planet", "noise", "planet"]))
    got = b.score(key, pd.DataFrame(dict(case=[1, 2, 3], verdict=["keep", "reject", "unclear"])))
    assert got.loc["planet"].tolist() == [1, 1, 0] and got.loc["noise"].tolist() == [0, 0, 1]
    with pytest.raises(ValueError):
        b.score(key, pd.DataFrame(dict(case=[1, 2], verdict=["keep", "reject"])))
    f = np.ones((5, 2, 2), np.float32)
    f[2] = 0.9
    assert np.allclose(b.flip_movie(f)[2], 1.1) and np.allclose(b.flip_movie(f)[0], 1.0)
