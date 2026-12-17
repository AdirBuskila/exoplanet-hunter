# AI-assisted (Claude): tests of the background-jump (asteroid) test on synthetic pixel movies, 16 Dec 2026.
import numpy as np
import pandas as pd
import pytest
from conftest import load_script
from test_centroid import TARGET, movie, psf

from transit_hunter.background import BACKGROUND_FLAG, background_test, far_pixels, uneven_sky_test
from transit_hunter.candidates import add_background, add_tiers

AP = np.zeros((11, 11), bool)
AP[4:7, 4:7] = True


def asteroid_movie(rng, t0=2003.0, dur=0.25, flux=250.0):
    """Our star never changes. An asteroid crosses the top rows; the 'pipeline' takes the mean of the dark pixels as the
    sky and subtracts it from every pixel, as SPOC does with the dark pixels of a 2-minute stamp."""
    t, f, _, _ = movie(rng, depth=0.0, t0=t0)
    on = np.abs(t - t0) <= dur / 2
    for i in np.flatnonzero(on):
        x = 10.0 * (t[i] - (t0 - dur / 2)) / dur
        f[i] += psf((x, 1.0), flux)
    dark = far_pixels((11, 11), TARGET, AP, 2.5)
    f = f - f[:, dark].mean(axis=1)[:, None, None]
    return t, f, t0 - dur / 2, t0 + dur / 2


def test_asteroid_is_a_background_jump():
    t, f, a, b = asteroid_movie(np.random.default_rng(0))
    inside, ap_lc = (t >= a) & (t <= b), f[:, AP].sum(axis=1)
    assert ap_lc[inside].mean() < ap_lc[~inside].mean() - 10      # the light curve really shows a fake dip
    r = background_test(t, f, a, b, TARGET, AP)
    assert r["bkg_status"] == "background" and r["bkg_frac"] > 0.8 and r["bkg_sigma"] > 5


@pytest.mark.parametrize("who", ["target", "neighbour"])
def test_a_dip_of_a_star_is_not_background(who):
    t, f, a, b = movie(np.random.default_rng(1), dip_on=who, depth=0.05 if who == "target" else 0.3)
    r = background_test(t, f, a, b, TARGET, AP)
    assert r["bkg_status"] == "ok"
    if who == "target":
        assert abs(r["bkg_frac"]) < 0.1


def test_no_data():
    t, f, a, b = movie(np.random.default_rng(2))
    assert background_test(t, f, a, b, TARGET, None)["bkg_status"] == "no_data"
    assert background_test(t, f, t[0] - 1, t[0] - 0.9, TARGET, AP)["bkg_status"] == "no_data"


def test_flag_reaches_the_tier():
    ev = pd.DataFrame(dict(tic=[1, 2, 3], score=[0.99, 0.98, 0.97], flags=["", "", "v_shaped"], passed=[True, True, False]))
    bkg = pd.DataFrame(dict(bkg_status=["background", "ok"], bkg_frac=[0.9, 0.0]), index=[0, 1])   # row 2 was not tested
    out = add_tiers(add_background(add_background(ev, bkg), bkg)).set_index("tic")               # a rerun adds no second flag
    assert out.loc[1, "tier"] == "failed_vetting" and out.loc[1, "flags"] == BACKGROUND_FLAG
    assert out.loc[2, "tier"] == "candidate" and out.loc[3, "flags"] == "v_shaped"


def test_table_script_and_flag_sets(tmp_path):
    s = load_script("36_background_check.py")
    t, f, a, b = asteroid_movie(np.random.default_rng(3))
    np.savez(tmp_path / "TIC7_S099_tpf.npz", time=t, flux=f, target_xy=np.array(TARGET), aperture=AP)
    ev = pd.DataFrame(dict(tic=[7, 8], sector=[99, 99], t_start=[a, a], t_end=[b, b], group="planet"), index=[4, 9])
    out = s.background_table(ev, tmp_path)
    assert out["bkg_status"].to_dict() == {4: "background", 9: "no_data"}
    assert s.group_counts(out).iloc[0]["background jumps"] == 1
    c = load_script("15_candidate_table.py")
    assert c._only_pixel_flags("centroid_off_target;background_jump")
    assert not c._only_pixel_flags("background_jump;v_shaped") and not c._only_pixel_flags("") and not c._only_pixel_flags(np.nan)


def test_ecliptic_latitude():
    s = load_script("37_background_ecliptic.py")
    assert np.allclose(s.ecliptic_lat([0.0, 270.0], [0.0, 66.56]), [0.0, 90.0], atol=0.05)   # spring point, ecliptic pole
    assert s.row("a", "b", [1.0, 20.0])["closer than 15 deg"] == "1 (50%)"


# AI-assisted (Claude), 17 Dec: stray light that lies across the image as a slope
def slope_movie(rng, t0=2003.0, dur=0.25, gap=False):
    t, f, _, _ = movie(rng, depth=0.0, t0=t0)
    on = np.abs(t - t0) <= dur / 2
    xs = np.mgrid[0:11, 0:11][1]
    f[on] -= (4.0 * (xs - 5.0) / 5.0 + 1.0).astype(f.dtype)      # - on one side, + on the other, a little missing in the middle
    if gap:
        keep = ~((t < t0 - dur / 2 - 0.01) & (t > t0 - 3 * dur))
        t, f = t[keep], f[keep]
    return t, f, t0 - dur / 2, t0 + dur / 2


@pytest.mark.parametrize("gap", [False, True])
def test_a_slope_of_stray_light_is_seen_also_next_to_a_gap(gap):
    t, f, a, b = slope_movie(np.random.default_rng(5), gap=gap)
    r = uneven_sky_test(t, f, a, b, TARGET, AP)
    assert r["sky_status"] == "uneven" and r["sky_side"] == ("after" if gap else "both")
    if gap:
        assert background_test(t, f, a, b, TARGET, AP)["bkg_status"] == "no_data"      # the older test needs both sides
    ev = pd.DataFrame(dict(tic=[1], score=[0.99], flags=[""], passed=[True], nb_n_possible=[0.0]))
    out = add_tiers(add_background(ev, pd.DataFrame([{"bkg_status": "no_data", **r}])))
    assert out.loc[0, "tier"] == "candidate" and out.loc[0, "cautions"] == "uneven_sky"      # a caution, not a rejection


@pytest.mark.parametrize("who", ["target", "neighbour"])
def test_the_dip_of_a_star_leaves_the_sky_even(who):
    t, f, a, b = movie(np.random.default_rng(1), dip_on=who, depth=0.05 if who == "target" else 0.3)
    assert uneven_sky_test(t, f, a, b, TARGET, AP)["sky_status"] == "ok"
