# AI-assisted (Claude): tests for the ExoFOP TOI / CTOI cross-match, 14 Dec 2026.
import numpy as np
import pandas as pd
from conftest import load_script

from transit_hunter.exofop import (crossmatch, durations_in_days, load_ephemerides, new_since, similar_shape, to_btjd,
                                   transit_offset)


def _rows(**kw):
    base = dict(tic=[1], name=["100.01"], kind=["toi"], disposition=["PC"], epoch_btjd=[2000.0], epoch_err=[0.0],
                period=[10.0], period_err=[0.0], duration_days=[0.1], depth_ppm=[1000.0], date=["2026-01-01"])
    base.update(kw)
    return pd.DataFrame(base)


def test_to_btjd_handles_full_bjd_short_and_junk():
    out = to_btjd([2459000.5, 1596.9, 58596.0, "x", -1])
    assert np.isclose(out[0], 2000.5) and np.isclose(out[1], 1596.9)
    assert np.isnan(out[2:]).all()


def test_transit_offset_periodic_single_and_drift():
    row = _rows().iloc[0]
    off, allowed = transit_offset(2030.02, row)          # 3 orbits later, 0.02 d late
    assert np.isclose(off, 0.02) and np.isclose(allowed, 0.1)
    off, _ = transit_offset(2035.0, row)                 # half-way between transits
    assert np.isclose(abs(off), 5.0)
    drift = _rows(period_err=[0.01], epoch_err=[0.05]).iloc[0]
    _, allowed = transit_offset(2100.0, drift)           # 10 orbits x 0.01 d + 0.05 d + 0.1 d
    assert np.isclose(allowed, 0.25)
    _, allowed = transit_offset(2100.0, _rows(period_err=[5.0]).iloc[0])
    assert np.isclose(allowed, 5.0)                      # never more than half a period
    single = _rows(period=[np.nan]).iloc[0]
    assert np.isclose(transit_offset(2030.0, single)[0], 30.0)
    assert np.isnan(transit_offset(2030.0, _rows(epoch_btjd=[np.nan]).iloc[0])[0])


def test_crossmatch_statuses():
    toi = _rows()
    ctoi = pd.concat([_rows(tic=[2], name=["2.01"], kind=["ctoi"], period=[np.nan], epoch_btjd=[2050.0]),
                      _rows(tic=[1], name=["1.01"], kind=["ctoi"], epoch_btjd=[2003.0])], ignore_index=True)
    ev = pd.DataFrame(dict(tic=[1, 1, 1, 2, 2, 3], t_mid=[2020.01, 2023.0, 2026.0, 2050.05, 2060.0, 2020.0],
                           duration_h=[2.0] * 6))
    x = crossmatch(ev, toi, ctoi)
    assert x["xm_status"].tolist() == ["toi_transit", "ctoi_transit", "star_has_toi", "ctoi_transit",
                                       "star_has_ctoi", "not_on_exofop"]
    assert x["xm_match"].tolist()[:2] == ["TOI 100.01", "CTOI 1.01"]
    assert np.isclose(x["xm_offset_h"].iloc[0], 0.24)
    assert x["xm_n_toi"].tolist() == [1, 1, 1, 0, 0, 0] and x["xm_n_ctoi"].tolist() == [1, 1, 1, 1, 1, 0]
    assert x["xm_star_disp"].iloc[5] == "" and x["xm_star_disp"].iloc[0] == "PC"


def test_crossmatch_uses_the_event_duration():
    # a long event whose middle is 0.15 d from the predicted transit still overlaps it
    ev = pd.DataFrame(dict(tic=[1, 1], t_mid=[2020.15, 2020.15], duration_h=[4.8, 0.5]))
    assert crossmatch(ev, _rows(), _rows().iloc[:0])["xm_status"].tolist() == ["toi_transit", "star_has_toi"]


def test_new_since_only_our_stars():
    old = _rows()
    new = pd.concat([_rows(), _rows(name=["100.02"]), _rows(tic=[9], name=["900.01"])], ignore_index=True)
    assert new_since(old, new, [1, 2])["name"].tolist() == ["100.02"]


def test_load_ephemerides_reads_exofop_columns(tmp_path):
    p = tmp_path / "ctoi.csv"
    pd.DataFrame({"TIC ID": [5, "bad"], "CTOI": [5.01, 6.01], "User Disposition": ["PC", "PC"],
                  "Transit Epoch (BJD)": [2459000.0, 1.0], "Transit Epoch (BJD) err": [0.01, 0.01],
                  "Period (days)": [0.0, 3.0], "Period (days) Error": [np.nan, 0.1], "Duration (hrs)": [2.4, 1.0],
                  "Depth ppm": [500, 400], "CTOI lastmod": ["2026-12-01", "2026-12-01"],
                  "Promoted to TOI": [np.nan, np.nan]}).to_csv(p, index=False)
    d = load_ephemerides(p, "ctoi")
    assert len(d) == 1 and d["tic"].iloc[0] == 5 and d["name"].iloc[0] == "5.01"
    assert np.isclose(d["epoch_btjd"].iloc[0], 2000.0) and np.isclose(d["duration_days"].iloc[0], 0.1)


def test_similar_shape_and_status_for_a_drifted_ephemeris():
    row = _rows().iloc[0]                                  # 1000 ppm, 2.4 h
    assert similar_shape(0.0015, 3.0, row) and not similar_shape(0.0030, 3.0, row)
    assert not similar_shape(0.0015, 6.0, row) and not similar_shape(np.nan, 3.0, row)
    # same star, wrong time: a look-alike dip is the known object, a 10x deeper one is something else
    ev = pd.DataFrame(dict(tic=[1, 1], t_mid=[2023.0, 2023.0], duration_h=[2.4, 2.4], depth=[0.0011, 0.011]))
    x = crossmatch(ev, _rows(), _rows().iloc[:0])
    assert x["xm_status"].tolist() == ["toi_similar", "star_has_toi"]
    assert x["xm_match"].tolist() == ["TOI 100.01", ""] and np.isnan(x["xm_offset_h"]).all()


def test_planet_of_a_neighbouring_star_is_recognised():
    # AI-assisted (Claude), 15 Dec: search 2's "new" dip that was a confirmed planet 17 arcseconds away
    from transit_hunter.exofop import NEARBY_FLAG, add_nearby_flag
    toi = pd.DataFrame([dict(tic=20, name="277.01", kind="toi", disposition="CP", epoch_btjd=100.0, epoch_err=0.001,
                             period=4.0, period_err=1e-5, duration_days=0.1, depth_ppm=6000.0),
                        dict(tic=30, name="9.01", kind="toi", disposition="PC", epoch_btjd=100.0, epoch_err=0.001,
                             period=4.0, period_err=0.1, duration_days=0.1, depth_ppm=6000.0)])
    near = pd.DataFrame(dict(tic=[10, 11, 12], neighbour=[20, 20, 30], dist_arcsec=[17.0, 60.0, 5.0]))
    ev = pd.DataFrame(dict(tic=[10, 11, 12, 13], t_mid=[500.02, 502.0, 500.0, 500.0], duration_h=2.0,
                           flags=["", "", "", "v_shaped"], passed=[True, True, True, False]))
    out = add_nearby_flag(ev, near, [toi])
    assert list(out["flags"]) == [NEARBY_FLAG, "", "", "v_shaped"]   # 11: wrong time; 12: ephemeris too uncertain
    assert out["nk_name"].iloc[0] == "TOI 277.01" and abs(out["nk_offset_h"].iloc[0] - 0.48) < 0.01
    assert list(out["passed"]) == [False, True, True, False]


# AI-assisted (Claude), 21 Dec 2026: community entries whose length is in days although the column says hours
def test_durations_in_days_only_flags_impossible_lengths():
    # 10 d around the Sun: a central transit lasts about 4 h. 0.17 "hours" = 4.1 h if it is days
    got = durations_in_days([0.17, 4.0, 1.0, 0.001, np.nan, 0.17, 0.17], [10, 10, 10, 10, 10, np.nan, 10],
                            [4.438] * 6 + [np.nan], [1.0] * 6 + [np.nan])
    assert got.tolist() == [True, False, False, False, False, False, True]
    # a grazing 2 h transit of a 300 d planet of a large star is short, but 2 days would be absurd
    assert not durations_in_days([2.0], [300.68], [4.2146], [1.70964])[0]


def test_ctoi_table_length_in_days_is_repaired(tmp_path):
    from transit_hunter.exofop import _CTOI_COLS
    base = {c: np.nan for c in _CTOI_COLS}
    rows = [dict(base, **{"TIC ID": i, "CTOI": f"{i}.01", "Transit Epoch (BJD)": 2459000.0, "Period (days)": 10.0, "Depth ppm": 1000,
                          "Duration (hrs)": d, "Stellar log(g) (cm/s^2)": 4.438, "Stellar Radius (R_Sun)": 1.0})
            for i, d in ((1, 0.17), (2, 4.08))]
    pd.DataFrame(rows).to_csv(tmp_path / "c.csv", index=False)
    got = load_ephemerides(tmp_path / "c.csv", "ctoi")
    assert np.allclose(got["duration_days"], 0.17)
    ev = pd.DataFrame(dict(tic=[1], t_mid=[2005.0], duration_h=[4.0], depth=[0.0012]))    # half an orbit off, same shape
    assert crossmatch(ev, got.iloc[:0], got)["xm_status"].tolist() == ["ctoi_similar"]


def test_recheck_script_lists_only_changed_dips():
    s54 = load_script("54_recheck_exofop.py")
    old = pd.DataFrame(dict(tic=[1, 2], t_mid=[1.0, 2.0], xm_status=["star_has_ctoi", "not_on_exofop"]))
    new = old.assign(xm_status=["ctoi_transit", "not_on_exofop"], xm_match=["CTOI 1.01", ""], xm_offset_h=[-3.0, np.nan])
    got = s54.changes(old, new)
    assert got["tic"].tolist() == [1] and got["was"].tolist() == ["star_has_ctoi"] and got["now"].tolist() == ["ctoi_transit"]
