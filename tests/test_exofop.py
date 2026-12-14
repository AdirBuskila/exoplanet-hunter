# AI-assisted (Claude): tests for the ExoFOP TOI / CTOI cross-match, 14 Dec 2026.
import numpy as np
import pandas as pd

from transit_hunter.exofop import (crossmatch, load_ephemerides, new_since, similar_shape, to_btjd,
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
