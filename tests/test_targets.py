# AI-assisted (Claude): offline tests for the M-dwarf target list, flags and dip screen.
import numpy as np
import pandas as pd

from transit_hunter.targets import add_flags, parse_target_list, select_mdwarfs


def test_parse_target_list_skips_comments(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("# Sector 99\n# comment\nTICID,Camera,CCD,Tmag,RA,Dec\n123,1,1,10.0,0,0\n456,2,3,11.0,1,1\n")
    df = parse_target_list(p, 99)
    assert df["tic"].tolist() == [123, 456] and (df["sector"] == 99).all()


def test_select_mdwarfs_cut_and_nans():
    df = pd.DataFrame(dict(tic=[1, 2, 3, 4, 5, 6],
                           teff=[3500, 3900, 4000, np.nan, 3400, 3300],
                           logg=[4.9, 4.6, 4.8, 4.9, np.nan, 3.5],
                           radius=[0.3, 0.7, 0.4, 0.3, 0.5, 1.5], mass=[0.3] * 6, tmag=[10] * 6))
    assert select_mdwarfs(df)["tic"].tolist() == [1, 2, 5]   # 3 too hot, 4 no Teff, 6 a giant


def test_add_flags():
    df = pd.DataFrame(dict(tic=[1, 2, 3, 4], sector=[99] * 4))
    out = add_flags(df, {1}, {2}, {3}, {3})
    assert out["is_toi"].tolist() == [True, False, False, False]
    assert out["is_ctoi"].tolist() == [False, True, False, False]
    assert out["is_known_planet"].tolist() == [False, False, True, False]
    assert out["is_eb"].tolist() == [False, False, True, False]
    assert not out["has_deep_dip"].any()


def test_clean_paths_drops_any_flag(tmp_path):
    from transit_hunter.targets import clean_paths
    t = pd.DataFrame(dict(tic=[1, 2, 3], sector=[99, 99, 100], is_toi=[False, True, False],
                          is_ctoi=False, is_known_planet=False, is_eb=False, has_deep_dip=[False, False, True]))
    paths = [tmp_path / "TIC1_S099_SPOC.npz", tmp_path / "TIC2_S099_SPOC.npz", tmp_path / "TIC3_S100_SPOC.npz"]
    assert clean_paths(paths, t) == paths[:1]


def test_parse_eb_page_reads_tic_ids():
    from transit_hunter.targets import parse_eb_page
    html = ('<tr><td><a href="/static/tic/91961">\n  0000091961 </a></td><td>11, 38</td><td>0.175</td></tr>'
            '<tr><td> 0001003831 </td><td>8, 34</td></tr><p>Page 1 of 46</p>')
    assert parse_eb_page(html) == {91961, 1003831}


def test_select_mdwarfs_drops_white_dwarfs_and_bad_radii():
    df = pd.DataFrame(dict(tic=[1, 2, 3], teff=[3500, 3800, 3600], logg=[8.0, 4.9, np.nan],
                           radius=[0.013, 0.3, 0.05], mass=[0.6, 0.3, 0.1], tmag=[10] * 3))
    assert select_mdwarfs(df)["tic"].tolist() == [2]


def test_carry_over_dip_flags_when_rebuilding():
    from transit_hunter.targets import carry_over_dip_flags
    new = pd.DataFrame(dict(tic=[1, 2, 3], sector=[99, 99, 100], has_deep_dip=False))
    old = pd.DataFrame(dict(tic=[1, 2], sector=[99, 99], has_deep_dip=[True, False]))
    assert carry_over_dip_flags(new, old)["has_deep_dip"].tolist() == [True, False, False]
