# AI-assisted (Claude): tests of scripts/62_literature_check.py (24 Dec 2026). All numbers are made up.
import gzip
import io
import tarfile

import pytest
from conftest import load_script

s = load_script("62_literature_check.py")


def test_only_the_newest_keep_and_unclear_dips_count(tmp_path):
    d = tmp_path / "search_x"
    d.mkdir()
    (d / "by_eye_2026-01-02.csv").write_text("tic,sector,verdict,note\n11111,5,keep (periodic),a\n22222,5,rejected,not a keep\n33333,6,Unclear,c\n44444,6,known object,was unclear\n")
    (d / "by_eye_2026-01-02_before_0130.csv").write_text("tic,sector,verdict,note\n22222,5,keep,old\n")
    assert sorted(s.our_stars(tmp_path)["tic"]) == [11111, 33333]
    assert s.our_stars(tmp_path / "nothing").empty


def test_tce_files_are_read_whole_and_filtered(tmp_path):
    head = "#comment, with a comma\ntceid,ticid,sectors,tce_period,tce_time0bt,tce_duration,extra\n"
    (tmp_path / "a_tcestats.csv").write_text(head + "1,11111,s0001,5.0,1330.1,2.0,x\n2,99999,s0001,6.0,1331.1,2.0,x\n")
    (tmp_path / "b_tcestats.csv").write_text(head + "3,11111,s0002,5.1,1360.1,2.0,x\n")
    t, n = s.read_tces(tmp_path, [11111])
    assert n == 2 and list(t["tce_period"]) == [5.0, 5.1]
    (tmp_path / "c_tcestats.csv").write_text("<html>\nerror\n")
    with pytest.raises(ValueError):
        s.read_tces(tmp_path, [11111])


def test_paper_packages_and_star_numbers(tmp_path):
    p = tmp_path / "1.src"
    with tarfile.open(p, "w:gz") as tar:
        for name, body in (("main.tex", b"TIC~11111 and 0000000022222, not 333331 nor 1.44444"), ("fig.pdf", b"55555")):
            info = tarfile.TarInfo(name)
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
    assert s.named_stars(s.package_text(p), [11111, 22222, 33333, 44444, 55555]) == {11111, 22222}
    q = tmp_path / "2.src"
    q.write_bytes(gzip.compress(b"TIC 11111"))
    assert s.named_stars(s.package_text(q), [11111]) == {11111}
    q.write_bytes(b"%PDF-1.7 11111")
    with pytest.raises(ValueError, match="PDF"):
        s.package_text(q)


def test_positions_and_nearest_star_on_the_sky(tmp_path):
    import pandas as pd
    (tmp_path / "all_targets_S001_v1.csv").write_text("# a list\nTICID,Camera,CCD,Tmag,RA,Dec\n11111,1,1,9.0,359.9999,60.0\n22222,1,1,9.0,10.0,-5.0\n")
    (tmp_path / "all_targets_S002_v1.csv").write_text("# a list\nTICID,Camera,CCD,Tmag,RA,Dec\n11111,1,1,9.0,359.9999,60.0\n")
    t = s.positions(tmp_path)
    assert list(t["tic"]) == [11111, 22222]
    d = s.nearest_arcsec(t, pd.DataFrame(dict(ra=[0.0001, 10.0], dec=[60.0, -4.0])))
    assert d == pytest.approx([0.36, 3600.0], rel=1e-3)          # across 0/360 degrees; the RA step shrinks with cos(60)
