# AI-assisted (Claude): offline tests for safe .npz writing (interrupted downloads must not be skipped forever).
import numpy as np

from transit_hunter.download import is_valid_npz, save_npz_atomic


def test_save_npz_atomic_and_valid(tmp_path):
    p = tmp_path / "TIC1_S099_SPOC.npz"
    save_npz_atomic(p, time=np.arange(5.0), flux=np.ones(5))
    assert is_valid_npz(p) and not list(tmp_path.glob("*.tmp*"))


def test_truncated_npz_is_invalid(tmp_path):
    p = tmp_path / "TIC1_S099_SPOC.npz"
    save_npz_atomic(p, time=np.arange(5.0), flux=np.ones(5))
    p.write_bytes(p.read_bytes()[:20])
    assert not is_valid_npz(p)
    assert not is_valid_npz(tmp_path / "missing.npz")


def test_parse_curl_script_maps_tic_sector_to_url():
    from transit_hunter.download import parse_curl_script
    text = ("#!/bin/sh\n"
            "curl -C - -L -o tess2026005125623-s0099-0000000000860419-0300-s_lc.fits "
            "https://mast.stsci.edu/api/v0.1/Download/file/?uri=mast:TESS/product/"
            "tess2026005125623-s0099-0000000000860419-0300-s_lc.fits\n"
            "curl -C - -L -o tess2026005125623-s0099-0000000000000042-0300-s_lc.fits "
            "https://mast.stsci.edu/api/v0.1/Download/file/?uri=mast:TESS/product/"
            "tess2026005125623-s0099-0000000000000042-0300-s_lc.fits\n")
    m = parse_curl_script(text)
    assert set(m) == {(860419, 99), (42, 99)}
    assert m[(42, 99)].endswith("tess2026005125623-s0099-0000000000000042-0300-s_lc.fits")
    assert m[(42, 99)].startswith("https://mast.stsci.edu/")


def test_star_light_curves_reads_the_main_folder_and_single_sectors(tmp_path):   # AI-assisted (Claude), 16 Dec
    from transit_hunter.download import star_light_curves
    for d, name in (("lc", "TIC1_S100"), ("lc_s089", "TIC1_S089"), ("lc_s089", "TIC12_S089"), ("lc_s100", "TIC1_S100"), ("lc_older", "TIC1_S089")):
        (tmp_path / d).mkdir(exist_ok=True)
        (tmp_path / d / f"{name}_SPOC.npz").write_bytes(b"")
    got = star_light_curves(1, tmp_path / "lc")
    assert list(got) == [89, 100] and got[89].parent.name == "lc_s089" and got[100].parent.name == "lc"
