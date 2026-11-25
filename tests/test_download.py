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
