# AI-assisted (Claude): test of joining separately fetched sectors (scripts/34_new_sector.py); no network.
import pandas as pd
import pytest

from conftest import load_script
from transit_hunter.dataset import FOLD_CSV_NAME


def test_merge_joins_complete_sectors_only(tmp_path):
    mod = load_script("34_new_sector.py", "new_sector_under_test")

    def dirs(s):
        return tmp_path / f"catalogs_s{s:03d}", tmp_path / "processed" / f"lc_s{s:03d}"
    for s, tics in ((98, [1, 2]), (97, [2])):
        cat, lcs = dirs(s)
        cat.mkdir(parents=True)
        lcs.mkdir(parents=True)
        pd.DataFrame(dict(tic=tics, sector=s)).to_csv(cat / "mdwarf_targets.csv", index=False)
        for f in (FOLD_CSV_NAME, "exofop_toi.csv"):
            (cat / f).write_text("x\n")
        for t in tics:
            (lcs / f"TIC{t}_S{s:03d}_SPOC.npz").write_bytes(b"data")
    (dirs(98)[0] / "complete.txt").write_text("2")
    with pytest.raises(SystemExit):
        mod.merge([98, 97], "older", dirs)
    (dirs(97)[0] / "complete.txt").write_text("1")
    t = mod.merge([98, 97], "older", dirs)
    assert len(t) == 3 and t["tic"].nunique() == 2
    assert len(list((tmp_path / "processed" / "lc_older").glob("*.npz"))) == 3
    assert (tmp_path / "catalogs_older" / FOLD_CSV_NAME).exists()


def test_known_lists_use_the_newest_copy_and_survive_a_dead_server(tmp_path, monkeypatch):
    mod = load_script("34_new_sector.py", "new_sector_lists_under_test")

    def dead():
        raise RuntimeError("503")
    monkeypatch.setattr(mod, "fetch_ctoi_tics", dead)
    monkeypatch.setattr(mod, "fetch_eb_tics", dead)
    monkeypatch.setattr(mod, "fetch_known_planet_tics", lambda: {7, 8})
    pd.DataFrame({"TIC ID": [1]}).to_csv(tmp_path / "exofop_ctoi_2026-12-14.csv", index=False)
    pd.DataFrame({"TIC ID": [2, 3]}).to_csv(tmp_path / "exofop_ctoi_2026-12-15.csv", index=False)
    pd.DataFrame({"tic": [5]}).to_csv(tmp_path / "eb_tics_2026-12-15.csv", index=False)
    assert mod.known_lists(tmp_path) == ({2, 3}, {7, 8}, {5})
    monkeypatch.setattr(mod, "fetch_known_planet_tics", dead)   # second time: from the copy just written
    assert mod.known_lists(tmp_path)[1] == {7, 8}
