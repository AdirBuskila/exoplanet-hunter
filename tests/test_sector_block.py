# AI-assisted (Claude): tests for scripts/57_sector_block.py (one command per block of sectors). 23 Dec 2026.
import pandas as pd
import pytest

from conftest import load_script


def test_cut_is_the_lowest_score_that_keeps_the_noise_rule():
    m = load_script("57_sector_block.py")
    # 200 light curves: at most 2 upside-down events may remain
    assert m.block_cut([0.95, 0.93, 0.91, 0.70, 0.60], 200) == 0.92
    assert m.block_cut([0.95, 0.93], 200) == 0.50            # already quiet: the grid's lowest score
    assert m.block_cut([], 200) == 0.50
    assert m.block_cut([0.92, 0.95, 0.99], 200) == 0.93      # an event exactly at the score counts as above it


def test_no_cut_when_the_noise_never_stops():
    m = load_script("57_sector_block.py")
    with pytest.raises(SystemExit):
        m.block_cut([0.999] * 10, 200)


def test_waits_until_every_sector_is_complete(tmp_path):
    m = load_script("57_sector_block.py")
    for s in (28, 29):
        (tmp_path / f"catalogs_s{s:03d}").mkdir()
    (tmp_path / "catalogs_s028" / "complete.txt").write_text("x")
    naps = []

    def nap(seconds):
        naps.append(seconds)
        if len(naps) == 2:
            (tmp_path / "catalogs_s029" / "complete.txt").write_text("x")
    m.wait_for([28, 29], every_s=1, folder=tmp_path, sleep=nap)
    assert len(naps) == 2


def test_a_failed_step_stops_the_chain():
    m = load_script("57_sector_block.py")

    class Done:
        def __init__(self, code):
            self.code = code

        def wait(self):
            return self.code
    m.finish("search", Done(0), Done(0))
    with pytest.raises(SystemExit):
        m.finish("search", Done(0), Done(1), Done(0))


def test_only_dips_that_passed_every_check_are_drawn():
    m = load_script("57_sector_block.py")
    t = pd.DataFrame(dict(tic=[1, 2, 3, 4], score=[0.97, 0.99, 0.98, 0.99], tier=["candidate", "known", "candidate", "blend"]))
    assert list(m.for_the_eye(t)["tic"]) == [3, 1]
