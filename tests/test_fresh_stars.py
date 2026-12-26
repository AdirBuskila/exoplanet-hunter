# AI-assisted (Claude), 26 Dec: the one-time check on stars that were never used before (scripts/66_fresh_stars.py).
import numpy as np
import pandas as pd

from conftest import load_script
from transit_hunter.targets import FLAG_COLUMNS

fresh = load_script("66_fresh_stars.py", "fresh_stars")


def table(tics, flagged=()):
    d = pd.DataFrame({"tic": tics, "radius": 0.3, "mass": 0.3})
    for c in FLAG_COLUMNS:
        d[c] = False
    d.loc[d["tic"].isin(flagged), FLAG_COLUMNS[0]] = True
    return d


def test_only_clean_stars_that_were_never_used_one_light_curve_each():
    tables = {25: table([1, 2, 3, 4, 5]), 26: table([2, 3, 6], flagged=[3])}
    pick = fresh.choose(tables, main_tics={5}, n=100)
    assert sorted(pick["tic"]) == [1, 2, 4, 6]         # 3 is flagged in one sector, 5 is in the main list
    assert pick["tic"].is_unique
    assert fresh.choose(tables, {5}, n=100).equals(pick)   # same draw every time
    assert len(fresh.choose(tables, {5}, n=2)) == 2


def test_the_sectors_of_the_next_search_are_not_touched():
    assert not set(range(31, 37)) & set(fresh.SECTORS)
    assert not set(range(99, 109)) & set(fresh.SECTORS)


def test_recall_by_snr_uses_each_networks_own_threshold():
    y = np.r_[np.zeros(1000, bool), np.ones(4, bool)]
    snr = np.r_[np.zeros(1000), 5, 5, 30, 30]
    a = np.r_[np.linspace(0, 1, 1000), 0.5, 2, 2, 2]
    r = fresh.recall_by_snr(np.stack([a, a * 100 - 7]), y, snr)   # the second network only has another scale
    assert r[1] == 0.5 and r[-1] == 1.0
