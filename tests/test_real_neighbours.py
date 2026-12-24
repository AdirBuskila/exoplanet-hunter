# AI-assisted (Claude): tests of scripts/64_real_neighbours.py (24 Dec 2026). All numbers are made up.
import numpy as np
import pandas as pd
from conftest import load_script

s = load_script("64_real_neighbours.py")


def _toi(**kw):
    row = dict(toi=1.01, tic=1, disposition="PC", tmag=12.0, epoch_btjd=1500.0, period=2.0, duration_days=2 / 24, depth_ppm=6000.0)
    return row | kw


def test_select_keeps_only_lone_short_period_objects_of_stars_we_did_not_train_on():
    t = pd.DataFrame([_toi(), _toi(tic=2, disposition="FP"), _toi(tic=3, period=9.0), _toi(tic=4), _toi(tic=5, toi=5.01), _toi(tic=5, toi=5.02),
                      _toi(tic=6, depth_ppm=90000.0), _toi(tic=7, duration_days=1 / 24)])
    assert list(s.select(t, [4])["tic"]) == [1]


def test_choose_takes_a_transit_and_its_direct_neighbour_only_where_there_is_data():
    time = np.arange(0, 20, 1 / 144)
    times, seen = [1.0 + 2.5 * k for k in range(8)], np.ones(len(time), bool)
    for k in range(20):
        a, b = s.choose(time, seen, times, 0.1, 1 / 144, np.random.default_rng(k))
        assert a in times and b in times and abs(abs(a - b) - 2.5) < 1e-6
    seen[(time > 2)] = False                                                # one covered transit left: no pair
    assert s.choose(time, seen, times, 0.1, 1 / 144, np.random.default_rng(0)) is None


def test_report_applies_each_groups_own_cut_and_the_rule():
    n = 40
    d = pd.DataFrame(dict(tic=range(n), why="used", snr=12.0, depth_ratio=1.0, one_flipped=0, two_flipped=0, one_alone=0.97, two_alone=0.955,
                          one_pair=0.955, two_pair=0.955, one_all=0.2, two_all=0.2))
    d.loc[n] = {"tic": n, "why": "strength outside the range"}
    text = s.report(d, "2000-01-01")
    assert "| with its nearest neighbour | 0.00 | 1.00 | +1.00 (+1.00 to +1.00) |" in text
    assert "WORKS" in text and "Left out: 1 strength outside the range" in text
    assert "NOT shown" in s.report(d.assign(two_pair=0.1), "2000-01-01")
