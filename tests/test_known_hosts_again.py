# AI-assisted (Claude): tests of script 61 (known planet hosts searched again), 23 Dec 2026.
from pathlib import Path

import pandas as pd
from conftest import load_script


def _ev(rows):
    return pd.DataFrame(rows, columns=["t_start", "t_end", "score"])


def test_touches_uses_one_length_on_each_side():
    s = load_script("61_known_hosts_again.py")
    # transit at day 10, 0.2 d long: replaced 9.9-10.1, forbidden 9.7-10.3 (plus the 0.02 d margin)
    assert s.touches([9.0, 9.6, 10.25, 10.4], [9.6, 9.75, 10.5, 10.6], [(10.0, 0.2)]).tolist() == [False, True, True, False]
    assert not s.touches([1.0], [2.0], []).any()


def test_new_events_leaves_out_weak_seen_and_touching_ones():
    s = load_script("61_known_hosts_again.py")
    ev = _ev([(1.0, 1.1, 0.99), (3.0, 3.1, 0.99), (5.0, 5.1, 0.99), (7.0, 7.1, 0.5), (9.0, 9.1, 0.99)])
    before = _ev([(3.05, 3.2, 0.98), (5.0, 5.1, 0.90)])                      # the first was found before; the second was below the cut, so it counts as new
    assert s.new_events(ev, before, [(9.0, 0.1)], 0.96)["t_start"].tolist() == [1.0, 5.0]


def test_targets_csv_of_each_block():
    s = load_script("61_known_hosts_again.py")
    assert s.targets_csv("99-108", Path("x/lc")).parent.name == "catalogs"
    assert s.targets_csv("25-27", Path("x/lc_s25_27")).parent.name == "catalogs_s25_27"
