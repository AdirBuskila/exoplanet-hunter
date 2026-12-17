# AI-assisted (Claude): tests of the known-planet check of the yield estimate, 17 Dec 2026.
import numpy as np
import pandas as pd
import pytest
from conftest import load_script


def test_count_distribution_and_range():
    s = load_script("49_known_planet_yield.py")
    assert s.count_distribution([0.5, 0.5]) == pytest.approx([0.25, 0.5, 0.25])
    d = s.count_distribution([0.1, 0.7, 0.3])
    assert d.sum() == pytest.approx(1) and (d * np.arange(4)).sum() == pytest.approx(1.1)
    assert s.central_range([1.0, 1.0, 0.0]) == (2, 2)
    assert s.central_range([0.5, 0.5]) == (0, 2)


def test_chance_uses_length_and_strength():
    s, y = load_script("49_known_planet_yield.py"), load_script("33_expected_yield.py")
    rep = pd.DataFrame(dict(snr=[8.0, 8.0, 8.0, 8.0], duration=np.array([1.5, 1.5, 4, 4]) / 24))
    table = s.chance_table(y, rep, np.array([True, False, True, True]))
    got = s.chance(y, table, [8, 8, 8], np.array([1.5, 4, 0.5]) / 24)
    assert got.tolist() == [0.5, 1.0, 0.0]                         # the last one is shorter than one hour


def test_per_planet_and_report_show_counts_only():
    s = load_script("49_known_planet_yield.py")
    tr = pd.DataFrame(dict(search="99-108", toi=[987654.01, 987654.01, 5.01], tic=123456789, p=[0.5, 0.5, 0.2], recovered=[False, True, False],
                           snr=[8.0, 9.0, 3.0], duration_days=0.1))
    pl = s.per_planet(tr)
    assert pl.set_index("toi").loc[987654.01, "p"] == pytest.approx(0.75)
    text = s.report(pl, "2026-12-17")
    assert "| 1-2 | **all** | 2 | 0.9 | 0-2 | 1 |" in text
    assert "987654" not in text and "123456789" not in text


def test_short_transits_get_no_chance_in_the_second_table():
    s = load_script("49_known_planet_yield.py")
    tr = pd.DataFrame(dict(search="99-108", toi=[1.01, 2.01], tic=[1, 2], p=[0.4, 0.6], recovered=[False, True], snr=[8.0, 9.0],
                           duration_days=np.array([1.2, 3.0]) / 24))
    assert "| 1-2 | 0.6 | 0-1 | 1 |" in s.without_short(tr)
    assert "| 1-1.5 h | 1 | 0.4 | 0 |" in s.length_table(tr)
