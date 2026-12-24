# AI-assisted (Claude): tests of scripts/63_two_transit_training.py (24 Dec 2026). All numbers are made up.
import numpy as np
import pandas as pd
import pytest
from conftest import load_script

s = load_script("63_two_transit_training.py")


def test_cut_is_the_lowest_score_with_few_enough_noise_events():
    assert s.score_cut([0.5, 0.72, 0.9], 100) == 0.73          # 1 event allowed: 0.9 may stay
    assert s.score_cut([], 100) == 0.10
    assert s.score_cut([0.999] * 5, 100) == 1.0


def _write(folder, name, i, scores, planted):
    pd.DataFrame(dict(tic=1, score=scores, n_lc=50)).to_csv(folder / f"flipped_{name}_{i}of2.csv", index=False)
    pd.DataFrame(planted, columns=["tic", "alone", "neighbour"]).to_csv(folder / f"planted_{name}_{i}of2.csv", index=False)


def test_a_group_counts_only_when_all_its_parts_are_there_and_the_rule_is_applied(tmp_path):
    _write(tmp_path, "one", 0, [0.8], [(k, 0.95, 0.2) for k in range(0, 40, 2)])
    assert s.join(tmp_path, "one") is None
    _write(tmp_path, "one", 1, [0.6], [(k, 0.95, 0.2) for k in range(1, 40, 2)])
    for i in (0, 1):
        _write(tmp_path, "two", i, [0.7], [(k, 0.95, 0.95) for k in range(i, 40, 2)])
    groups = {k: s.join(tmp_path, k) for k in ("one", "two")}
    assert groups["one"][0] == 0.61 and len(groups["one"][1]) == 40
    text = s.report(groups, "2000-01-01")
    assert "| two in 10% |" in s.report(groups, "2000-01-01", "two in 10%")
    assert "WORKS" in text and "+1.00 (+1.00 to +1.00)" in text
    assert "NOT shown" in s.report({"one": groups["one"], "two": groups["one"]}, "2000-01-01")
    with pytest.raises(ValueError):
        s.report({"one": groups["one"], "two": (0.5, groups["two"][1].iloc[1:])}, "2000-01-01")
