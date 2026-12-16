# AI-assisted (Claude): pairs of matching weak dips, 16 Dec 2026.
import pandas as pd

from conftest import load_script
from transit_hunter.pairs import matching_pairs, passing_pairs, star_counts


def ev(*rows):
    return pd.DataFrame([dict(zip(("tic", "t_mid", "depth", "duration_h", "score"), r)) for r in rows])


def test_only_matching_dips_of_one_star_pair_up():
    e = ev((1, 60.0, 0.0100, 3.0, 0.80), (1, 10.0, 0.0110, 3.3, 0.75),   # match, given in the wrong order
           (2, 10.0, 0.0100, 3.0, 0.80), (2, 60.0, 0.0200, 3.0, 0.80),   # depths differ
           (3, 10.0, 0.0100, 3.0, 0.80), (3, 60.0, 0.0100, 6.0, 0.80),   # lengths differ
           (4, 10.0, 0.0100, 3.0, 0.80), (4, 10.4, 0.0100, 3.0, 0.80),   # the same dip cut in two
           (5, 10.0, 0.0100, 3.0, 0.80))
    p = matching_pairs(e)
    assert p[["tic", "a", "b"]].values.tolist() == [[1, 1, 0]]
    assert p["gap_d"][0] == 50 and p["min_score"][0] == 0.75


def test_variable_stars_are_skipped():
    assert matching_pairs(ev(*[(1, 10.0 * k, 0.01, 3.0, 0.8) for k in range(5)])).empty


def test_both_dips_must_pass_and_new_means_below_the_cut():
    e = ev((1, 0.0, 0.01, 3.0, 0.8), (1, 50.0, 0.01, 3.0, 0.98), (2, 0.0, 0.01, 3.0, 0.8), (2, 50.0, 0.01, 3.0, 0.9),
           (3, 0.0, 0.01, 3.0, 0.8), (3, 50.0, 0.01, 3.0, 0.9))
    p = matching_pairs(e)
    p["max_score"] = [0.98, 0.9, 0.9]
    ok = passing_pairs(p, pd.Series([True, True, True, True, True, False]))
    assert ok["tic"].tolist() == [1, 2]
    assert star_counts(ok, 0.96) == dict(stars=2, new=1) and star_counts(ok.iloc[:0], 0.96) == dict(stars=0, new=0)


def test_rule():
    mod = load_script("35_weak_pairs.py")
    assert mod.worth_a_look(4, 2) and mod.worth_a_look(1, 0) and not mod.worth_a_look(3, 2) and not mod.worth_a_look(0, 0)
