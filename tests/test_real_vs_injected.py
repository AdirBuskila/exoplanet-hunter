# AI-assisted (Claude): tests of the comparison of real and artificial transits, 23 Dec 2026.
import numpy as np
import pandas as pd
import pytest
from conftest import load_script


def test_best_scores_takes_the_highest_touching_event():
    s = load_script("58_real_vs_injected.py")
    ev = pd.DataFrame(dict(lc_id=[1, 1, 1, 2], t_start=[9.9, 10.05, 20, 10], t_end=[10.0, 10.2, 20.1, 10.1], score=[0.5, 0.8, 0.99, 0.9]))
    assert s.best_scores([1, 1, 3], [10.0, 15.0, 10.0], [0.1, 0.1, 0.1], ev).tolist() == [0.8, 0.0, 0.0]


def test_rank_uses_only_twins_and_counts_ties_half():
    s = load_script("58_real_vs_injected.py")
    twins = pd.DataFrame(dict(snr=[10.0] * 40 + [100.0] * 40, dur=0.1, score=[0.0] * 20 + [0.98] * 20 + [1.0] * 40))
    real = pd.DataFrame(dict(snr=[10.0, 10.0, 1000.0], dur=0.1, score=[0.0, 0.99, 0.5]))
    got = s.compare(real, twins, 0.97)
    assert got["rank"].tolist()[:2] == [0.25, 1.0] and np.isnan(got["rank"][2])
    assert got["chance"][0] == pytest.approx(0.5) and got["found"].tolist() == [False, True, False]


def test_like_transits_rank_near_half_and_report_has_no_star_numbers():
    s = load_script("58_real_vs_injected.py")
    rng = np.random.default_rng(1)
    twins = pd.DataFrame(dict(snr=10.0, dur=0.1, score=rng.random(3000)))
    real = pd.DataFrame(dict(search="99-108", toi=np.arange(300) + 987654.01, tic=np.arange(300) + 123456789, snr=10.0, dur=0.1, score=rng.random(300)))
    d = s.compare(real, twins, 0.9)
    lo, hi = s.star_range(d, "rank")
    assert lo < 0.5 < hi and hi - lo < 0.1
    text = s.report(d, "2026-12-23", 0)
    assert "| 99-108 | 300 | 300 |" in text and "987654" not in text and "123456" not in text
