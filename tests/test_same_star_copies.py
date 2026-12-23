# AI-assisted (Claude): tests of scripts 59 and 60 (copies in the same star; a second dip in the window), 23 Dec 2026.
import numpy as np
import pandas as pd
import pytest
from conftest import load_script

from transit_hunter.inject import inject, true_depth

CAD = 10 / 1440


def test_shape_has_the_asked_depth_and_length():
    s = load_script("59_same_star_copies.py")
    for depth, dur, b in ((0.002, 0.1, 0.0), (0.01, 0.2, 0.7)):
        p = s.shape(depth, dur, b, 0.4, 0.25, CAD)
        assert p.duration == pytest.approx(dur, rel=0.02)
        assert true_depth(np.arange(-dur, dur, CAD), p, CAD) == pytest.approx(depth, rel=0.01)


def test_measured_depth_and_free_steps():
    s = load_script("59_same_star_copies.py")
    t = np.arange(0, 20, CAD)
    rel = np.where(np.abs(t - 10) < 0.05, -0.01, 0.0)
    assert s.measured_depth(t, rel, 10.0, 0.1) == pytest.approx(0.01)
    assert np.isnan(s.measured_depth(t, np.full(len(t), np.nan), 10.0, 0.1))


def test_catalogued_transits_lists_every_one_in_the_data():
    s = load_script("59_same_star_copies.py")
    toi = pd.DataFrame(dict(tic=[1, 1, 2], period=[5.0, np.nan, 1.0], epoch_btjd=[2.0, 3.0, 0.0], duration_days=[0.1, 0.1, 0.1]))
    assert [round(t, 6) for t, _ in s.catalogued_transits(toi, 1, np.arange(10, 25, CAD))] == [12.0, 17.0, 22.0]


def test_compare_ranks_against_own_copies_only():
    s = load_script("59_same_star_copies.py")
    real = pd.DataFrame(dict(search="x", lc_id=[1, 2], toi=[1.01, 2.01], score=[0.5, 0.5], cut=0.9, depth_ppm=1000.0, measured=0.001))
    copies = pd.DataFrame(dict(search="x", lc_id=1, toi=1.01, score=[0.1, 0.5, 0.95, 0.99], measured=0.001, depth=0.001))
    d = s.compare(real, copies)
    assert d["own_rank"][0] == pytest.approx(0.375) and d["own_chance"][0] == 0.5 and np.isnan(d["own_rank"][1])
    assert d["real_depth"].tolist() == [1.0, 1.0]


def test_take_out_removes_the_dip_and_nothing_else():
    s, c = load_script("60_second_dip_in_window.py"), load_script("59_same_star_copies.py")
    rng = np.random.default_rng(0)
    t = np.arange(0, 20, CAD)
    f0 = 1 + rng.normal(0, 1e-3, len(t)) + 0.003 * np.sin(t)
    p = c.shape(0.02, 0.12, 0.2, 0.4, 0.25, CAD)
    p.t0 = 10.0
    f = inject(t, f0, p, CAD)[0]
    out = s.take_out(t, f, [(10.0, 0.12)], 288, np.random.default_rng(1))
    near = np.abs(t - 10) < 0.04
    assert abs(np.mean(out[near] - f0[near])) < 0.001 and np.mean(f[near] - f0[near]) < -0.01
    far = np.abs(t - 10) > 0.1
    assert np.array_equal(out[far], f[far]) and np.isfinite(out).all()


def test_change_is_paired_and_counts_each_star_once():
    s = load_script("60_second_dip_in_window.py")
    d = pd.DataFrame(dict(tic=[1, 1, 2], cut=0.9, a=[0.95, 0.95, 0.95], b=[0.1, 0.1, 0.95]))
    x, y, m, lo, hi = s.change(d, "a", "b")
    assert (x, y, m) == (1.0, 0.5, -0.5) and lo == -1.0 and hi == 0.0


def test_report_names_no_star():
    s = load_script("60_second_dip_in_window.py")
    a = pd.DataFrame(dict(tic=[987654321, 987654322], cut=0.9, alone=0.95, with_0p5=0.9)).rename(columns=dict(with_0p5="with_0.5")).assign(with_1=0.8, with_2=0.7)
    b = pd.DataFrame(dict(tic=[987654321, 987654322], cut=0.9, kept=0.5, taken_out=0.95, near_d=[1.0, 9.0]))
    text = s.report(a, b, "2026-12-23")
    assert "98765432" not in text and "| within 3.5 days | 1 | 1 | 0.00 | 1.00 |" in text
