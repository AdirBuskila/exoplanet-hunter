# AI-assisted (Claude), 15 Dec: input and output of the TRICERATOPS step (the tool itself is not needed here).
import numpy as np
import pandas as pd
import pytest
from conftest import load_script

from transit_hunter.fpp import aperture_offsets, prepare_dip, shortest_period, verdict


def _lc(t0=12.0, dur=0.2, depth=0.01, sigma=0.001, seed=0):
    t = np.arange(0, 25, 10 / 1440)
    f = 1 + 0.01 * np.sin(t / 4) + np.random.default_rng(seed).normal(0, sigma, t.size)
    f[np.abs(t - t0) <= dur / 2] -= depth
    return t, f


def test_prepare_dip_is_flat_centred_and_keeps_the_depth():
    t, f = _lc()
    d = prepare_dip(t, f, 11.9, 12.1)
    assert abs(d["depth"] - 0.01) < 0.001 and 0.0008 < d["err"] < 0.003
    assert np.abs(d["t"]).max() <= 0.4 + 1e-9                        # dip + 1.5 durations on each side
    assert abs(np.median(d["flux"][np.abs(d["t"]) > 0.12]) - 1) < 0.0005
    assert prepare_dip(t, f, 11.9, 12.1, t0=99.0)["t0"] == pytest.approx(12.0)   # a fit that ran away is ignored


def test_shortest_period_uses_the_data_on_both_sides():
    t = np.arange(0, 25, 10 / 1440)
    assert shortest_period(t, 10.0, 0.2) == pytest.approx(15.0, abs=0.2)      # 15 days of data after, 10 before
    gap = t[(t < 14) | (t > 16)]                                              # nothing known 4-6 days after ...
    assert shortest_period(gap, 10.0, 0.2) == pytest.approx(15.0, abs=0.2)    # ... but 4-6 days before is covered
    assert shortest_period(gap[gap > 9], 10.0, 0.2) == pytest.approx(4.0, abs=0.2)


def test_aperture_offsets_are_column_row_from_the_star():
    ap = np.zeros((5, 5), bool)
    ap[3, 1] = True                                                           # row 3, column 1
    assert aperture_offsets(ap, (2.2, 2.0)) == pytest.approx(np.array([[-1.2, 1.0]]))


def test_verdict_classes():
    assert verdict(0.01, 0.0001) == "validated_like"
    assert verdict(0.2, 0.0) == "likely_planet"
    assert verdict(0.7, 0.68) == "neighbour"
    assert verdict(0.95, 0.0) == "false_positive"
    assert verdict(0.2, 0.05) == "unclear"
    assert verdict(np.nan, 0.0) == "failed"


def test_summary_and_known_sample():
    s = load_script("28_triceratops.py", "tri")
    run = dict(fpp=0.3, nfpp=0.2, degenerate=False, probs={"TP": 0.7, "neighbour:5:NTP": 0.2, "EB": 0.1})
    out = s.summarise(dict(n_stars_possible=2, fluxratio=0.5, runs=[run, dict(run, fpp=1.0, degenerate=True)]))
    assert out["fpp"] == 0.3 and out["best_other"] == "neighbour:5:NTP" and out["verdict"] == "neighbour"
    assert s.summarise(dict(runs=[dict(run, degenerate=True)]))["verdict"] == "failed"
    df = pd.DataFrame(dict(tic=[1, 1, 2, 3, 4], group=["planet", "planet", "eb", "eb", "candidate"],
                           local_snr=[30.0, 10.0, 12.0, 99.0, 11.0], passed=True))
    k = s.known_sample(df)
    assert sorted(zip(k.tic, k.local_snr)) == [(1, 10.0), (2, 12.0)]
