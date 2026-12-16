# AI-assisted (Claude): tests for the known single-transit benchmark. 16 Dec 2026.
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from transit_hunter.config import PipelineConfig
from transit_hunter.known_transits import (expected_snr, quiet_windows, recall_table, sector_start, select_tois,
                                           transit_sectors, transit_window)

CFG = replace(PipelineConfig(), max_nan_frac=0.25)
TOI = dict(toi=1.01, tic=5, disposition="PC", epoch_btjd=1330.0, period=np.nan, duration_days=0.3, depth_ppm=2000.0)


def test_sector_start_reads_the_file_name():
    s, t = sector_start("curl -o tess2018206045859-s0001-0000000278660115-0120-s_lc.fits")
    assert s == 1 and t == pytest.approx(1324.71, abs=0.01)      # 25 July 2018, 04:59 UTC
    with pytest.raises(ValueError):
        sector_start("#!/bin/sh")


def test_select_tois_keeps_single_and_long_only():
    rows = [TOI, {**TOI, "toi": 2, "period": 40.0}, {**TOI, "toi": 3, "period": 5.0}, {**TOI, "toi": 4, "disposition": "FP"},
            {**TOI, "toi": 5, "tic": 9}, {**TOI, "toi": 6, "depth_ppm": np.nan}, {**TOI, "toi": 7, "period": 0.0}]
    t = select_tois(pd.DataFrame(rows), exclude_tics={9})
    assert dict(zip(t["toi"], t["group"])) == {1.01: "single", 2: "long", 7: "single"}


def test_transit_sectors():
    starts = {1: 1000.0, 2: 1027.4, 3: 1054.8, 4: 1082.2}
    assert transit_sectors(1030.0, np.nan, starts) == [(2, 1030.0)]
    assert transit_sectors(1030.0, 30.0, starts) == [(2, 1030.0), (1, 1000.0), (3, 1060.0), (4, 1090.0)]


def test_windows_around_a_known_transit():
    n = 3800
    time = 1330.0 - 10 + np.arange(n) * CFG.cadence_days
    flux = np.ones(n)
    s = transit_window(time, flux, 1330.0, 0.3, CFG)
    mid = time[s + CFG.pad + CFG.window // 2]
    assert abs(mid - 1330.0) <= CFG.stride * CFG.cadence_days / 2 + 0.01
    gap = flux.copy()
    gap[np.abs(time - 1330.0) < 0.1] = np.nan
    assert transit_window(time, gap, 1330.0, 0.3, CFG) is None            # two thirds of the transit is missing
    assert transit_window(time, flux, time[0] + 0.5, 0.3, CFG) is None    # before the first searched point
    for q in quiet_windows(time, flux, pd.DataFrame([TOI]), CFG):
        assert not (time[q] <= 1330.0 <= time[q + CFG.context - 1])
    assert s not in quiet_windows(time, flux, pd.DataFrame([TOI]), CFG)


def test_expected_snr():
    assert expected_snr(0.002, 25 * CFG.cadence_days, 0.001) == pytest.approx(10.0)
    assert expected_snr(0.002, 25 * CFG.cadence_days, 0.001, n_present=4) == pytest.approx(4.0)


def test_recall_table_separates_good_from_useless():
    rng = np.random.default_rng(0)
    good = np.r_[np.full(50, 10.0), rng.normal(size=500)][None]
    bad = rng.normal(size=550)[None]
    pos, neg = np.arange(50), np.arange(50, 550)
    stars = np.arange(550) % 100
    r = recall_table({"good": good, "bad": bad}, pos, neg, stars[pos], stars[neg], n_boot=200)
    assert r["good"]["recall"] == 1.0 and r["bad"]["recall"] < 0.1
    assert r["bad"]["diff_lo"] > 0.8 and r["good"]["diff"] == 0
