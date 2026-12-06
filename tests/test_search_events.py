# AI-assisted (Claude): tests for turning stitched search scores into events (merge/drop rules, flags, duos).
import numpy as np
import pandas as pd

from transit_hunter.config import PipelineConfig
from transit_hunter.dataset import load_binned
from transit_hunter.preprocess import detrend, robust_sigma
from transit_hunter.search import EventRules, add_flags, extract_events, find_runs, flag_duos, window_starts

CFG = PipelineConfig()
RULES = EventRules()


def runs_of(prob):
    return find_runs(np.asarray(prob, float), CFG, RULES)


def test_merge_and_drop():
    p = np.zeros(200)
    p[10:15] = 0.9          # 5 steps = 50 min
    p[20:24] = 0.9          # after a 5-step (50 min) gap -> merged
    p[100:102] = 0.9        # 20 min -> dropped
    p[150:153] = 0.9        # 30 min -> kept
    assert runs_of(p) == [(10, 24), (150, 153)]


def test_gap_of_one_hour_not_merged():
    p = np.zeros(100)
    p[10:15] = 0.9
    p[21:26] = 0.9          # gap of exactly 6 steps = 60 min
    assert runs_of(p) == [(10, 15), (21, 26)]


def test_threshold_is_strict_and_nan_is_no():
    p = np.full(50, 0.5)
    p[5:10] = np.nan
    assert runs_of(p) == []


def lc_with_dip(make_lc_file, depth=0.01):
    time, flux = load_binned(make_lc_file(3, depth=depth), CFG)
    rel = detrend(flux, round(CFG.detrend_window_days / CFG.cadence_days))
    return time, flux, rel, robust_sigma(rel)


def windows_for(time, flux, prob_mean):
    st = window_starts(flux, CFG)
    return pd.DataFrame(dict(start=st, t_start=time[st + CFG.pad], prob_mean=prob_mean, prob_std=0.01,
                             rp=0.1, b=0.3, dur=4 / 24, t0=0.5))


def test_event_from_injected_box(make_lc_file):
    time, flux, rel, sig = lc_with_dip(make_lc_file)
    centre = time[0] - 0.5 * CFG.cadence_days + 6.5
    step = np.where(np.abs(time - centre) < 2 / 24, 0.9, 0.01)
    ev = extract_events(time, rel, sig, step, windows_for(time, flux, 0.95), CFG, RULES)
    assert len(ev) == 1
    e = ev.iloc[0]
    assert abs(e["t_mid"] - centre) < 0.05
    assert abs(e["duration_h"] - 4.0) < 1.0
    assert abs(e["depth"] - 0.01) / 0.01 < 0.2
    assert e["snr"] > 20
    assert e["score"] == 0.95 and bool(e["whole_window"])
    assert e["peak_step_prob"] == 0.9


def test_low_score_dropped(make_lc_file):
    time, flux, rel, sig = lc_with_dip(make_lc_file)
    centre = time[0] - 0.5 * CFG.cadence_days + 6.5
    step = np.where(np.abs(time - centre) < 2 / 24, 0.9, 0.01)
    assert len(extract_events(time, rel, sig, step, windows_for(time, flux, 0.05), CFG, RULES)) == 0


def test_flags(make_lc_file):
    time, flux, rel, sig = lc_with_dip(make_lc_file)
    centre = time[0] - 0.5 * CFG.cadence_days + 6.5
    step = np.where(np.abs(time - centre) < 2 / 24, 0.9, 0.01)
    ev = extract_events(time, rel, sig, step, windows_for(time, flux, 0.95), CFG, RULES)
    toi = pd.DataFrame(dict(epoch_btjd=[centre], period=[np.nan], duration_days=[4 / 24]))
    row = pd.Series(dict(is_eb=True, deep_dip=False, known_object=True))
    f = add_flags(ev, 3, 99, time, flux, row, toi, 3).iloc[0]
    assert f["known_toi"] and f["is_eb"] and not f["deep_dip"] and f["n_models"] == 3 and f["tic"] == 3
    assert f["known_object"]
    assert not f["near_gap"]
    gappy = flux.copy()
    gappy[np.abs(time - (centre + 0.45)) < 1.0 / 24 * 3] = np.nan     # a 6-h gap 0.3 d after the event's end
    f2 = add_flags(ev, 3, 99, time, gappy, row, toi.iloc[:0], 3).iloc[0]
    assert f2["near_gap"] and not f2["known_toi"]


def test_duo_across_sectors():
    ev = pd.DataFrame(dict(tic=[1, 1, 2, 2, 3], sector=[100, 104, 100, 101, 100],
                           depth=[0.010, 0.015, 0.01, 0.03, 0.02], duration_h=[4.0, 4.6, 3.0, 3.0, 5.0]))
    d = flag_duos(ev)
    assert d["duo"].tolist() == [True, True, False, False, False]
