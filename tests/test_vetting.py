# AI-assisted (Claude): tests for the first vetting checks (8 Dec 2026).
import numpy as np
import pandas as pd
import pytest

from transit_hunter.inject import A_RS_EARTH, TransitParams, transit_model
from transit_hunter.vetting import (VetThresholds, depth_consistency, duo_depth_flags, fit_trapezoid, flags_for,
                                    implied_radius_earth, local_detrend, min_period_from_duration, trapezoid,
                                    vet_event)

CAD = 10 / 1440   # 10-minute cadence, days


def lc(seed=0, noise=5e-4, days=20.0):
    rng = np.random.default_rng(seed)
    t = 1000.0 + np.arange(0, days, CAD)
    f = 1.0 + 0.002 * np.sin(2 * np.pi * (t - 1000) / 7.0) + rng.normal(0, noise, t.size)   # slow spot trend
    return t, f


def planet(t, t0=1010.0, rp=0.1, period=100.0, rho=10.0, b=0.3):
    p = TransitParams(t0=t0, rp=rp, a_rs=A_RS_EARTH * period ** (2 / 3) * rho ** (1 / 3), b=b, period=period,
                      u1=0.4, u2=0.2)
    return transit_model(t, p)


def event_span(model, t):
    idx = np.flatnonzero(model < 1 - 1e-6)
    return t[idx[0]], t[idx[-1]]


def test_min_period_earth_sun():
    # Earth crossing the Sun: ~13 h central transit -> ~1 year
    assert min_period_from_duration(13.0 / 24, 1.0) == pytest.approx(365, rel=0.05)
    assert np.isnan(min_period_from_duration(0.5, np.nan))
    # a planet with b > 0 has a shorter transit, so the b = 0 period is a lower limit
    t = np.arange(0, 2, 1 / 1440)
    for b in (0.0, 0.6):
        m = planet(t + 999, t0=1000.0, rp=0.05, period=60.0, rho=8.0, b=b)
        t1, t2 = event_span(m, t + 999)
        assert min_period_from_duration(t2 - t1, 8.0, 0.05) <= 60.0 * 1.05


def test_implied_radius():
    assert implied_radius_earth(0.01, 0.5) == pytest.approx(0.1 * 0.5 / 0.009168)
    assert np.isnan(implied_radius_earth(-0.01, 0.5))


def test_trapezoid_shape():
    t = np.linspace(-1, 1, 2001)
    y = trapezoid(t, 0.0, 0.01, 0.4, 0.05)
    assert y.min() == pytest.approx(-0.01) and y[0] == 0 and y[-1] == 0
    fit = fit_trapezoid(t, y, 0.02, 0.35, 0.008)
    assert fit["ok"] and fit["depth"] == pytest.approx(0.01, rel=0.02) and fit["dur"] == pytest.approx(0.4, rel=0.03)
    assert fit["shape"] == pytest.approx(0.25, abs=0.05)


def test_local_detrend_removes_trend():
    t, f = lc(noise=0)
    tt, rel, inside = local_detrend(t, f, 1010.0, 1010.2)
    assert np.abs(rel).max() < 2e-4   # a quadratic follows the slow trend over ~1.3 days


def test_planet_passes():
    t, f = lc(seed=1)
    m = planet(t)
    f = f * m
    t1, t2 = event_span(m, t)
    row = vet_event(t, f, t1, t2, r_star=0.4, m_star=0.4)
    assert row["vet_error"] == ""
    assert row["local_snr"] > 20
    assert row["radius_earth"] == pytest.approx(0.1 * 0.4 / 0.009168, rel=0.2)
    assert row["min_period_d"] < 100 * 1.1          # consistent with the true 100-day orbit
    assert row["fit_shape"] < 0.6
    assert flags_for(row) == []


def test_v_shape_and_too_big():
    t, f = lc(seed=2)
    f = f * (1 + trapezoid(t, 1010.0, 0.3, 0.12, 0.06))   # deep V: a grazing binary
    row = vet_event(t, f, 1009.94, 1010.06, r_star=0.5, m_star=0.5)
    fl = flags_for(row)
    assert "v_shaped" in fl and "too_big_for_planet" in fl


def test_too_long_for_dense_star():
    t, f = lc(seed=3)
    f = f * (1 + trapezoid(t, 1010.0, 0.005, 0.6, 0.05))   # 14 h dip on a dense M dwarf
    row = vet_event(t, f, 1009.7, 1010.3, r_star=0.2, m_star=0.2)
    assert row["min_period_d"] > 3650
    assert "too_long_for_star" in flags_for(row)


def test_flux_step_flagged():
    t, f = lc(seed=4)
    f = f - 0.004 * (t > 1010.0)   # sudden drop that never recovers (instrument systematic)
    row = vet_event(t, f, 1009.95, 1010.15, r_star=0.4, m_star=0.4)
    assert "flux_step" in flags_for(row) or "vanishes_local_detrend" in flags_for(row)
    assert row["step_sigma"] > 3


def test_asymmetric_flagged():
    t, f = lc(seed=5)
    x = (t - 1010.0) / 0.2
    f = f - np.where((x >= 0) & (x <= 1), 0.004 * x, 0.0)   # ramp down then jump back: lopsided
    row = vet_event(t, f, 1010.0, 1010.2, r_star=0.4, m_star=0.4)
    assert "asymmetric" in flags_for(row)


def test_not_vettable():
    t, f = lc()
    row = vet_event(t[:5], f[:5], t[1], t[2])
    assert flags_for(row) == ["not_vettable"]


def test_depth_consistency_and_duos():
    assert depth_consistency(0.01, 0.001, 0.01, 0.001) == 0
    assert depth_consistency(0.01, 0.001, 0.005, 0.001) == pytest.approx(0.005 / np.hypot(0.001, 0.001))
    ev = pd.DataFrame(dict(tic=[1, 1, 2], local_depth=[0.01, 0.004, 0.01], local_depth_err=[0.001, 0.001, 0.001]))
    s = duo_depth_flags(ev)
    assert s.iloc[0] == pytest.approx(s.iloc[1]) and s.iloc[0] > VetThresholds().depth_mismatch_sigma
    assert np.isnan(s.iloc[2])


def test_vet_events_script(tmp_path):
    from transit_hunter.config import PipelineConfig
    from transit_hunter.download import lc_path, save_npz_atomic

    from conftest import load_script   # AI-assisted (Claude), 9 Dec: skips where scripts/ is not shipped
    mod = load_script("11_vet_events.py", "vet_script")

    t = 3000.0 + np.arange(0, 20, 2 / 1440)   # 2-min data, as stored
    rng = np.random.default_rng(0)
    f = 1 + rng.normal(0, 1e-3, t.size)
    f = f * planet(t, t0=3010.0, rp=0.08, period=80.0, rho=10.0, b=0.2)
    save_npz_atomic(lc_path(7, 101, out_dir=tmp_path), time=t, flux=f.astype(np.float32),
                    flux_err=np.full(t.size, 1e-3, np.float32), tic=7, sector=101, exptime=120.0)
    m = planet(t, t0=3010.0, rp=0.08, period=80.0, rho=10.0, b=0.2)
    t1, t2 = event_span(m, t)
    ev = pd.DataFrame(dict(tic=[7, 7, 8], sector=[101, 101, 101], t_start=[t1, 3015.0, 3010.0],
                           t_end=[t2, 3015.1, 3010.1], score=[0.9, 0.2, 0.5]))
    stars = pd.DataFrame(dict(radius=[0.4], mass=[0.4]), index=pd.Index([7], name="tic"))
    out = mod.vet_events(ev, stars, PipelineConfig(max_nan_frac=0.25), tmp_path)
    assert out["passed"].iloc[0], out["flags"].iloc[0]          # the planet passes ...
    assert out["flags"].iloc[1] == "vanishes_local_detrend"    # ... and is not compared with this noise event
    assert np.isnan(out["duo_depth_sigma"].iloc[0])
    assert out["flags"].iloc[2] == "not_vettable"              # no light curve for TIC 8
    # AI-assisted (Claude), 14 Dec: on the flipped light curve the transit is a bump, so nothing is left to pass
    flip = mod.vet_events(ev.iloc[:1], stars, PipelineConfig(max_nan_frac=0.25), tmp_path, flipped=True)
    assert not flip["passed"].iloc[0] and "vanishes_local_detrend" in flip["flags"].iloc[0]


def test_red_noise_beta():
    from transit_hunter.vetting import red_noise_beta
    rng = np.random.default_rng(9)
    t = np.arange(0, 20, CAD)
    white = 1 + rng.normal(0, 1e-3, t.size)
    assert red_noise_beta(t, white, 10.0, 10.2, 12) == pytest.approx(1.0, abs=0.2)
    # add correlated noise on ~3-hour scales: averages over 2 hours scatter much more than white noise says
    red = white + np.convolve(rng.normal(0, 1e-3, t.size), np.ones(18) / np.sqrt(18) * 0.5, mode="same")
    assert red_noise_beta(t, red, 10.0, 10.2, 12) > 1.5


def test_known_objects_planet_passes_eb_is_flagged(tmp_path):
    # AI-assisted (Claude), 9 Dec: the known-object control. A confirmed planet whose old ephemeris is 25 min off
    # must be re-centred and pass; the deepest dip of a catalogued eclipsing binary must be flagged.
    from transit_hunter.config import PipelineConfig
    from transit_hunter.download import lc_path, save_npz_atomic

    from conftest import load_script
    mod = load_script("11_vet_events.py", "vet_script")
    t = 3000.0 + np.arange(0, 20, 2 / 1440)
    rng = np.random.default_rng(1)
    pl = planet(t, t0=3010.0, rp=0.08, period=80.0, rho=10.0, b=0.2)
    eb = 1 - 0.4 * np.clip(1 - np.abs(t - 3012.0) / 0.06, 0, None)      # 40% deep V-shaped eclipse
    for tic, model in ((7, pl), (9, eb)):
        f = (1 + rng.normal(0, 1e-3, t.size)) * model
        save_npz_atomic(lc_path(tic, 101, out_dir=tmp_path), time=t, flux=f.astype(np.float32),
                        flux_err=np.full(t.size, 1e-3, np.float32), tic=tic, sector=101, exptime=120.0)
    t1, t2 = event_span(pl, t)
    targets = pd.DataFrame(dict(tic=[7, 9], sector=[101, 101], radius=[0.4, 0.4], mass=[0.4, 0.4],
                                is_eb=[False, True]))
    toi = pd.DataFrame(dict(tic=[7], toi=[123.01], disposition=["CP"], epoch_btjd=[3010.0 - 25 / 1440 - 80.0 * 3],
                            period=[80.0], duration_days=[t2 - t1], depth_ppm=[6400.0]))
    out = mod.known_objects_test(PipelineConfig(max_nan_frac=0.25), tmp_path, targets, toi)
    p_ev = out[out["group"] == "planet"]
    assert len(p_ev) == 1 and p_ev["passed"].iloc[0], p_ev["flags"].tolist()
    assert abs(p_ev["shift_min"].iloc[0] - 25) < 6                       # re-centred onto the real transit
    e_ev = out[out["group"] == "eb"]
    assert len(e_ev) == 1 and not e_ev["passed"].iloc[0]
    assert "too_big_for_planet" in e_ev["flags"].iloc[0]
    md = mod.known_objects_report(out, "2026-12-09")
    assert "| planet | 1 | 1 | 100% |" in md and "123.01" not in md   # no TOI or TIC numbers in public output


# AI-assisted (Claude), 13 Dec: secondary-dip check
def test_secondary_dip_flags_eclipsing_binary_not_planet():
    from transit_hunter.vetting import secondary_dip

    t, f = lc(seed=3)
    m = planet(t)
    t1, t2 = event_span(m, t)
    # single planet transit: no second dip -> no flag
    row = vet_event(t, f * m, t1, t2, r_star=0.4, m_star=0.4)
    assert row["sec_snr"] < 7
    assert "secondary_dip" not in flags_for(row)
    # same planet seen twice (a duo): second dip of the SAME depth -> significant but consistent, no flag
    m2 = m * planet(t, t0=1016.0)
    row = vet_event(t, f * m2, t1, t2, r_star=0.4, m_star=0.4)
    assert row["sec_snr"] > 7 and abs(row["sec_t"] - 1016.0) < 0.1
    assert row["sec_vs_event_sigma"] < 3
    assert "secondary_dip" not in flags_for(row)
    # eclipsing binary: secondary eclipse 6 days later at a third of the depth -> flagged
    sec = 1 - (1 - planet(t, t0=1016.0)) / 3
    row = vet_event(t, f * m * sec, t1, t2, r_star=0.4, m_star=0.4)
    assert row["sec_snr"] > 7 and abs(row["sec_t"] - 1016.0) < 0.1
    assert "secondary_dip" in flags_for(row)
    # too short a light curve -> NaN, never a flag
    out = secondary_dip(t[:50], f[:50], t[10], t[40])
    assert np.isnan(out["sec_snr"])


# AI-assisted (Claude), 13 Dec: duo period aliases
def test_duo_aliases():
    from transit_hunter.vetting import duo_aliases

    t, f = lc(seed=4, days=27.0)
    m = planet(t, t0=1004.0, period=18.0) * planet(t, t0=1022.0, period=18.0)   # two dips 18 d apart
    t1, t2 = event_span(planet(t, t0=1004.0), t)
    dur = t2 - t1
    depth = float(1 - m.min()) * 0.8
    out = duo_aliases([(t, f * m)], 1004.0, 1022.0, dur, depth, depth / 30)
    # every P = 18/n with n >= 2 predicts an extra dip inside the light curve (e.g. 1013 for n = 2), where the
    # data show none: only P = 18 d (n = 1) survives
    assert out["n_tested"] == 18          # P = 18/n >= 1 day
    assert out["n_allowed"] == 1 and out["n1_allowed"]
    assert out["p_max_allowed"] == pytest.approx(18.0)
    # a real 6-day planet (dips at 1004, 1010, 1016, 1022): P = 6 d survives, P = 9 d (dip at 1013) and
    # P = 3 d (dip at 1007) do not. P = 18 d also survives: missing dips rule periods out, extra dips don't.
    m6 = planet(t, t0=1004.0, period=6.0)
    a, b = event_span(np.where(np.abs(t - 1004.0) < 1, m6, 1.0), t)   # its own, shorter dip
    d6 = float(1 - m6[(t >= a) & (t <= b)].mean())
    out6 = duo_aliases([(t, f * m6)], 1004.0, 1022.0, b - a, d6, d6 / 30)
    assert out6["p_min_allowed"] == pytest.approx(6.0)
    assert out6["n_allowed"] == 2 and out6["n1_allowed"]
    # no data around -> nothing can be ruled out
    out0 = duo_aliases([], 1004.0, 1022.0, dur, depth, depth / 30)
    assert out0["n_allowed"] == out0["n_tested"] == 18
