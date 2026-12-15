# AI-assisted (Claude), 15 Dec: the repeat test on made-up light curves.
import numpy as np

from transit_hunter.repeats import find_repeats, period_grid

CAD = 10 / 1440


def _lcs(period=None, t0=5.0, depth=0.006, dur=0.15, seed=0, starts=(0.0, 60.0)):
    rng = np.random.default_rng(seed)
    out = []
    for a in starts:
        t = a + CAD * np.arange(int(26 / CAD))
        f = 1 + rng.normal(0, 0.003, len(t))
        f[int(12 / CAD):int(13 / CAD)] = np.nan
        ph = np.abs(t - t0) if period is None else np.abs((t - t0 + period / 2) % period - period / 2)
        f[ph < dur / 2] -= depth
        out.append((t, f))
    return out


def test_a_periodic_dip_is_found_with_its_period():
    r = find_repeats(_lcs(period=11.3), 5.0, 0.15, 0.006, n_random=60)
    assert abs(r["rep_period"] - 11.3) < 0.05
    assert r["rep_p"] <= 0.02 and r["rep_n_seen"] >= 3


def test_a_single_dip_does_not_repeat_itself():
    ps = [find_repeats(_lcs(seed=s), 5.0, 0.15, 0.006, n_random=40, seed=s)["rep_p"] for s in range(5)]
    assert np.median(ps) > 0.1


def test_period_grid_is_fine_enough():
    g = period_grid(1.0, 100.0, 0.1, 250.0)
    assert g[0] == 1.0 and abs(g[-1] - 100) < 1e-6
    assert (np.diff(g) * 250 / g[:-1]).max() <= 0.1 * 0.26      # drift over the baseline <= a quarter duration


def test_no_data_is_not_an_error():
    t = CAD * np.arange(500)
    assert find_repeats([(t, np.full(500, np.nan))], 1.0, 0.1, 0.01)["rep_p"] == 1.0
