# AI-assisted (Claude), 15 Dec: the "many stars dip at once" check.
import numpy as np
import pandas as pd

from transit_hunter.bursts import BURST_FLAG, add_burst_flag, burst_table


def _events():
    rng = np.random.default_rng(0)
    t = np.concatenate([rng.uniform(0, 25, 300), np.full(40, 12.0)])   # 300 unrelated dips + 40 stars at day 12
    ev = pd.DataFrame(dict(tic=np.arange(340), sector=99, t_start=t, t_end=t + 0.2, t_mid=t + 0.1, score=0.6))
    return ev


def test_burst_is_flagged_and_lonely_dips_are_not():
    ev = _events()
    pick = ev.iloc[[0, 1, 2, 320]].assign(flags=["", "v_shaped", "", "v_shaped"], passed=[True, False, True, False])
    pick.loc[pick.index[0], ["t_start", "t_mid", "t_end"]] = [3.0, 3.1, 3.2]
    out = add_burst_flag(pick, ev)
    assert list(out["flags"]) == ["", "v_shaped", "", f"v_shaped;{BURST_FLAG}"]
    assert out["sim_stars"].iloc[3] >= 39 and out["sim_ratio"].iloc[3] > 4
    assert list(out["passed"]) == [True, False, True, False]
    again = add_burst_flag(out, ev)
    assert list(again["flags"]) == list(out["flags"])      # running it twice adds nothing


def test_own_star_other_sectors_known_planets_and_weak_events_do_not_count():
    ev = pd.DataFrame(dict(tic=[1, 1, 2, 3, 4], sector=[99, 99, 100, 99, 99], t_start=1.0, t_end=1.2, t_mid=1.1,
                           score=[0.99, 0.9, 0.9, 0.9, 0.2], known_toi=[False, False, False, True, False]))
    assert burst_table(ev.iloc[[0]], ev)["sim_stars"].tolist() == [0]
