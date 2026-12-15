# AI-assisted (Claude): tests of the known-variable-star (VSX) check; no network.
import numpy as np
import pandas as pd
import pytest

from transit_hunter import vsx
from transit_hunter.candidates import add_tiers, add_vsx

HEAD = "#\n#   VizieR Astronomical Server vizier.cfa.harvard.edu\n#INFO\tx\n\n"
TABLE = HEAD + ("Name\tType\tPeriod\tRAJ2000\tDEJ2000\n \t \td\tdeg\tdeg\n----\t----\t----\t----\t----\n"
                "V1 Xxx  \tEA+BY  \t 2.500\t 10.00000\t+20.00000\nV2 Xxx\tROT\t      \t10.00500\t+20.00000\n")


def test_kind_separates_eclipsing_young_and_planet_hosts():
    for t in ("E", "EA", "EB:", "EW/KW", "EA/RS", "BY|EA", "ESD", "ED"):
        assert vsx.kind(t) == "eclipsing", t
    for t in ("YSO", "TTS", "INSB", "UXOR", "DIP"):
        assert vsx.kind(t) == "young", t
    for t in ("EP", "ROT", "BY", "UV", "ELL", "L", "", np.nan, "EXTRA"):
        assert vsx.kind(t) == "other", t


def test_parse_tsv_and_error_pages():
    df = vsx.parse_tsv(TABLE)
    assert df["Name"].tolist() == ["V1 Xxx", "V2 Xxx"] and df["Period"].iloc[0] == 2.5 and np.isnan(df["Period"].iloc[1])
    assert len(vsx.parse_tsv(HEAD)) == 0                      # a real answer without matches
    with pytest.raises(ValueError):
        vsx.parse_tsv("<html>This page is currently unavailable.</html>")


def test_separation_wraps_at_zero_ra():
    assert vsx.separation_arcsec([359.9999], [0.0], 0.0001, 0.0)[0] == pytest.approx(0.72, abs=1e-6)


def test_lookup_caches_answers_but_not_failures(tmp_path):
    calls = []

    def ask(ra, dec, radius):
        calls.append(ra)
        if ra == 3.0:
            raise ConnectionError("down")
        return vsx.parse_tsv(TABLE) if ra == 10.0 else vsx.parse_tsv(HEAD)

    kw = dict(cache=tmp_path / "v.csv", positions=lambda t: {1: (10.0, 20.0), 2: (50.0, 0.0), 3: (3.0, 0.0)}, ask=ask,
              pause_s=0, log=lambda m: None)
    got = vsx.lookup([1, 2, 3], **kw)
    assert set(got["tic"]) == {1, 2}
    v = vsx.star_verdicts(got).set_index("tic")
    assert v.loc[1, "vsx_own_kind"] == "eclipsing" and v.loc[2, "vsx_own_kind"] == "none"
    vsx.lookup([1, 2, 3], **kw)
    assert calls == [10.0, 50.0, 3.0, 3.0]                    # only the failed star is asked again


def test_neighbour_is_a_caution_and_own_eclipse_rejects():
    entries = pd.DataFrame([dict(tic=1, vsx_name="a", vsx_type="EA", vsx_period=2.0, dist_arcsec=0.4),
                            dict(tic=2, vsx_name="b", vsx_type="EW", vsx_period=0.3, dist_arcsec=30.0),
                            dict(tic=3, vsx_name="c", vsx_type="YSO", vsx_period=np.nan, dist_arcsec=0.1)])
    ev = pd.DataFrame(dict(tic=[1, 2, 3, 4], flags=["", "", "", ""], passed=True, nb_n_possible=0))
    t = add_tiers(add_vsx(ev, vsx.star_verdicts(entries))).sort_values("tic").reset_index(drop=True)   # add_tiers sorts
    assert t["tier"].tolist() == ["failed_vetting", "candidate", "candidate", "candidate"]
    assert t["flags"].tolist() == ["vsx_eclipsing", "", "", ""] and t["passed"].tolist() == [False, True, True, True]
    assert "vsx_eb_nearby" in t["cautions"][1] and "vsx_young" in t["cautions"][2] and "vsx" not in str(t["cautions"][3])
