# AI-assisted (Claude): tests for the joined candidate table (tiers and cautions), 14 Dec 2026.
import numpy as np
import pandas as pd

from conftest import load_script
from transit_hunter.candidates import TIERS, add_tiers, cautions_of, star_table, summary, tier_of


def _ev(**kw):
    base = dict(tic=1, sector=99, score=0.95, flags="", passed=True, xm_status="not_on_exofop", known_toi=False,
                is_eb=False, known_object=False, deep_dip=False, near_gap=False, nb_n_possible=0.0)
    base.update(kw)
    return base


def test_tier_order_first_rule_wins():
    assert tier_of(_ev()) == "candidate"
    assert tier_of(_ev(xm_status="star_has_toi")) == "candidate_on_known_star"
    assert tier_of(_ev(known_object=True)) == "candidate_on_known_star"
    assert tier_of(_ev(flags="v_shaped", passed=False, known_object=True)) == "failed_vetting"
    assert tier_of(_ev(is_eb=True, flags="v_shaped")) == "eclipsing_binary"
    for s in ("toi_transit", "ctoi_transit", "toi_similar", "ctoi_similar"):
        assert tier_of(_ev(xm_status=s, is_eb=True, flags="v_shaped")) == "known"
    assert tier_of(_ev(known_toi=True)) == "known"


def test_unvetted_event_is_never_a_candidate():
    e = _ev()
    del e["flags"], e["passed"]
    assert tier_of(e) == "failed_vetting"
    assert tier_of(_ev(flags=np.nan, passed=False)) == "failed_vetting"
    assert tier_of(_ev(flags=np.nan, passed=True)) == "candidate"   # an empty flags cell read back from CSV


def test_cautions():
    assert cautions_of(_ev()) == []
    assert cautions_of(_ev(near_gap=True, nb_n_possible=2.0, deep_dip=True)) == ["near_gap", "blend_possible",
                                                                              "deep_dip_star"]
    assert cautions_of(_ev(nb_n_possible=np.nan)) == ["blend_unknown"]


def test_add_tiers_sorts_candidates_first_and_tables_count():
    df = pd.DataFrame([_ev(tic=1, score=0.99, is_eb=True), _ev(tic=2, score=0.91), _ev(tic=2, score=0.97),
                       _ev(tic=3, score=0.95, flags="flux_step"), _ev(tic=4, score=0.93, xm_status="toi_transit"),
                       _ev(tic=2, score=0.92, flags="asymmetric")])
    t = add_tiers(df)
    assert list(t["tier"]) == ["candidate", "candidate", "failed_vetting", "failed_vetting", "eclipsing_binary",
                               "known"]
    assert list(t["score"][:2]) == [0.97, 0.91]
    s = summary(t).set_index("tier")
    assert list(s.index) == TIERS
    assert s.loc["candidate", "events"] == 2 and s.loc["candidate", "stars"] == 1
    assert s["events"].sum() == len(df)
    st = star_table(t).set_index("tic")
    assert st.loc[2, "best_tier"] == "candidate" and st.loc[2, "n_events"] == 3
    assert st.loc[2, "n_candidate_events"] == 2 and st.loc[2, "max_candidate_score"] == 0.97
    assert st.loc[1, "best_tier"] == "eclipsing_binary" and np.isnan(st.loc[1, "max_candidate_score"])
    assert st.index[0] == 2   # stars with candidates come first


def test_report_has_counts_but_no_star_ids():
    mod = load_script("15_candidate_table.py")
    df = pd.DataFrame([_ev(tic=987654321, score=0.97), _ev(tic=123456789, score=0.95, flags="flux_step;v_shaped"),
                       _ev(tic=555555555, score=0.93, near_gap=True, nb_n_possible=1.0)])
    md = mod.report(add_tiers(df), "2026-12-14", 0.9, "search_x", n_lc=100, n_flipped=7)
    assert "| candidate | 2 | 2 |" in md and "flux_step" in md and "near_gap" in md
    assert "0.070" in md   # flipped events per light curve
    for tic in df["tic"]:
        assert str(tic) not in md


def test_noise_table_compares_flipped_survivors_with_candidates():
    mod = load_script("15_candidate_table.py")
    real = add_tiers(pd.DataFrame([_ev(tic=1, group="clean"), _ev(tic=2, group="clean"),
                                   _ev(tic=3, group="all15", flags="v_shaped")]))
    flipped = pd.DataFrame(dict(tic=[5, 6, 7, 8], group=["clean", "clean", "clean", "all15"],
                                passed=[True, False, False, False], flags=["", "flux_step", "flux_step", "v_shaped"]))
    n = mod.noise_table(real, flipped).set_index("stars")
    assert n.loc["clean", "real candidates"] == 2 and n.loc["clean", "flipped passing the checks"] == 1
    assert n.loc["clean", "pass rate"] == "33.3%" and n.loc["clean", "noise / real"] == "0.50"
    assert n.loc["all15", "noise / real"] == "-" and n.loc["all", "flipped events"] == 4
    md = mod.report(real, "2026-12-14", 0.9, "search_x", flipped=flipped)
    assert "Noise after vetting" in md and "| flux_step | 2 |" in md
    # with the dip/bump table: a row for clean light curves that have no strong bump either
    real["bump_snr"], flipped["bump_snr"] = [8.0, 20.0, 9.0], [9.0, 30.0, 12.0, 9.0]
    n = mod.noise_table(real, flipped).set_index("stars")
    assert n.loc["clean, no strong bump", "real candidates"] == 1
    assert n.loc["clean, no strong bump", "flipped events"] == 2 and n.loc["clean", "flipped events"] == 3


def test_dip_bump_scores_are_symmetric():
    # AI-assisted (Claude), 14 Dec: the box score of a bump must equal the dip score of the flipped light curve
    from transit_hunter.config import PipelineConfig
    mod = load_script("16_dip_bump_symmetry.py")
    cfg = PipelineConfig(max_nan_frac=0.25)
    rng = np.random.default_rng(3)
    n = int(20 / cfg.cadence_days)
    f = 1 + rng.normal(0, 1e-3, n)
    w = int(round(4 / 24 / cfg.cadence_days))
    f[n // 3:n // 3 + w] -= 5e-3                     # a 4-hour dip
    dip, dip_h, bump, _ = mod.dip_and_bump(f, cfg)
    assert dip > 10 and bump < 6 and 2 <= dip_h <= 8
    d2, _, b2, b2_h = mod.dip_and_bump(2 - f, cfg)   # upside down: the same numbers, swapped
    assert np.isclose(d2, bump, rtol=1e-2) and np.isclose(b2, dip, rtol=1e-2) and b2_h == dip_h   # detrend divides: ~0.1%
    assert np.isnan(mod.dip_and_bump(f[:20], cfg)[0])
    df = pd.DataFrame(dict(dip_snr=[8, 12, 30, 5], bump_snr=[16, 11, 9, 26]))
    t = mod.count_table(df).set_index("box SNR >=")
    assert t.loc[7, "light curves with such a dip"] == 3 and t.loc[15, "with such a bump"] == 2
    assert t.loc[25, "bumps / dips"] == "1.00"


def test_centroid_off_target_fails_and_unmeasured_is_a_caution():
    """AI-assisted (Claude), 14 Dec: the pixel test joins the table through add_centroid."""
    import pandas as pd
    from transit_hunter.candidates import add_centroid, add_tiers
    ev = pd.DataFrame(dict(tic=[1, 2, 3, 4], sector=99, score=[0.99, 0.98, 0.97, 0.96], flags=["", "", "", "v_shape"],
                           passed=[True, True, True, False], nb_n_possible=0))
    cen = pd.DataFrame(dict(cen_status=["on_target", "off_target", "weak"], cen_offset_pix=[0.1, 2.0, float("nan")]),
                       index=[0, 1, 2])                    # row 3 failed before, so it was never tested
    out = add_centroid(ev, cen)
    assert out["flags"].tolist() == ["", "centroid_off_target", "", "v_shape"]
    assert out["passed"].tolist() == [True, False, True, False]
    t = add_tiers(out).set_index("tic")
    assert t.loc[1, "tier"] == "candidate" and t.loc[1, "cautions"] == ""
    assert t.loc[2, "tier"] == "failed_vetting"
    assert t.loc[3, "tier"] == "candidate" and t.loc[3, "cautions"] == "centroid_unmeasured"
    assert t.loc[4, "tier"] == "failed_vetting" and t.loc[4, "cautions"] == ""
    assert add_centroid(out, cen)["flags"].tolist() == out["flags"].tolist()      # running it twice adds nothing
    cen["cen_other_spot_pix"] = [4.0, float("nan"), float("nan")]
    t = add_tiers(add_centroid(ev, cen)).set_index("tic")
    assert t.loc[1, "tier"] == "candidate" and t.loc[1, "cautions"] == "centroid_other_source"


def test_source_star_verdict_reaches_every_dip_of_its_group():   # AI-assisted (Claude), 15 Dec
    import pandas as pd
    from transit_hunter.candidates import SOURCE_FLAG, add_source, add_tiers
    ev = pd.DataFrame(dict(tic=[1, 1, 2, 3], t_start=[10.0, 30.00001, 10.0, 5.0], flags=["", "", "", ""],
                           passed=[True] * 4, nb_n_possible=[0] * 4))
    src = pd.DataFrame(dict(tic=[1, 2], t_starts=["10.00000;30.00001", "10.00000"],
                            src_status=["other", "target_or_other"], src_eb_possible=[False, True]))
    out = add_tiers(add_source(ev, src)).set_index(["tic", "t_start"])
    assert (out.loc[1, "flags"] == SOURCE_FLAG).all() and (out.loc[1, "tier"] == "failed_vetting").all()
    assert out.loc[(2, 10.0), "tier"] == "candidate"
    assert out.loc[(2, 10.0), "cautions"] == "source_ambiguous;gaia_eb_possible"
    assert out.loc[(3, 5.0), "tier"] == "candidate" and out.loc[(3, 5.0), "cautions"] == ""    # not measured


def test_dipper_star_fails_all_its_events():   # AI-assisted (Claude), 15 Dec
    from transit_hunter.candidates import DIPPER_FLAG, add_dipper, add_tiers
    ev = pd.DataFrame(dict(tic=[1, 1, 2, 3], score=[.99, .98, .97, .96], flags=["", "v_shape", "", ""],
                           passed=[True, False, True, True]))
    stars = pd.DataFrame(dict(tic=[1, 2], n_sectors=[4, 5], n_dipper=[2, 0], max_amp=[.4, .01], max_asym=[1., .1]))
    out = add_tiers(add_dipper(add_dipper(ev, stars), stars)).set_index(["tic", "score"])   # twice: no double flag
    assert out.loc[(1, .99), "flags"] == DIPPER_FLAG and out.loc[(1, .98), "flags"] == "v_shape;" + DIPPER_FLAG
    assert out.loc[(1, .99), "tier"] == "failed_vetting" and not out.loc[(1, .99), "passed"]
    assert out.loc[(2, .97), "tier"] == "candidate"
    assert out.loc[(3, .96), "tier"] == "candidate" and pd.isna(out.loc[(3, .96), "dip_n_sectors"])   # not looked at
