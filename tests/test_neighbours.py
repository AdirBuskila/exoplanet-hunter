# AI-assisted (Claude): tests for the nearby-star (blend) check, 14 Dec 2026.
import numpy as np
import pandas as pd

from transit_hunter.neighbours import blend_sources, blend_table, clean_cone, flux_ratio


def test_flux_ratio_five_magnitudes_is_a_hundred():
    assert np.isclose(flux_ratio(15.0, 10.0), 0.01)
    assert np.isclose(flux_ratio(10.0, 10.0), 1.0)


def test_blend_sources_rules_out_faint_neighbours():
    # a 1% dip; a neighbour 5 mag fainter (1% of the flux) would have to vanish completely -> exactly possible
    # at the D <= 1 limit; 6 mag fainter (0.4%) would need D = 2.5 -> impossible
    nb = pd.DataFrame(dict(tmag=[15.0, 16.0], dist_arcsec=[20.0, 20.0]))
    r = blend_sources(0.01, 10.0, nb)
    assert r["n_neighbours"] == 2 and r["n_possible"] == 1
    assert np.isclose(r["best_needed_depth"], 1.0) and np.isclose(r["best_dtmag"], 5.0)
    assert blend_sources(0.01, 10.0, nb, max_eclipse_depth=0.5)["n_possible"] == 0


def test_blend_sources_distance_cut_and_bad_input():
    nb = pd.DataFrame(dict(tmag=[10.0], dist_arcsec=[100.0]))
    assert blend_sources(0.01, 10.0, nb, max_dist_arcsec=63.0)["n_neighbours"] == 0
    assert blend_sources(np.nan, 10.0, nb)["n_possible"] == 0
    assert np.isnan(blend_sources(0.01, 10.0, nb.iloc[:0])["best_needed_depth"])


def test_clean_cone_drops_target_and_artifacts():
    cone = pd.DataFrame(dict(ID=[5, 6, 7, 8], Tmag=[12.0, 14.0, 13.0, 15.0], dstArcSec=[0.0, 10.0, 12.0, 30.0],
                             disposition=[None, "ARTIFACT", None, "duplicate"], contratio=[0.05, np.nan, np.nan, np.nan]))
    rows = clean_cone(cone, 5)
    assert rows["neighbour"].tolist() == [7]
    assert rows["target_tmag"].iloc[0] == 12.0 and rows["contratio"].iloc[0] == 0.05


def test_blend_table_aligns_with_events_and_handles_missing_stars():
    nbs = pd.DataFrame(dict(tic=[1, 1, 2], neighbour=[10, 11, -1], tmag=[13.0, 18.0, np.nan],
                            dist_arcsec=[15.0, 30.0, np.nan], target_tmag=[12.0, 12.0, 11.0], contratio=[0.1, 0.1, 0.0]))
    ev = pd.DataFrame(dict(tic=[1, 2, 3], local_depth=[0.02, 0.02, 0.02]), index=[7, 8, 9])
    t = blend_table(ev, nbs)
    assert t.index.tolist() == [7, 8, 9]
    assert t.loc[7, "n_neighbours"] == 2 and t.loc[7, "n_possible"] == 1   # 13 mag: f = 0.40 -> D = 0.05
    assert t.loc[8, "n_neighbours"] == 0 and t.loc[8, "n_possible"] == 0   # star without neighbours
    assert np.isnan(t.loc[9, "n_possible"])                                # not fetched
