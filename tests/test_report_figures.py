# AI-assisted (Claude): the report figures show the same numbers as the reports, and nothing private. 21 Dec 2026.
import json
import re

import numpy as np
import pytest

from conftest import REPO, load_script
from transit_hunter import demo


@pytest.fixture(scope="module")
def mod():
    return load_script("53_report_figures.py")


@pytest.fixture(scope="module")
def data(mod):
    if not mod.DATA_FILE.exists():
        pytest.skip("results/ is not shipped here (e.g. the Kaggle health check)")
    return json.loads(mod.DATA_FILE.read_text(encoding="utf-8"))


def test_means_match_the_tables_of_the_notebook(data):
    rows = {(p, r["label"]): r for p in data["trainings"] for r in data["trainings"][p]}
    mean = lambda *k: round(float(np.mean(rows[k]["recall"])), 3)
    abl = demo.ABLATIONS.set_index("removed")["findable_recall_at_1pct"]
    for label, removed in (("Chosen network", "nothing (chosen detector)"), ("No transformer", "transformer"), ("No redraw loss", "redraw-the-dip loss"),
                           ("No transformer, same size", "transformer (network widened to the same size)"),
                           ("No flares, spots, reversal", "synthetic flares, spots, time reversal")):
        assert mean("plain", label) == pytest.approx(abl[removed], abs=0.0011), label
    final = demo.EQUAL_TERMS[demo.EQUAL_TERMS["flipped_noise_in_training"]]["findable_recall_at_1pct"].tolist()
    assert [mean("final", k) for k in ("TransitUNet", "AstroNet", "AstroNet, He weights", "AstroNet, batch norm")] == pytest.approx(final, abs=0.0011)
    for k, col in (("ours", "transit_unet"), ("astronet", "astronet_best")):
        assert np.mean(data["recovery"][k], axis=0) == pytest.approx(demo.RECOVERY_BY_SNR[col].to_numpy(), abs=0.0011)


def test_parsers_agree_with_the_saved_file(mod, data):
    for (_, f), a in zip(mod.SEARCHES, data["alarms"]):
        assert mod.strong_alarms((REPO / "results" / f).read_text(encoding="utf-8")) == (a["upside_down"], a["real"])
    for (label, f, _), y in zip(mod.YIELDS, data["yield"]):
        assert mod.one_or_two((REPO / "results" / f"expected_yield_{f}.md").read_text(encoding="utf-8")) == (y["expected"], y["known"] - mod.KNOWN_LATER.get(label, 0))
    assert mod.flipped_rates((REPO / "results" / "model_results_2026-11-29.md").read_text(encoding="utf-8")) == data["flipped_windows"]


def test_parser_refuses_a_report_with_missing_rows(mod):
    with pytest.raises(ValueError):
        mod.strong_alarms("| clean | 0.900 | 314 | 14437 | 0.022 |")


def test_equal_dots_are_kept_apart(mod):
    s = mod.side_by_side([90.0, 91.0, 90.0, 90.05])
    assert s[1] == 0 and len(set(np.round(s[[0, 2, 3]], 6))) == 3 and abs(s.sum()) < 1e-9


def test_every_figure_draws_and_is_saved(mod, data):
    import matplotlib.pyplot as plt
    for name, draw in mod.FIGURES.items():
        f = draw(data)
        assert f.axes and (mod.OUT / f"{name}.png").exists(), "run scripts/53_report_figures.py"
        plt.close(f)


def test_no_star_names(data):
    assert not re.search(r"TIC|TOI|\"tic\"", json.dumps(data))


def test_notebook_pictures_exist():
    text = (REPO / "scripts" / "19_build_notebook.py")
    if not text.exists():
        pytest.skip("scripts/ is not shipped here")
    src = text.read_text(encoding="utf-8")
    for name in re.findall(r'docs/img/results/(\w+)\.png', src) + re.findall(r'"(upside_down|planet_size|expected_vs_found)"', src):
        assert (REPO / "docs" / "img" / "results" / f"{name}.png").exists()


def test_chance_of_so_few_gives_the_published_numbers():
    m = load_script("53_report_figures.py")
    for expected, found, luck, both in ((20.7, 10, 0.007, 0.016), (19.1, 8, 0.004, 0.009)):      # results/sectors_73_78, AUTO_DECISIONS 21 Dec
        a, b = m.chance_of_so_few(expected, found)
        assert round(a, 3) == luck and round(b, 3) == both
    assert m.chance_of_so_few(10, 10)[0] > 0.5
