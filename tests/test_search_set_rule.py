# AI-assisted (Claude): tests for scripts/65_search_set_rule.py. 25 Dec 2026.
import json

import pytest

from conftest import load_script

rule = load_script("65_search_set_rule.py")


def make(folder, fold, seed, recall=0.91, flipped=0.02):
    folder.mkdir(parents=True)
    (folder / "metrics.json").write_text(json.dumps({"test": {"recall_at_1pct_fpr_findable": recall}, "inverted_windows_false_positive_rate": flipped}))
    (folder / "config.json").write_text(json.dumps({"crossfit_fold": fold, "seed": seed}))
    (folder / "model.pt").write_bytes(b"x")
    return folder


def full_set(root, **kw):
    return [make(root / f"n_f{f}_s{s}", f, s, **kw) for f in range(5) for s in range(3)]


@pytest.mark.parametrize("recall,flipped,answer", [(0.906, 0.03, "new"), (0.9059, 0.01, "old"), (0.93, 0.0301, "old")])
def test_both_parts_of_the_rule_count(tmp_path, recall, flipped, answer):
    assert rule.decide(rule.read_set(full_set(tmp_path, recall=recall, flipped=flipped))) == answer


def test_no_decision_and_no_copy_before_all_15_exist(tmp_path):
    folders = full_set(tmp_path / "new", recall=0.99)
    (folders[-1] / "model.pt").unlink()          # cut off: not a finished network
    assert rule.decide(rule.read_set(folders)) == "no decision"
    with pytest.raises(SystemExit, match="nothing copied"):
        rule.main(["--new", str(tmp_path / "new" / "*"), "--old", str(tmp_path / "none*"), "--copy-to", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_the_same_network_twice_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="twice"):
        rule.read_set([make(tmp_path / "a", 0, 0), make(tmp_path / "b", 0, 0)])


def test_copy_after_a_pass(tmp_path):
    full_set(tmp_path / "new")
    rule.main(["--new", str(tmp_path / "new" / "*"), "--old", str(tmp_path / "none*"), "--copy-to", str(tmp_path / "out")])
    assert len(list((tmp_path / "out").glob("*/model.pt"))) == 15
