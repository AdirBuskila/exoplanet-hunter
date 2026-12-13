# AI-assisted (Claude), 13 Dec: a saved config.json (with fold_sha256) must load back.
import pytest

from transit_hunter.train import TrainConfig


def test_saved_config_with_fold_record_loads():
    tc = TrainConfig.from_dict({"crossfit_fold": 0, "fold_sha256": "abc"})
    assert tc.crossfit_fold == 0


def test_unknown_setting_still_refused():
    with pytest.raises(ValueError):
        TrainConfig.from_dict({"not_a_setting": 1})
