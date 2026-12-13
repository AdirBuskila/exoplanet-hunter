# AI-assisted (Claude): tests for the cross-fit folds (whole-sector search, design 2026-12-05).
import json
from collections import Counter

import pytest

from transit_hunter.dataset import (FOLD_CSV_NAME, crossfit_folds, crossfit_splits, read_folds, tic_of,
                                    write_folds)


def test_folds_partition_stars():
    tics = list(range(1000, 1103))   # 103 stars
    folds = crossfit_folds(tics)
    assert set(folds) == set(tics)
    sizes = Counter(folds.values())
    assert set(sizes) == {0, 1, 2, 3, 4}
    assert set(sizes.values()) <= {20, 21}
    assert crossfit_folds(tics) == folds   # fixed seed


def test_crossfit_splits_hold_out_fold(lc_files):
    folds = crossfit_folds(range(1, 9), n_folds=4)
    for k in range(4):
        s = crossfit_splits(lc_files, folds, k)
        tics = {name: {tic_of(p) for p in s[name]} for name in ("train", "val", "test")}
        assert tics["test"] == {t for t, f in folds.items() if f == k}
        assert not (tics["train"] & tics["val"]) and not (tics["train"] & tics["test"]) \
            and not (tics["val"] & tics["test"])
        assert tics["val"]
        assert sum(len(v) for v in s.values()) == len(lc_files)


def test_crossfit_splits_rejects_unknown_star(lc_files):
    folds = crossfit_folds(range(1, 8), n_folds=4)   # TIC 8 missing
    with pytest.raises(ValueError):
        crossfit_splits(lc_files, folds, 0)


def test_fold_table_roundtrip(tmp_path):
    folds = crossfit_folds(range(50))
    write_folds(folds, tmp_path / FOLD_CSV_NAME)
    assert read_folds(tmp_path / FOLD_CSV_NAME) == folds


def test_trainconfig_crossfit_smoke(lc_files, tmp_path):
    from transit_hunter.train import run
    cat = tmp_path / "cat"
    cat.mkdir()
    write_folds(crossfit_folds(range(1, 9), n_folds=4), cat / FOLD_CSV_NAME)
    out = tmp_path / "out"
    run(dict(epochs=1, epoch_windows=64, val_windows=64, batch_size=16, num_workers=0, amp=False,
             crossfit_fold=1), lc_files[0].parent, cat, out, log=lambda *_: None)
    assert (out / "metrics.json").exists()
    assert json.loads((out / "config.json").read_text())["crossfit_fold"] == 1


def test_trainconfig_pipeline_override(lc_files, tmp_path):
    # Adir, 5 Dec: the cross-fit models train with max_nan_frac 0.25 (newest sectors have daily gaps)
    from transit_hunter.train import TrainConfig, pipeline_config, run
    assert pipeline_config(TrainConfig()).max_nan_frac == 0.05
    assert pipeline_config(TrainConfig(pipeline={"max_nan_frac": 0.25})).max_nan_frac == 0.25
    with pytest.raises(ValueError):
        pipeline_config(TrainConfig(pipeline={"no_such_setting": 1}))
    out = tmp_path / "out"
    run(dict(epochs=1, epoch_windows=64, val_windows=64, batch_size=16, num_workers=0, amp=False,
             pipeline={"max_nan_frac": 0.25}), lc_files[0].parent, tmp_path, out, log=lambda *_: None)
    assert json.loads((out / "config.json").read_text())["pipeline"] == {"max_nan_frac": 0.25}


def test_training_records_fold_table_hash(lc_files, tmp_path):
    # review fix 3: the search must be able to prove it uses the fold table the models trained with
    from transit_hunter.dataset import file_sha256
    from transit_hunter.train import run
    cat = tmp_path / "cat"
    cat.mkdir()
    write_folds(crossfit_folds(range(1, 9), n_folds=4), cat / FOLD_CSV_NAME)
    out = tmp_path / "out"
    run(dict(epochs=1, epoch_windows=64, val_windows=64, batch_size=16, num_workers=0, amp=False,
             crossfit_fold=0), lc_files[0].parent, cat, out, log=lambda *_: None)
    conf = json.loads((out / "config.json").read_text())
    assert conf["fold_sha256"] == file_sha256(cat / FOLD_CSV_NAME)


# AI-assisted (Claude), 13 Dec: a saved config.json (with the fold-table record) reads back
def test_from_dict_reads_saved_config_with_records():
    from dataclasses import asdict

    from transit_hunter.train import TrainConfig
    tc = TrainConfig()
    assert TrainConfig.from_dict(asdict(tc) | {"fold_sha256": "abc"}) == tc
    with pytest.raises(ValueError):
        TrainConfig.from_dict(asdict(tc) | {"not_a_setting": 1})
