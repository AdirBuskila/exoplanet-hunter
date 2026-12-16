# AI-assisted (Claude): a stopped CPU search continues with the next variant, 16 Dec 2026.
import json

import pytest

from conftest import load_script


def _summary(v, n=5):
    return dict(light_curves=n, models=["a"], max_nan_frac=0.25, variants={v: dict(windows=3)}, seconds=10)


def test_done_variants_are_not_searched_again(tmp_path):
    mod = load_script("20_search_local.py")
    calls = []

    def search(v):
        calls.append(v)
        if v == "injected" and calls.count(v) == 1:
            raise KeyboardInterrupt                      # the PC was switched off here
        return _summary(v)

    with pytest.raises(KeyboardInterrupt):
        mod.run_variants(tmp_path, search)
    assert not (tmp_path / "summary_local.json").exists()
    total = mod.run_variants(tmp_path, search)
    assert calls == ["real", "inverted", "injected", "injected"]
    assert set(total["variants"]) == {"real", "inverted", "injected"} and total["seconds"] == 30
    assert json.loads((tmp_path / "summary_local.json").read_text()) == total


def test_mixed_searches_are_refused(tmp_path):
    mod = load_script("20_search_local.py")
    (tmp_path / "summary_real.json").write_text(json.dumps(_summary("real", n=4)))
    with pytest.raises(SystemExit):
        mod.run_variants(tmp_path, _summary)
