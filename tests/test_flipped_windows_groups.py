# AI-assisted (Claude): tests for scripts/29_flipped_windows_groups.py (15 Dec 2026)
import numpy as np
import pytest
from conftest import load_script


def test_pass_rate_uses_each_models_own_threshold():
    s = load_script("29_flipped_windows_groups.py")
    y = np.r_[np.zeros(1000), np.ones(10)]
    up = np.r_[np.arange(1000.0), np.full(10, 5000.0)]          # transits must not move the threshold (about 989)
    flipped = np.r_[np.zeros(90), np.full(10, 995.0)]
    assert s.pass_rates([flipped, flipped + 100], [up, up + 100], y) == [0.1, 0.1]


def test_wrong_number_of_models_is_refused():
    s = load_script("29_flipped_windows_groups.py")
    with pytest.raises(ValueError):
        s.pass_rates([np.zeros(3)], [np.zeros(3), np.zeros(3)], np.zeros(3))
