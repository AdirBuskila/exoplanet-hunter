# AI-assisted (Claude), 7 Dec: the daily progress image (scripts/progress_image.py).
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    from conftest import load_script   # AI-assisted (Claude), 9 Dec: skips where scripts/ is not shipped
    if not (ROOT / "docs" / "progress.yaml").exists():
        pytest.skip("docs/progress.yaml is not shipped here")
    return load_script("progress_image.py")


def test_project_road_map_draws_a_png(tmp_path):
    m = _mod()
    out = m.draw(m.load_stages(ROOT / "docs" / "progress.yaml"), tmp_path / "p.png", "2026-12-07")
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_bad_status_and_two_current_stages_are_refused(tmp_path):
    m = _mod()
    p = tmp_path / "s.yaml"
    p.write_text("stages:\n  - {title: a, status: maybe}\n")
    with pytest.raises(ValueError):
        m.load_stages(p)
    p.write_text("stages:\n  - {title: a, status: now}\n  - {title: b, status: now}\n")
    with pytest.raises(ValueError):
        m.load_stages(p)
