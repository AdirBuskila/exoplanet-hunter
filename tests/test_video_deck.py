# AI-assisted (Claude): the draft deck of the final video is up to date and names no star that is not public. 16 Dec 2026.
import importlib.util
import re
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parents[1] / "presentation"


@pytest.fixture(scope="module")
def deck():
    path = FOLDER / "make_video_deck.py"
    if not path.exists():
        pytest.skip("the presentation folder is not shipped here (e.g. the Kaggle health check)")
    spec = importlib.util.spec_from_file_location("make_video_deck", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_html_is_up_to_date(deck):
    assert deck.OUT.read_text(encoding="utf-8") == deck.build(), "run presentation/make_video_deck.py"


def test_every_slide_has_notes_and_is_marked_as_draft(deck):
    html = deck.build()
    notes = re.findall(r'<aside class="notes">(.*?)</aside>', html, re.S)
    assert len(notes) == html.count("<section>") == 15
    assert all("DRAFT" in n and n.count("<p>") >= 2 for n in notes)


def test_only_public_stars(deck):
    allowed = {"162809834"}                       # the injection example, already in the proposal deck
    assert set(re.findall(r"TIC\s*(\d+)", deck.build())) <= allowed


def test_bars_are_to_scale(deck):
    svg = deck.bars(["a"], [("x", "#fff"), ("y", "#000")], [[100, 50]], height=520)
    h = [float(v) + 4 for v in re.findall(r"v-([\d.]+) q0", svg)]
    assert h[0] == pytest.approx(2 * h[1])
