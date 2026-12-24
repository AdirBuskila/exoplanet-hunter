# AI-assisted (Claude): the public repository must not single out a private candidate star (scripts/55_public_check.py).
import subprocess

import pytest
from conftest import REPO, load_script

STAR = "987654321"      # made up


@pytest.fixture
def check():
    return load_script("55_public_check.py")


def test_named_finds_a_star_but_not_a_table_of_the_whole_sample(check):
    assert check.named(f"a dip on TIC {STAR} looks good", {STAR}) == 1
    assert check.named(f"tess-s0100-0000000{STAR}-0123-s_lc.fits", {STAR}) == 1       # zero-padded file name
    assert check.named(f"TIC{STAR}_S100_SPOC.npz", {STAR}) == 1
    assert check.named(f"9{STAR} 0.{STAR}", {STAR}) == 0                               # longer number, decimals
    table = "\n".join(str(100000 + i) for i in range(check.WHOLE_SAMPLE)) + "\n" + STAR
    assert check.named(table, {STAR}) == 0


def test_new_and_committed_files_and_history(check, tmp_path):
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / ".gitignore").write_text("secret/\n")
    (tmp_path / "secret").mkdir()
    (tmp_path / "secret" / "by_eye_x.csv").write_text(f"tic,verdict\n{STAR},keep\n")
    private = check.private_stars(tmp_path)
    assert private == {STAR}
    (tmp_path / "report.md").write_text("one good dip\n")
    assert check.check_files(tmp_path, private) == {}                                  # the ignored list itself is fine
    (tmp_path / "report.md").write_text(f"one good dip on {STAR}\n")
    assert check.check_files(tmp_path, private) == {"report.md": 1}                    # not yet committed: still found
    git("add", "-A"); git("commit", "-qm", "report")
    (tmp_path / "report.md").write_text("one good dip\n")
    git("add", "-A"); git("commit", "-qm", "remove the name")
    assert check.check_files(tmp_path, private) == {}
    assert len(check.check_history(tmp_path, private)) == 2                            # git still remembers both changes


def test_this_repository_names_no_private_star(check):
    private = check.private_stars(REPO / "results" / "candidates")
    if not private or not (REPO / ".git").exists():
        pytest.skip("the private lists exist only on Adir's PC")
    periods = check.private_periods(REPO / "results" / "candidates", REPO / "data" / "raw" / "tce_tables")
    assert check.check_files(REPO, private, periods) == {}


def test_exact_public_periods_of_open_dips_are_found(check):
    periods = {12.34567, 2345.67}                                                       # made up
    assert check.periods_given("a wrong period (12.35 days)", periods) == 1
    assert check.periods_given("P 12.3457 d and dips 2,346 days apart", periods) == 2
    assert check.periods_given("about every 12 days, 12.3 d, 12.35 hours, 12.36 days", periods) == 0
