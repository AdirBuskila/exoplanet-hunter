# AI-assisted (Claude): does the public repository single out one of our private candidate stars? Daily task, 22 Dec 2026.
"""Usage:
    python scripts/55_public_check.py             # the files of this folder that are or would be committed (~2 s)
    python scripts/55_public_check.py --history   # also everything ever committed on this branch (~10 s)

The repository is public, the candidate list is not. Every star that was judged by eye (results/candidates/**/by_eye*.csv) is private.
A file fails when it names such a star, unless it is a table of our whole star sample (at least WHOLE_SAMPLE different numbers), which singles nobody out.
A file also fails when it gives, with "d" or "days" behind it, the exact period (two decimals, or whole days from 100 on) under which NASA's public detection lists hold
a dip we call keep or unclear (24 Dec: such a period and a sector were enough to find the star). Round periods in the text; numbers in table cells are not seen.
Prints file names and counts, never the star numbers, so its output is safe to commit. Pictures and PDFs are not read.
tests/test_public_check.py runs it on every full test run on Adir's PC (elsewhere the private lists do not exist).
"""
import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUMBER = re.compile(r"(?<![\d.])0*([1-9]\d{4,10})(?!\d)")      # TIC numbers; leading zeros as in TESS file names
WHOLE_SAMPLE = 1000
NOT_TEXT = {".png", ".jpg", ".jpeg", ".pdf", ".npz", ".gif", ".woff2", ".ico"}
# Stars that are public on purpose, with the reason.
ALLOWED = {"151825527": "TOI-672 b, the confirmed planet shown in the course notebook"}


def private_stars(folder: Path) -> set[str]:
    stars = set()
    for p in Path(folder).glob("**/by_eye*.csv"):
        with open(p, encoding="utf-8", errors="replace", newline="") as h:
            stars |= {str(int(float(r["tic"]))) for r in csv.DictReader(h) if r.get("tic")}
    return stars - set(ALLOWED)


def named(text: str, private: set[str]) -> int:
    """How many private stars the text singles out (0 for a table of the whole sample)."""
    numbers = set(NUMBER.findall(text))
    return 0 if len(numbers) >= WHOLE_SAMPLE else len(numbers & private)


PERIOD = re.compile(r"(?<![\d.,])(\d+\.\d{2,}|\d{1,3}(?:,\d{3})+|\d{3,})\s*-?(?:d|days?)\b")


def private_periods(folder: Path, tce_dir: Path) -> set[float]:
    """Periods (5 days and more; shorter ones are too common) of the public detections on stars with an open dip."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("literature_check", Path(__file__).with_name("62_literature_check.py"))
    lit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lit)
    tics = set(lit.our_stars(folder)["tic"].astype(str)) - set(ALLOWED)
    if not tics or not Path(tce_dir).exists():
        return set()
    return {float(p) for p in lit.read_tces(tce_dir, tics)[0]["tce_period"] if p >= 5}


def periods_given(text: str, periods: set[float]) -> int:
    found = set()
    for m in PERIOD.findall(text):
        digits = len(m.split(".")[1]) if "." in m else 0
        found |= {p for p in periods if round(p, min(digits, 5)) == round(float(m.replace(",", "")), 5)}
    return len(found)


def git(root: Path, *args) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=True).stdout.decode("utf-8", "replace")


def check_files(root: Path, private: set[str], periods: set[float] = frozenset()) -> dict[str, int]:
    """Tracked files plus new files that git does not ignore."""
    bad = {}
    for name in set(git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0")) - {""}:
        p = Path(root) / name
        text = name + "\n" + (p.read_text(encoding="utf-8", errors="ignore") if p.is_file() and p.suffix.lower() not in NOT_TEXT else "")
        if n := named(text, private) + periods_given(text, periods):
            bad[name] = n
    return bad


def check_history(root: Path, private: set[str]) -> dict[str, int]:
    """Every commit message and every file change. A big table is judged per change, like a file."""
    bad = {}
    for commit in git(root, "log", "-p", "--text", "--no-color", "--format=%x00%h%n%B").split("\0")[1:]:
        label = commit.split("\n", 1)[0]
        for part in re.split(r"^diff --git ", commit, flags=re.M):
            if n := named(part, private):
                bad[f"{label} {part.split(chr(10), 1)[0][:80]}"] = n
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", action="store_true")
    ap.add_argument("--private", type=Path, default=ROOT / "results" / "candidates")
    a = ap.parse_args(argv)
    private = private_stars(a.private)
    if not private:
        print("no private lists here: nothing was checked")
        return 2
    bad = check_files(ROOT, private, private_periods(a.private, ROOT / "data" / "raw" / "tce_tables"))
    if a.history:
        bad |= check_history(ROOT, private)
    for name, n in sorted(bad.items()):
        print(f"NAMES {n} PRIVATE STAR(S): {name}")
    print(f"{len(private)} private stars; {len(bad)} place(s) name one" + ("" if a.history else " (files only, history not checked)"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
