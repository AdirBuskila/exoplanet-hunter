# AI-assisted (Claude): one command from downloaded sectors to the vetted dips and the expected number of planets. 23 Dec 2026.
"""Usage:
    python scripts/57_sector_block.py --sectors 28 29 30 --name s28_30 --date 2026-12-23 [--wait]

The steps that every older block of sectors went through by hand (73-88), in the same order and with the same settings:
    1. merge     scripts/34 --merge            the sectors as one search (--wait: first wait until all are downloaded)
    2. search    scripts/20 --variant ...      real, upside-down and artificial planets, three processes side by side, then joined
    3. report    scripts/10 --rules 0.5 45     events, false alarms, completeness
    4. cut       Adir's rule (13 Dec), here    lowest score (steps of 0.01) with <= 0.01 upside-down events per light curve
    5. vetting   scripts/15 --centroid         all automatic checks on the events above the cut
    6. yield     scripts/33 --pass-curve       how many planets this block should have found
    7. pictures  scripts/18 and 23             one pixel sheet per surviving dip, and each star in all its other sectors
Then a person (or Claude) looks at every surviving dip in those pictures. That part is not automatic.

A step whose result file exists is skipped, so the same command (with the same --date) continues after a stop, and texts written by
hand into finished reports stay. Logs: results/daily/block_<name>_<step>.log (git-ignored, they name stars).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.config import CATALOG_DIR, LC_DIR, RESULTS_DIR, ROOT
from transit_hunter.search import VARIANTS

FOLD_SHA = "9df074d19c1ab4cc824a5a5eb85aa51e28039f015603d3703a24087b85011e9b"   # the table all 15 models trained with
CUT_NOISE = 0.01
SCRIPTS = Path(__file__).resolve().parent


def block_cut(flipped_scores, n_light_curves: int, most: float = CUT_NOISE) -> float:
    """Lowest score s (0.50, 0.51, ... 0.99) with at most `most` upside-down events of score >= s per light curve.
    All light curves of the block count together, whatever their group."""
    s = np.asarray(flipped_scores, float)
    for cut in np.round(np.arange(0.50, 1.0, 0.01), 2):
        if (s >= cut).sum() <= most * n_light_curves:
            return float(cut)
    raise SystemExit(f"even a score of 0.99 leaves more than {most} upside-down events per light curve: look at the noise first")


def paths(name: str, date: str) -> dict[str, Path]:
    return dict(cat=CATALOG_DIR.with_name(f"catalogs_{name}"), lcs=LC_DIR.with_name(f"lc_{name}"),
                out=RESULTS_DIR / "kaggle" / date / f"local_search_{name}",
                private=RESULTS_DIR / "candidates" / f"search_{date}_{name}",
                search_md=RESULTS_DIR / f"search_{date}_{name}.md",
                yield_md=RESULTS_DIR / f"expected_yield_{date}_all_checks_{name}.md")


def wait_for(sectors, every_s: float = 120, folder=None, sleep=time.sleep) -> None:
    """Return when every sector has its complete.txt (written last by scripts/34)."""
    folder = folder or CATALOG_DIR.parent
    while missing := [s for s in sectors if not (folder / f"catalogs_s{s:03d}" / "complete.txt").exists()]:
        print(f"{time.strftime('%H:%M')} waiting for sectors {missing}", flush=True)
        sleep(every_s)


def start(name: str, step: str, script: str, *args) -> subprocess.Popen:
    log = RESULTS_DIR / "daily" / f"block_{name}_{step}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"{time.strftime('%H:%M')} {step}: {script}", flush=True)
    with open(log, "a", encoding="utf-8") as fh:
        return subprocess.Popen([sys.executable, "-u", str(SCRIPTS / script), *map(str, args)], stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT)


def finish(step: str, *procs) -> None:
    codes = [p.wait() for p in procs]
    if any(codes):
        raise SystemExit(f"step '{step}' failed (exit codes {codes}); see results/daily/block_*_{step}*.log")


def for_the_eye(table: pd.DataFrame) -> pd.DataFrame:
    """The dips a person has to look at: those that passed every automatic check, best score first."""
    return table[table["tier"] == "candidate"].sort_values("score", ascending=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sectors", type=int, nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--date", required=True, help="keep it when continuing on another day")
    ap.add_argument("--models", type=Path, default=ROOT / "data" / "processed" / "models_cf_inv")
    ap.add_argument("--threads", type=int, default=5, help="CPU threads of each of the three search processes")
    ap.add_argument("--wait", action="store_true", help="wait for the downloads instead of stopping")
    a = ap.parse_args(argv)
    p = paths(a.name, a.date)
    if a.wait:
        wait_for(a.sectors)

    finish("merge", start(a.name, "merge", "34_new_sector.py", "--merge", *a.sectors, "--name", a.name))
    n_files = len(list(p["lcs"].glob("TIC*_SPOC.npz")))

    if not (p["out"] / "summary_local.json").exists():
        search = ["20_search_local.py", "--models", a.models, "--out", p["out"], "--fold-sha256", FOLD_SHA,
                  "--catalog-dir", p["cat"], "--lc-dir", p["lcs"]]
        finish("search", *[start(a.name, f"search_{v}", *search, "--variant", v, "--threads", a.threads) for v in VARIANTS])
        finish("search", start(a.name, "search_join", *search))

    if not p["search_md"].exists():
        finish("report", start(a.name, "report", "10_search_report.py", "--outputs", p["out"], "--date", a.date, "--rules", 0.5, 45,
                               "--lc-dir", p["lcs"], "--catalog-dir", p["cat"], "--md", p["search_md"], "--private", p["private"]))

    n_lc = len(pd.read_csv(p["out"] / "real" / "lightcurves.csv"))
    cut = block_cut(pd.read_csv(p["private"] / "inverted_events.csv")["score"], n_lc)
    print(f"{n_lc} light curves searched ({n_files} files); cut {cut:.2f}", flush=True)

    targets = p["cat"] / "mdwarf_targets.csv"
    if not (p["private"] / "candidates.csv").exists():
        finish("vetting", start(a.name, "vetting", "15_candidate_table.py", "--events", p["private"] / "events.csv", "--min-score", cut,
                                "--date", a.date, "--lc-dir", p["lcs"], "--targets", targets, "--centroid"))
    if not p["yield_md"].exists():
        finish("yield", start(a.name, "yield", "33_expected_yield.py", "--search", p["private"],
                              "--pass-curve", RESULTS_DIR / "candidates" / "full_chain" / "pass_curve.csv", "--min-hours", 1.5,
                              "--date", a.date, "--cuts", *dict.fromkeys([cut, 0.9]), "--lc-dir", p["lcs"], "--targets", targets,
                              "--md", p["yield_md"]))
    table = pd.read_csv(p["private"] / "candidates.csv")
    print("dips above the cut:\n" + table["tier"].value_counts().to_string(), flush=True)

    look, todo = for_the_eye(table), []
    if len(look):
        chosen = p["private"] / "sheet_candidates.csv"
        look.to_csv(chosen, index=False)
        if not (p["private"] / "sheets_candidates" / "index.csv").exists():
            todo.append(start(a.name, "sheets", "18_vetting_sheets.py", "--events", chosen, "--out-dir", p["private"] / "sheets_candidates"))
        if not (p["private"] / "other_sectors" / "other_sectors.csv").exists():
            todo.append(start(a.name, "other_sectors", "23_other_sectors.py", "--events", chosen, "--out-dir", p["private"] / "other_sectors",
                              "--tics", ",".join(str(int(t)) for t in look["tic"].drop_duplicates())))
        finish("pictures", *todo)
    print(f"next: look at the {len(look)} candidate dips by eye (sheets_candidates, other_sectors), then the result page", flush=True)


if __name__ == "__main__":
    main()
