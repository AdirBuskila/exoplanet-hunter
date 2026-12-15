# AI-assisted (Claude): does each candidate dip repeat in the star's own data? Daily task, 15 Dec 2026.
"""Usage:
    python scripts/21_repeat_check.py --folder results/candidates/search_<date> --date <YYYY-MM-DD> [--random 200]

Runs src/transit_hunter/repeats.py (period, p-value against random start times of the same star) on three sets:
  candidate   the events of candidates.csv that passed every check                     -> repeats.csv (PRIVATE)
  flipped     the events of vetted_flipped.csv that passed, on the flipped light curves: cannot repeat except by chance,
              so this checks that the p-values are honest
  known       up to 60 events on known TOI transits (one per star): should repeat
Writes results/repeats_<folder>_<date>.md (committed: counts only, no star numbers, no periods).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from transit_hunter.candidates import CANDIDATE_TIERS
from transit_hunter.config import LC_DIR, RESULTS_DIR, PipelineConfig
from transit_hunter.dataset import load_binned
from transit_hunter.repeats import find_repeats
from transit_hunter.search import invert

ALPHA = 0.01


def one(job):
    r, flipped, n_random, lc_dir, nan = job
    cfg = PipelineConfig(max_nan_frac=nan)
    lcs = [load_binned(p, cfg) for p in sorted(Path(lc_dir).glob(f"TIC{int(r['tic'])}_S*_SPOC.npz"))]
    if flipped:
        lcs = [(t, invert(f)) for t, f in lcs]
    return dict(r, n_sectors=len(lcs), **find_repeats(lcs, r["t_mid"], r["duration_h"] / 24, r["depth"],
                                                      n_random=n_random))


def run(events: pd.DataFrame, flipped: bool, n_random: int, lc_dir=LC_DIR, nan: float = 0.25, workers: int = 12):
    cols = ["tic", "sector", "t_mid", "duration_h", "depth", "score", "local_snr"]
    jobs = [(r, flipped, n_random, str(lc_dir), nan) for r in events[cols].to_dict("records")]
    if workers <= 1:
        return pd.DataFrame([one(j) for j in jobs])
    with ProcessPoolExecutor(workers) as pool:
        return pd.DataFrame(list(pool.map(one, jobs)))


def summary_row(name: str, t: pd.DataFrame) -> str:
    hit = t["rep_p"] <= ALPHA
    return (f"| {name} | {len(t)} | {t['tic'].nunique()} | {int(hit.sum())} ({hit.mean():.0%}) | "
            f"{t.loc[hit, 'tic'].nunique()} |")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--random", type=int, default=200)
    args = ap.parse_args(argv)
    table = pd.read_csv(args.folder / "candidates.csv")
    flipped = pd.read_csv(args.folder / "vetted_flipped.csv")
    sets = {"candidate": (table[table["tier"].isin(CANDIDATE_TIERS)], False),
            "flipped": (flipped[flipped["passed"].astype(bool)], True),
            "known": (table[(table["tier"] == "known")].drop_duplicates("tic").head(60), False)}
    res = {}
    for name, (ev, flip) in sets.items():
        res[name] = run(ev, flip, args.random)
        print(name, len(res[name]), flush=True)
    pd.concat([v.assign(set=k) for k, v in res.items()]).to_csv(args.folder / "repeats.csv", index=False)
    lines = [f"# Do the candidate dips repeat? {args.folder.name} - {args.date}", "",
             "AI-assisted (Claude), daily task. Script: `scripts/21_repeat_check.py`, method: `src/transit_hunter/repeats.py`.",
             "Counts only; star numbers and periods are private.", "",
             "For each dip, every period from 1 day up is tried: is there a dip of the same depth at the other predicted",
             f"times, in all sectors we have, the dip itself not counted? p-value = share of {args.random} random start",
             f"times of the same star that do as well. 'Repeats' = p <= {ALPHA}.", "",
             "| events | n | stars | repeat | stars that repeat |", "|---|---|---|---|---|"]
    names = dict(candidate="candidates", flipped="flipped noise events that pass the checks (control)",
                 known="known planets (one event per star, control)")
    lines += [summary_row(names[k], v) for k, v in res.items()]
    lines += ["", "A repeating dip is a real signal of that star or of one very near it; it can still be an eclipsing",
              "binary. A dip that does not repeat is not disproved: one transit per data set is what this project looks for.", ""]
    md = RESULTS_DIR / f"repeats_{args.folder.name}_{args.date}.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
