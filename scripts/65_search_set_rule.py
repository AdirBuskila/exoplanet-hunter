# AI-assisted (Claude): which set of 15 networks searches sectors 31-36? 25 Dec 2026.
"""Usage:
    python scripts/65_search_set_rule.py --new "results/kaggle/*/outputs/cf_two10_f*_s*" [--copy-to data/processed/models_cf_two10]

Applies the rule that was written into kaggle/job/job.yaml on 24 Dec, before any of these networks was trained. The new set searches the
block only if, over all 15 networks (5 folds x 3 seeds),
    the mean recall of findable transits at 1% false alarms, on stars the network never saw, is >= 0.906 (old set 0.916), AND
    the mean share of upside-down windows that raise a false alarm is <= 3%.
With fewer than 15 networks it prints the numbers and says "no decision": looking early must not decide anything.
Numbers come from each network's own metrics.json. --copy-to collects the 15 folders for the search, only after a pass.
"""
import argparse
import glob
import json
import shutil
from pathlib import Path

import pandas as pd

from transit_hunter.config import ROOT

MIN_RECALL, MAX_FLIPPED = 0.906, 0.03
TINY = 1e-9
FOLDS, SEEDS = range(5), range(3)


def read_set(folders) -> pd.DataFrame:
    """One row per finished network. The same fold and seed twice is an error: it would count one network double."""
    rows = []
    for d in map(Path, folders):
        if not ((d / "metrics.json").exists() and (d / "model.pt").exists()):
            continue
        m, c = json.loads((d / "metrics.json").read_text()), json.loads((d / "config.json").read_text())
        rows.append(dict(fold=c["crossfit_fold"], seed=c["seed"], recall=m["test"]["recall_at_1pct_fpr_findable"],
                         flipped=m["inverted_windows_false_positive_rate"], folder=str(d)))
    t = pd.DataFrame(rows, columns=["fold", "seed", "recall", "flipped", "folder"])
    if t.duplicated(["fold", "seed"]).any():
        raise SystemExit(f"the same fold and seed appears twice:\n{t[t.duplicated(['fold', 'seed'], keep=False)].to_string()}")
    return t.sort_values(["seed", "fold"], ignore_index=True)


def decide(t: pd.DataFrame) -> str:
    """'new', 'old' or 'no decision' (not all 15 there). Means are not rounded; TINY only absorbs floating-point noise at an exact tie."""
    if set(zip(t["fold"], t["seed"])) != {(f, s) for f in FOLDS for s in SEEDS}:
        return "no decision"
    return "new" if t["recall"].mean() >= MIN_RECALL - TINY and t["flipped"].mean() <= MAX_FLIPPED + TINY else "old"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", nargs="+", required=True, help="folders of the new networks (patterns allowed)")
    ap.add_argument("--old", default=str(ROOT / "data" / "processed" / "models_cf_inv" / "cf_inv_f*_s*"))
    ap.add_argument("--copy-to", type=Path)
    a = ap.parse_args(argv)
    new, old = read_set(sorted({f for p in a.new for f in glob.glob(p)})), read_set(glob.glob(a.old))
    both = new.merge(old[["fold", "seed", "recall", "flipped"]], on=["fold", "seed"], how="left", suffixes=("", "_old"))
    print(both.drop(columns="folder").round(4).to_string(index=False))
    if both.empty:
        raise SystemExit("no finished network found")
    diff = both["recall"] - both["recall_old"]
    print(f"\n{len(new)} of 15 networks. Mean recall {new['recall'].mean():.4f} (old set, same folds and seeds: {both['recall_old'].mean():.4f}; "
          f"difference {diff.mean():+.4f}, from {diff.min():+.4f} to {diff.max():+.4f}). "
          f"Upside-down false alarms {new['flipped'].mean():.2%} (old {both['flipped_old'].mean():.2%}).")
    answer = decide(new)
    print({"new": "RULE: passed, the new set searches the block.", "old": "RULE: not passed, the old set (cf_inv) searches the block.",
           "no decision": "RULE: no decision before all 15 networks exist."}[answer])
    if a.copy_to:
        if answer != "new":
            raise SystemExit("nothing copied: the new set has not passed the rule")
        for f in map(Path, new["folder"]):
            shutil.copytree(f, a.copy_to / f.name, dirs_exist_ok=True)
        print(f"15 folders copied to {a.copy_to}")


if __name__ == "__main__":
    main()
