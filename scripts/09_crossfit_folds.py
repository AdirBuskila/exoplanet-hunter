# AI-assisted (Claude): write the cross-fit fold table (tic -> fold) for the whole-sector search.
"""Usage:  python scripts/09_crossfit_folds.py [--force]

Cuts the CLEAN stars (the same light curves training uses: train.load_splits rules) into 5 folds by
star and writes data/catalogs/crossfit_folds.csv. The cf_f{k}_s{seed} models train with crossfit_fold=k
(fold k held out), and the search scores each clean star only with the models of its own fold.
Stars not in the table (deep-dip flagged, known objects) are scored by all models.
Refuses to overwrite an existing table without --force: changing it after training would let a model
search stars it trained on.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

from transit_hunter.config import CATALOG_DIR, LC_DIR
from transit_hunter.dataset import FOLD_CSV_NAME, crossfit_folds, tic_of, write_folds
from transit_hunter.targets import clean_paths, load_targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = CATALOG_DIR / FOLD_CSV_NAME
    if out.exists() and not args.force:
        print(f"{out} already exists; not overwriting (use --force only before any cf_* model is trained).")
        return 1
    targets = load_targets(CATALOG_DIR / "mdwarf_targets.csv")
    wanted = set(zip(targets["tic"], targets["sector"]))
    paths = sorted(p for p in Path(LC_DIR).rglob("TIC*_SPOC.npz") if ".tmp" not in p.name)
    paths = [p for p in paths if (tic_of(p), int(p.name.split("_S")[1][:3])) in wanted]
    paths = clean_paths(paths, targets)
    folds = crossfit_folds(tic_of(p) for p in paths)
    write_folds(folds, out)
    stars = Counter(folds.values())
    lcs = Counter(folds[tic_of(p)] for p in paths)
    for k in sorted(stars):
        print(f"fold {k}: {stars[k]} stars, {lcs[k]} light curves")
    print(f"total: {len(folds)} stars, {len(paths)} light curves -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
