# AI-assisted (Claude): the whole-sector search (Kaggle's job: search) on this PC's CPU.
"""Usage:  PYTHONPATH=src python scripts/20_search_local.py --models DIR --out DIR [--fold-sha256 HASH] [--max-files N]

Why (15 Dec): the search costs ~31 GPU minutes on Kaggle but has waited 2-10 h in its queue; on 16 CPU threads the
whole search takes about 3 h (150 light curves x 3 variants in 87 s). Same function (search.run_search), same models
and seed, so the same injected planets; the only difference is 32-bit arithmetic here and 16-bit on the GPU.
--models is a folder holding <run name>/model.pt (kaggle/build/upload/models after a sync with --models).
Outputs: <out>/<variant>/ as on Kaggle, plus <out>/summary_local.json, written last (= the search is complete).
"""
import argparse
import json
from pathlib import Path

from transit_hunter.config import CATALOG_DIR, LC_DIR
from transit_hunter.search import run_search


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold-sha256", default=None)
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--lc-dir", type=Path, default=LC_DIR)            # 16 Dec: a sector of its own (scripts/34_new_sector.py)
    ap.add_argument("--catalog-dir", type=Path, default=CATALOG_DIR)
    args = ap.parse_args()
    s = run_search(args.lc_dir, args.catalog_dir, args.models, args.out, max_files=args.max_files,
                   expected_fold_sha=args.fold_sha256, log=lambda m: print(m, flush=True))
    (Path(args.out) / "summary_local.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
