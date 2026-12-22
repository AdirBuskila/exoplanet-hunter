# AI-assisted (Claude): the whole-sector search (Kaggle's job: search) on this PC's CPU.
"""Usage:  PYTHONPATH=src python scripts/20_search_local.py --models DIR --out DIR [--fold-sha256 HASH] [--max-files N]

Why (15 Dec): the search costs ~31 GPU minutes on Kaggle but has waited 2-10 h in its queue; on 16 CPU threads the
whole search takes about 3 h (150 light curves x 3 variants in 87 s). Same function (search.run_search), same models
and seed, so the same injected planets; the only difference is 32-bit arithmetic here and 16-bit on the GPU.
--models is a folder holding <run name>/model.pt (kaggle/build/upload/models after a sync with --models).
Outputs: <out>/<variant>/ as on Kaggle, plus <out>/summary_local.json, written last (= the search is complete).
16 Dec: the variants run one after the other and each leaves <out>/summary_<variant>.json when it is done, so a stopped search
continues with the next variant when the same command is started again (light curves and injected planets stay the same: fixed seed).
17 Dec: every finished part of 300 light curves is kept in <out>/parts/, so at most a few minutes of work are lost.
22 Dec: --variant real (or inverted, injected) with --threads 5 does one variant only, so three processes can share the CPU. Then
start the script once more without --variant: it finds the three finished variants and writes summary_local.json.
"""
import argparse
import json
from pathlib import Path

from transit_hunter.config import CATALOG_DIR, LC_DIR
from transit_hunter.search import VARIANTS, run_search


# AI-assisted (Claude), 16 Dec
def run_variants(out: Path, search, variants=VARIANTS, final: bool = True) -> dict:
    """search(variant) -> summary of one variant. Variants that are already done are not run again, unless the
    number of light curves or the models changed. final=False (22 Dec): do not write summary_local.json, other variants are still missing."""
    out, total = Path(out), None
    out.mkdir(parents=True, exist_ok=True)
    for v in variants:
        done = out / f"summary_{v}.json"
        if done.exists():
            s = json.loads(done.read_text())
            print(f"{v}: already done", flush=True)
        else:
            s = search(v)
            done.write_text(json.dumps(s, indent=1))
        if total is None:
            total = dict(s, variants=dict(s["variants"]))
            continue
        for k in ("light_curves", "models", "max_nan_frac"):
            if s[k] != total[k]:
                raise SystemExit(f"{v} was searched with a different {k}; use a new --out folder")
        total["variants"].update(s["variants"])
        total["seconds"] += s["seconds"]
    if final:
        (out / "summary_local.json").write_text(json.dumps(total, indent=1))
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold-sha256", default=None)
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--lc-dir", type=Path, default=LC_DIR)            # 16 Dec: a sector of its own (scripts/34_new_sector.py)
    ap.add_argument("--catalog-dir", type=Path, default=CATALOG_DIR)
    ap.add_argument("--variant", choices=VARIANTS, help="this variant only; summary_local.json is then not written")   # AI-assisted (Claude), 22 Dec
    ap.add_argument("--threads", type=int, default=0, help="CPU threads of this process (default: all)")
    args = ap.parse_args()
    if args.threads:
        import torch
        torch.set_num_threads(args.threads)
    s = run_variants(Path(args.out), lambda v: run_search(
        args.lc_dir, args.catalog_dir, args.models, args.out, variants=(v,), max_files=args.max_files,
        expected_fold_sha=args.fold_sha256, parts_dir=Path(args.out) / "parts", log=lambda m: print(m, flush=True)),
        variants=(args.variant,) if args.variant else VARIANTS, final=not args.variant)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
