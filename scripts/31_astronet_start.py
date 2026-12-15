# AI-assisted (Claude): why does the AstroNet baseline sometimes never start to learn at the notebook's small scale?
# Trains it on ~560 light curves of one sector (the course notebook's size) with three kinds of starting point:
#   default  PyTorch's standard starting weights (what all runs so far used)
#   he       He starting weights, which keep the size of the signal through ReLU layers
#   norm     batch normalization after every convolution
# several seeds each, and reports how often the training "learned" (findable recall at 1% false alarms > 0.3 on test).
# CPU is enough:  PYTHONPATH=src python scripts/31_astronet_start.py --variant he --seeds 0 1 2 3 --out <dir>
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from transit_hunter.config import CATALOG_DIR, LC_DIR
from transit_hunter.train import load_splits, run

VARIANTS = {"default": {}, "he": dict(init="he"), "norm": dict(norm=True)}


def pick_light_curves(out: Path, sector: int, n: int, seed: int = 0) -> Path:
    """Copy n clean light curves of one sector to a folder of their own (the notebook downloads its own)."""
    folder = out / f"lc_s{sector}_{n}"
    if not folder.exists():
        splits, _, _ = load_splits(LC_DIR, CATALOG_DIR)
        paths = sorted(p for v in splits.values() for p in v if f"_S{sector:03d}" in p.name or f"_S{sector:04d}" in p.name)
        pick = np.random.default_rng(seed).choice(len(paths), min(n, len(paths)), replace=False)
        tmp = folder.with_suffix(".part")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        for i in pick:
            shutil.copy2(paths[i], tmp / paths[i].name)
        tmp.rename(folder)
    return folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sector", type=int, default=108)
    ap.add_argument("--n", type=int, default=560)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--epoch-windows", type=int, default=8000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    lc = pick_light_curves(args.out, args.sector, args.n)
    print(len(list(lc.glob("*.npz"))), "light curves in", lc, flush=True)
    if args.prepare_only:
        return
    for s in args.seeds:
        out = args.out / f"{args.variant}_s{s}"
        if (out / "metrics.json").exists():
            continue
        conf = dict(model="astronet", model_kw=VARIANTS[args.variant], amp=False, epochs=args.epochs,
                    epoch_windows=args.epoch_windows, val_windows=1000, batch_size=64, num_workers=2,
                    time_budget_h=3.0, seed=s, pipeline=dict(max_nan_frac=0.25))
        run(conf, lc_dir=lc, catalog_dir=args.out / "no_catalogs", out_dir=out, log=lambda m: print(args.variant, s, m, flush=True))
        m = json.loads((out / "metrics.json").read_text())["test"]
        print(f"RESULT {args.variant} s{s}: findable recall {m['recall_at_1pct_fpr_findable']:.3f}, "
              f"findable AUC {m['roc_auc_findable']:.3f}", flush=True)


if __name__ == "__main__":
    main()
