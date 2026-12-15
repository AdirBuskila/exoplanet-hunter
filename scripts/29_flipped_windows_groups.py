# AI-assisted (Claude): flipped-noise false alarms of groups of models trained on the standard split, 15 Dec 2026.
"""Same test as train.py ("inverted_windows_false_positive_rate"), also for models trained before that number existed: the share of
flipped noise windows above the threshold that 1% of the upright noise windows of the test split pass.

    python scripts/<this file> --scores results/kaggle/2026-12-15/star_bootstrap_run11.npz --group "detector=<glob>" --group ...

--scores: the cache written by 27_star_bootstrap.py for the SAME groups (names and folders), it holds the upright scores.
"""
import argparse
import glob
from pathlib import Path

import numpy as np


def pass_rates(flipped, upright, y) -> list:
    """One rate per model; flipped and upright are lists of window scores in the same model order."""
    from transit_hunter.train import inverted_fpr
    if len(flipped) != len(upright):
        raise ValueError("the score cache holds a different number of models")
    return [inverted_fpr(np.asarray(f), np.asarray(u), np.asarray(y)) for f, u in zip(flipped, upright)]


def main(argv=None):
    import torch
    from torch.utils.data import DataLoader

    from transit_hunter.config import CATALOG_DIR, LC_DIR, PipelineConfig
    from transit_hunter.model import build_model
    from transit_hunter.train import inverted_dataset, load_splits, predict

    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", required=True)
    ap.add_argument("--scores", required=True)
    a = ap.parse_args(argv)
    splits, star_table, toi = load_splits(LC_DIR, CATALOG_DIR)
    ds = inverted_dataset(splits, PipelineConfig(), star_table, toi)
    batches = list(DataLoader(ds, batch_size=256))
    cache = np.load(a.scores)
    print(f"{len(ds)} flipped windows\n\n| group | flipped windows that pass |\n|---|---|")
    for g in a.group:
        name, pattern = g.split("=", 1)
        logits = []
        for d in sorted(r for r in glob.glob(pattern) if (Path(r) / "model.pt").exists()):
            ck = torch.load(Path(d) / "model.pt", map_location="cpu")
            m = build_model(ck["model"], **ck["model_kw"])
            m.load_state_dict(ck["state_dict"])
            logits.append(predict(m, batches, torch.device("cpu"), amp=False)["logit"])
        r = pass_rates(logits, cache[f"scores_{name}"], cache["y"])
        print(f"| {name} (n={len(r)}) | {np.mean(r):.1%} ({min(r):.1%}-{max(r):.1%}) |", flush=True)


if __name__ == "__main__":
    main()
