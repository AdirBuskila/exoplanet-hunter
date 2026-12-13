# AI-assisted (Claude), 13 Dec 2026: per-window false-alarm test on flipped light curves, run on CPU.
"""How often does a trained model call a FLIPPED noise window a transit?

For each model folder (model.pt + config.json + metrics.json) this takes the model's own held-out test stars
(crossfit_fold of config.json, else the standard split), cuts the same noise windows (no injected transit)
upright and flipped upside down (as the search's false-alarm test does), and reports the fraction of flipped
windows above the threshold that lets through 1% (and 0.1%) of the upright windows.
A detector that treats noise the same both ways gives ~0.010 (and ~0.001). The 10 Dec search found 18x more
confident events on flipped light curves than on real ones; this measures the same thing per window, so
models trained with and without flipped negatives (PipelineConfig.p_neg_invert) can be compared fairly.

    PYTHONPATH=src python scripts/12_inverted_window_fpr.py --runs "results/kaggle/2026-12-06/run7/outputs/cf_f0_s*" \
        --n-windows 4000 --out results/inverted_window_fpr_<date>.csv
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from transit_hunter.config import CATALOG_DIR, LC_DIR
from transit_hunter.dataset import InjectionDataset
from transit_hunter.model import build_model
from transit_hunter.train import TrainConfig, load_splits, pipeline_config, predict


def flip_fprs(up_logits: np.ndarray, inv_logits: np.ndarray) -> dict:
    """Flipped-window pass rates at the 1% and 0.1% thresholds of the upright noise windows."""
    out = {}
    for name, q in (("fpr1", 0.99), ("fpr01", 0.999)):
        thr = np.quantile(up_logits, q)
        out[f"inverted_at_{name}"] = float((inv_logits > thr).mean())
    out["median_logit_up"] = float(np.median(up_logits))
    out["median_logit_inverted"] = float(np.median(inv_logits))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="glob of model folders")
    ap.add_argument("--n-windows", type=int, default=4000, help="noise windows per model (random, fixed seed)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device("cpu")
    rows, cache = [], {}
    for d in sorted(Path(p) for p in glob.glob(a.runs) if (Path(p) / "model.pt").exists()):
        tc = TrainConfig.from_dict(json.loads((d / "config.json").read_text()))
        cfg = pipeline_config(tc)
        key = (tc.crossfit_fold, json.dumps(tc.pipeline, sort_keys=True))
        if key not in cache:
            splits, star_table, toi = load_splits(LC_DIR, CATALOG_DIR, 0, tc.crossfit_fold)
            kw = dict(toi_table=toi, star_table=star_table, deterministic=True, p_inject=0.0, seed=123)
            up = InjectionDataset(splits["test"], cfg, **kw)
            inv = InjectionDataset(splits["test"], cfg, invert_all=True, **kw)
            idx = np.random.default_rng(13).choice(len(up), min(a.n_windows, len(up)), replace=False)
            cache[key] = (up, inv, idx)
        up, inv, idx = cache[key]
        ck = torch.load(d / "model.pt", map_location=dev)
        net = build_model(ck["model"], **ck["model_kw"])
        net.load_state_dict(ck["state_dict"])
        net.eval()
        lk = dict(batch_size=256, shuffle=False, num_workers=0)
        pu = predict(net, DataLoader(Subset(up, idx), **lk), dev, False)["logit"]
        pi = predict(net, DataLoader(Subset(inv, idx), **lk), dev, False)["logit"]
        row = dict(model=d.name, fold=tc.crossfit_fold, p_neg_invert=cfg.p_neg_invert, n_windows=len(idx),
                   **flip_fprs(pu, pi))
        print(row, flush=True)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
