# AI-assisted (Claude): evaluate an ensemble of trained TransitUNet models on the fixed val/test sets.
"""Combine several trained models (different seeds) into one detector with an uncertainty.

Each member gets its own temperature (fit on the validation split, Guo et al. 2017). The ensemble
probability is the mean of the members' calibrated probabilities; the spread (standard deviation) of
the members' probabilities is the uncertainty of each score (Lakshminarayanan et al. 2017).

Usage:
    python scripts/08_evaluate_ensemble.py --ckpt "results/kaggle/2026-11-29/run2/outputs/unet_full_s0/model.pt" \
        "results/kaggle/2026-11-29/outputs/unet_full_s[1-4]/model.pt" \
        --out results/ensemble_unet_full.json
Runs on CPU in a few minutes (the evaluation sets are built once and reused for every member).
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from transit_hunter.config import CATALOG_DIR, LC_DIR, PipelineConfig
from transit_hunter.metrics import ece, fit_temperature, param_errors, window_metrics
from transit_hunter.model import build_model
from transit_hunter.train import eval_datasets, load_splits, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, nargs="+", help="globs of model.pt files (quote them)")
    ap.add_argument("--out", default="results/ensemble_unet_full.json")
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()

    ckpts = sorted({c for pat in args.ckpt for c in glob.glob(pat, recursive=True)})
    if not ckpts:
        raise SystemExit(f"no checkpoints match {args.ckpt}")
    print("members:", *ckpts, sep="\n  ")
    cfg = PipelineConfig()
    splits, star_table, toi = load_splits(LC_DIR, CATALOG_DIR)
    sets = dict(zip(("val", "test", "flare"), eval_datasets(splits, cfg, star_table, toi)))
    batches = {k: list(DataLoader(ds, batch_size=args.batch, shuffle=False)) for k, ds in sets.items()}
    print({k: len(ds) for k, ds in sets.items()}, "windows")

    dev = torch.device("cpu")
    preds = []
    for c in ckpts:
        ck = torch.load(c, map_location=dev)
        m = build_model(ck["model"], **ck["model_kw"])
        m.load_state_dict(ck["state_dict"])
        p = {k: predict(m, b, dev, amp=False) for k, b in batches.items()}
        p["T"] = fit_temperature(p["val"]["logit"], p["val"]["y"])
        preds.append(p)
        print(f"  {Path(c).parent.name}: T = {p['T']:.2f}")

    def calibrated(split):
        return np.stack([1 / (1 + np.exp(-p[split]["logit"] / p["T"])) for p in preds])   # [members, N]

    ref = preds[0]
    span = (cfg.window - 1) * cfg.cadence_days
    report = dict(members=[str(Path(c).parent.name) for c in ckpts], temperatures=[p["T"] for p in preds])
    for split in ("val", "test"):
        probs = calibrated(split)
        mean = probs.mean(0).clip(1e-7, 1 - 1e-7)
        logit = np.log(mean / (1 - mean))
        y, snr = ref[split]["y"], ref[split]["snr"]
        r = window_metrics(logit, y, snr)
        r["ece"] = ece(mean, y)
        r["mean_member_spread"] = float(probs.std(0).mean())
        r["spread_on_detections"] = float(probs.std(0)[logit > np.quantile(logit[y < 0.5], 0.99)].mean())
        r["members"] = [window_metrics(p[split]["logit"], y, snr)["recall_at_1pct_fpr_findable"] for p in preds]
        if ref[split].get("phys") is not None:
            avg = {k: np.mean([p[split]["phys"][k] for p in preds], 0) for k in ("rp", "b", "dur", "t0")}
            pos = y > 0.5
            r["param_errors"] = param_errors({k: v[pos] for k, v in avg.items()}, ref[split]["params"][pos],
                                             snr[pos], span)
        report[split] = r
    test_mean = calibrated("test").mean(0)
    thr = np.quantile(test_mean[ref["test"]["y"] < 0.5], 0.99)
    report["flare_windows_false_positive_rate"] = float((calibrated("flare").mean(0) > thr).mean())
    report["n_flare_windows"] = int(len(ref["flare"]["y"]))

    Path(args.out).write_text(json.dumps(report, indent=1, default=float))
    t = report["test"]
    print(f"\nENSEMBLE of {len(preds)} on the test split ({len(ref['test']['y'])} windows):")
    print(f"  ROC AUC {t['roc_auc']:.3f}   recall at 1% FPR {t['recall_at_1pct_fpr']:.3f}")
    print(f"  findable (SNR >= 7): AUC {t['roc_auc_findable']:.3f}  recall at 1% FPR {t['recall_at_1pct_fpr_findable']:.3f}"
          f"  (members: {', '.join(f'{v:.3f}' for v in t['members'])})")
    print(f"  ECE {t['ece']:.3f}   flare-window false-positive rate {report['flare_windows_false_positive_rate']:.3f}")
    print("  completeness by SNR:", ", ".join(f"{r['snr_lo']:.0f}-{r['snr_hi']:.0f}: {r['recovered']:.2f}"
                                             for r in t["completeness_by_snr"]))
    if "param_errors" in t:
        print("  physics head (findable):", {k: round(v, 3) for k, v in t["param_errors"].items()})
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
