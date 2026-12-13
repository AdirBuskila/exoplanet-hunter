# AI-assisted (Claude): the training loop, run locally (small smoke runs) or on Kaggle (job: train).
"""Train TransitUNet or the AstroNet baseline on injected transits, evaluate on val/test.

    python -m transit_hunter.train --lc-dir data/processed/lc --out results/train/smoke --smoke

On Kaggle, kaggle/job/job_notebook.py calls run(config_dict, lc_dir, catalog_dir, out_dir).
Outputs in out_dir: model.pt (best epoch by val recall at 1% FPR on findable transits), history.csv,
metrics.json (best val + test, calibration, flare test), config.json.
"""
import argparse
import json
import time
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from .config import CATALOG_DIR, LC_DIR, PipelineConfig
from .dataset import (FOLD_CSV_NAME, InjectionDataset, crossfit_splits, file_sha256, read_folds, split_by_star,
                      tic_of)
from .losses import LossConfig, compute_loss
from .metrics import dice_score, ece, fit_temperature, param_errors, window_metrics
from .model import build_model, n_params


@dataclass
class TrainConfig:
    model: str = "unet"                       # unet | astronet
    model_kw: dict = field(default_factory=dict)
    loss: dict = field(default_factory=dict)  # LossConfig fields
    epochs: int = 30
    epoch_windows: int = 60000                # random training windows per epoch (new injections each epoch)
    val_windows: int = 8000                   # fixed validation subset used every epoch
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-2
    warmup_frac: float = 0.05
    augment: bool = True                      # synthetic flares/spots + time reversal
    curriculum_start: float = 15.0            # SNR floor at epoch 0 (0 disables the curriculum)
    curriculum_end_frac: float = 0.6          # floor reaches 0 after this fraction of the epochs
    num_workers: int = 4
    seed: int = 0
    amp: bool = True
    time_budget_h: float = 3.0                # training hours (data loading excluded); then stop, test eval still runs
    max_files: int = 0                        # >0: only this many light-curve files (smoke runs)
    crossfit_fold: int = -1                   # AI-assisted (Claude), 5 Dec: >=0 holds out this fold of
                                              # catalogs/crossfit_folds.csv as the test set (sector search)
    pipeline: dict = field(default_factory=dict)  # AI-assisted (Claude), 5 Dec: PipelineConfig overrides, e.g.
                                              # {max_nan_frac: 0.25} (Adir's choice for the cross-fit models)

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        # AI-assisted (Claude), 13 Dec: config.json also holds records written BY training (fold_sha256), not
        # settings; skip them so a saved config can be read back (scripts/12 crashed on run 8's models)
        d = {k: v for k, v in d.items() if k not in RECORD_KEYS}
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown train settings: {sorted(unknown)}")
        return cls(**d)


RECORD_KEYS = frozenset({"fold_sha256"})   # written into config.json by training, not settings


def pipeline_config(tc: TrainConfig) -> PipelineConfig:
    """PipelineConfig with this run's overrides (tc.pipeline). Unknown names are an error."""
    names = {f.name for f in fields(PipelineConfig)}
    unknown = set(tc.pipeline) - names
    if unknown:
        raise ValueError(f"unknown pipeline settings: {sorted(unknown)}")
    return replace(PipelineConfig(), **tc.pipeline)


def snr_floor(tc: TrainConfig, epoch: int) -> float:
    end = max(tc.curriculum_end_frac * tc.epochs, 1)
    return float(tc.curriculum_start * max(0.0, 1 - epoch / end))


def load_splits(lc_dir: Path, catalog_dir: Path, max_files: int = 0, crossfit_fold: int = -1):
    """Clean M-dwarf light curves split by star, the star table (radius, mass) and the TOI table.
    crossfit_fold >= 0: test = that fold of crossfit_folds.csv, train/val from the other folds."""
    from .catalog import load_toi_table
    from .targets import clean_paths, load_targets

    paths = sorted(p for p in Path(lc_dir).rglob("TIC*_SPOC.npz") if ".tmp" not in p.name)
    star_table, toi = None, None
    tcsv = Path(catalog_dir) / "mdwarf_targets.csv"
    if tcsv.exists():
        targets = load_targets(tcsv)
        wanted = set(zip(targets["tic"], targets["sector"]))
        paths = [p for p in paths if (tic_of(p), int(p.name.split("_S")[1][:3])) in wanted]
        paths = clean_paths(paths, targets)
        star_table = targets[["tic", "radius", "mass"]].drop_duplicates("tic")
    if (Path(catalog_dir) / "exofop_toi.csv").exists():
        toi = load_toi_table(Path(catalog_dir) / "exofop_toi.csv")
    if crossfit_fold >= 0:
        folds = read_folds(Path(catalog_dir) / FOLD_CSV_NAME)
        splits = crossfit_splits(paths, folds, crossfit_fold)
    else:
        splits = split_by_star(paths, seed=42)       # same split as the box-search baseline
    if max_files:
        splits = {k: v[: max(2, max_files * (3 if k == "train" else 1) // 5)] for k, v in splits.items()}
    return splits, star_table, toi


def eval_datasets(splits, cfg: PipelineConfig, star_table, toi):
    """The fixed evaluation sets (same seeds in every run, so all models see the same injections):
    validation, test, and 'flare test' = test-split windows with synthetic flares (+ spots on half),
    no transits, used to measure false alarms caused by flares."""
    common = dict(toi_table=toi, star_table=star_table, deterministic=True)
    val_ds = InjectionDataset(splits["val"], cfg, seed=7, **common)
    test_ds = InjectionDataset(splits["test"], cfg, seed=123, **common)
    flare_cfg = replace(cfg, p_flare=1.0, p_spot=0.5, p_flip=0.0)
    flare_ds = InjectionDataset(splits["test"], flare_cfg, seed=321, augment=True, p_inject=0.0, **common)
    return val_ds, test_ds, flare_ds


def inverted_dataset(splits, cfg: PipelineConfig, star_table, toi):
    """AI-assisted (Claude), 13 Dec: test-split windows flipped upside down, no transits (the search's
    false-alarm test, per window). A detector that treats noise symmetrically flags ~1% of them at the
    1%-FPR threshold of upright noise windows."""
    return InjectionDataset(splits["test"], cfg, seed=654, toi_table=toi, star_table=star_table,
                            deterministic=True, p_inject=0.0, invert_all=True)


def inverted_fpr(inv_logits: np.ndarray, test_logits: np.ndarray, test_y: np.ndarray) -> float:
    """Fraction of flipped noise windows above the 1%-FPR threshold of the upright test noise windows."""
    thr = np.quantile(test_logits[test_y < 0.5], 0.99)
    return float((inv_logits > thr).mean())


def val_subset(n: int, k: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).choice(n, min(k, n), replace=False)


def to_device(batch, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def predict(model, loader, dev, amp: bool) -> dict:
    """Run the model over a loader; returns numpy arrays (window logits, labels, snr, flare flag, ...)."""
    model.eval()
    keep = {k: [] for k in ("logit", "y", "snr", "flare", "dice", "params")}
    phys = {k: [] for k in ("rp", "b", "dur", "t0")}
    for batch in loader:
        batch = to_device(batch, dev)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp and dev.type == "cuda"):
            out = model(batch["x"])
        keep["logit"].append(out["window"].float().cpu().numpy())
        for k in ("y", "snr", "flare", "params"):
            keep[k].append(batch[k].cpu().numpy())
        if out["seg"] is not None:
            keep["dice"].append(dice_score(torch.sigmoid(out["seg"].float()).cpu().numpy(), batch["mask"].cpu().numpy()))
        if out["phys"] is not None:
            for k in phys:
                phys[k].append(out["phys"][k].float().cpu().numpy())
    res = {k: np.concatenate(v) for k, v in keep.items() if v}
    res["phys"] = {k: np.concatenate(v) for k, v in phys.items()} if phys["rp"] else None
    return res


def summarize(pred: dict, cfg: PipelineConfig, temperature: float = 1.0, prefix: str = "") -> dict:
    m = window_metrics(pred["logit"], pred["y"], pred["snr"], prefix)
    probs = 1 / (1 + np.exp(-pred["logit"] / temperature))
    m[f"{prefix}ece"] = ece(probs, pred["y"])
    pos = (pred["y"] > 0.5) & (pred["snr"] >= 7)
    if "dice" in pred:
        m[f"{prefix}dice_findable"] = float(pred["dice"][pos].mean()) if pos.any() else float("nan")
    if pred.get("phys") is not None:
        span = (cfg.window - 1) * cfg.cadence_days
        y = pred["y"] > 0.5
        m[f"{prefix}param_errors"] = param_errors({k: v[y] for k, v in pred["phys"].items()}, pred["params"][y],
                                                  pred["snr"][y], span)
    return m


def run(config: dict, lc_dir=LC_DIR, catalog_dir=CATALOG_DIR, out_dir="results/train/run", log=print) -> dict:
    tc = TrainConfig.from_dict(config)
    lc = LossConfig(**tc.loss)
    cfg = pipeline_config(tc)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()

    splits, star_table, toi = load_splits(Path(lc_dir), Path(catalog_dir), tc.max_files, tc.crossfit_fold)
    log(f"light curves per split: { {k: len(v) for k, v in splits.items()} }")
    train_ds = InjectionDataset(splits["train"], cfg, toi_table=toi, star_table=star_table, seed=1000 + tc.seed,
                                augment=tc.augment)
    val_ds, test_ds, flare_ds = eval_datasets(splits, cfg, star_table, toi)
    log(f"windows: train {len(train_ds)}, val {len(val_ds)}, test {len(test_ds)}; "
        f"loaded in {time.time() - t_start:.0f} s")

    val_idx = val_subset(len(val_ds), tc.val_windows, tc.seed)
    loader_kw = dict(batch_size=tc.batch_size, num_workers=tc.num_workers, pin_memory=dev.type == "cuda")
    val_loader = DataLoader(Subset(val_ds, val_idx), shuffle=False, **loader_kw)

    t_train = time.time()   # the time budget counts training only, not the (variable) data loading
    model = build_model(tc.model, **tc.model_kw).to(dev)
    log(f"model {tc.model}: {n_params(model):,} parameters, device {dev}")
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    steps_per_epoch = max(1, min(tc.epoch_windows, len(train_ds)) // tc.batch_size)
    total = steps_per_epoch * tc.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, tc.lr, total_steps=total, pct_start=tc.warmup_frac)
    scaler = torch.amp.GradScaler(enabled=tc.amp and dev.type == "cuda")

    history, best, best_epoch = [], -1.0, -1
    for epoch in range(tc.epochs):
        if (time.time() - t_train) / 3600 > tc.time_budget_h:
            log(f"time budget of {tc.time_budget_h} h reached before epoch {epoch}; stopping")
            break
        t_ep = time.time()
        train_ds.set_epoch(epoch)
        train_ds.snr_floor = snr_floor(tc, epoch)
        idx = np.random.default_rng([tc.seed, epoch]).choice(len(train_ds), steps_per_epoch * tc.batch_size,
                                                             replace=len(train_ds) < steps_per_epoch * tc.batch_size)
        loader = DataLoader(Subset(train_ds, idx), shuffle=False, drop_last=True, **loader_kw)
        model.train()
        sums, n_bad = {}, 0
        for batch in loader:
            batch = to_device(batch, dev)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=tc.amp and dev.type == "cuda"):
                o = model(batch["x"])
            loss, parts = compute_loss(o, batch, lc, cfg.cadence_days)
            if not torch.isfinite(loss):    # never step on a bad batch; counted in history.csv
                n_bad += 1
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            if sched.last_epoch < total - 1:
                sched.step()
            for k, v in {"loss": float(loss.detach()), **parts}.items():
                sums[k] = sums.get(k, 0.0) + v
        n_b = max(len(loader) - n_bad, 1)
        pred = predict(model, val_loader, dev, tc.amp)
        vm = summarize(pred, cfg)
        row = dict(epoch=epoch, snr_floor=train_ds.snr_floor, minutes=(time.time() - t_ep) / 60, bad_batches=n_bad,
                   **{f"train_{k}": v / n_b for k, v in sums.items()},
                   **{f"val_{k}": v for k, v in vm.items() if not isinstance(v, (list, dict))})
        history.append(row)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        score = vm["recall_at_1pct_fpr_findable"]
        if not np.isfinite(score):          # tiny runs can have no findable transit in the val subset
            score = vm["roc_auc"] if np.isfinite(vm["roc_auc"]) else 0.0
        log(f"epoch {epoch:2d}  floor {row['snr_floor']:4.1f}  loss {row['train_loss']:.3f}  "
            f"val AUC {vm['roc_auc']:.3f}  R@1% {vm['recall_at_1pct_fpr']:.3f}  "
            f"R@1% findable {score:.3f}  {row['minutes']:.1f} min" + (f"  ({n_bad} bad batches skipped)" if n_bad else ""))
        if best_epoch < 0 or score > best:
            best, best_epoch = score, epoch
            torch.save({"model": tc.model, "model_kw": tc.model_kw, "state_dict": model.state_dict()}, out / "model.pt")

    # Final evaluation with the best checkpoint: temperature on the val subset, then the test split
    if (out / "model.pt").exists():
        model.load_state_dict(torch.load(out / "model.pt", map_location=dev)["state_dict"])
    val_pred = predict(model, val_loader, dev, tc.amp)
    temp = fit_temperature(val_pred["logit"], val_pred["y"])
    test_pred = predict(model, DataLoader(test_ds, shuffle=False, **loader_kw), dev, tc.amp)
    flare_pred = predict(model, DataLoader(flare_ds, shuffle=False, **loader_kw), dev, tc.amp)
    inv_ds = inverted_dataset(splits, cfg, star_table, toi)
    inv_pred = predict(model, DataLoader(inv_ds, shuffle=False, **loader_kw), dev, tc.amp)
    thr = np.quantile(test_pred["logit"][test_pred["y"] < 0.5], 0.99)   # the 1%-FPR threshold on test
    metrics = dict(
        model=tc.model, n_params=n_params(model), best_epoch=best_epoch, epochs_run=len(history),
        temperature=temp, val=summarize(val_pred, cfg, temp), test=summarize(test_pred, cfg, temp),
        test_ece_before_temperature=ece(1 / (1 + np.exp(-test_pred["logit"])), test_pred["y"]),
        flare_windows_false_positive_rate=float((flare_pred["logit"] > thr).mean()),
        n_flare_windows=int(len(flare_pred["logit"])),
        inverted_windows_false_positive_rate=inverted_fpr(inv_pred["logit"], test_pred["logit"], test_pred["y"]),
        n_inverted_windows=int(len(inv_pred["logit"])),
        hours=(time.time() - t_start) / 3600,
    )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    conf = asdict(tc)
    if tc.crossfit_fold >= 0:   # AI-assisted (Claude), 5 Dec: lets the search prove it uses the same fold table
        conf["fold_sha256"] = file_sha256(Path(catalog_dir) / FOLD_CSV_NAME)
    (out / "config.json").write_text(json.dumps(conf, indent=1))
    t = metrics["test"]
    log(f"TEST  AUC {t['roc_auc']:.3f}  R@1% {t['recall_at_1pct_fpr']:.3f}  findable AUC {t['roc_auc_findable']:.3f} "
        f"R@1% {t['recall_at_1pct_fpr_findable']:.3f}  ECE {t['ece']:.3f} (T={temp:.2f})  "
        f"flare-window FPR {metrics['flare_windows_false_positive_rate']:.3f}  "
        f"inverted-window FPR {metrics['inverted_windows_false_positive_rate']:.3f}")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lc-dir", default=str(LC_DIR))
    ap.add_argument("--catalog-dir", default=str(CATALOG_DIR))
    ap.add_argument("--out", default="results/train/run")
    ap.add_argument("--config", help="JSON file with TrainConfig fields")
    ap.add_argument("--smoke", action="store_true", help="tiny CPU run to check that everything works")
    args = ap.parse_args()
    conf = json.loads(Path(args.config).read_text()) if args.config else {}
    if args.smoke:
        conf = {**dict(epochs=2, epoch_windows=256, val_windows=256, batch_size=32, num_workers=0, max_files=40,
                       amp=False), **conf}
    run(conf, args.lc_dir, args.catalog_dir, args.out)


if __name__ == "__main__":
    main()
