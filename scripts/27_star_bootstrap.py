# AI-assisted (Claude): is a difference between two groups of models bigger than the luck of the test stars? 15 Dec 2026.
"""All seeds of all models are scored on the SAME test windows, so a t-test over seeds says nothing about which stars
happened to be in the test split. This script scores the test split again with the saved models, then draws the test
STARS again with replacement (a star's windows are not independent, so whole stars are drawn), and the seeds of each
group too. Each draw gives one difference in findable recall at 1% false alarms; the middle 95% is the interval.

Usage (CPU, about a minute per model):
    python scripts/27_star_bootstrap.py --group "detloc=results/kaggle/2026-12-02/outputs/unet_detloc_s*" \
        --group "no transformer=results/kaggle/2026-12-15/outputs/unet_detloc_notrans_s*" --cache <scores.npz>
The first group is the reference. Prints Markdown.
--reuse <older cache>: groups with the same name and number of models are read from it instead of scored again (16 Dec).
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

from transit_hunter.metrics import FINDABLE_SNR


def recall(scores, pos_w, neg_w, pos, neg, fpr=0.01):
    """Recall of the windows `pos` at the threshold passed by `fpr` of the windows `neg`, with integer weights."""
    s = scores[neg]
    order = np.argsort(s)
    cum = np.cumsum(neg_w[order])
    thr = s[order][min(np.searchsorted(cum, (1 - fpr) * cum[-1]), s.size - 1)]
    return float((pos_w * (scores[pos] > thr)).sum() / pos_w.sum())


def star_bootstrap(groups: dict, y, snr, tic, n_boot=2000, seed=0) -> dict:
    """groups: name -> scores [models, windows]. Returns name -> (mean recall, difference, low, high, share <= 0)."""
    y, snr = np.asarray(y) > 0.5, np.asarray(snr)
    pos, neg = np.flatnonzero(y & (snr >= FINDABLE_SNR)), np.flatnonzero(~y)
    stars, idx = np.unique(tic, return_inverse=True)
    rng = np.random.default_rng(seed)
    names = list(groups)
    one = np.ones(len(stars), int)
    base = {n: np.mean([recall(s, one[idx[pos]], one[idx[neg]], pos, neg) for s in groups[n]]) for n in names}
    draws = {n: np.empty(n_boot) for n in names}
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, len(stars), len(stars)), minlength=len(stars))
        for n in names:
            members = groups[n][rng.integers(0, len(groups[n]), len(groups[n]))]
            draws[n][b] = np.mean([recall(s, w[idx[pos]], w[idx[neg]], pos, neg) for s in members])
    out = {}
    for n in names:
        d = draws[n] - draws[names[0]]
        out[n] = (base[n], base[n] - base[names[0]], *np.percentile(d, [2.5, 97.5]), float((d <= 0).mean()))
    return out


def score_models(groups: dict, log=print):
    """Window scores of every saved model on the fixed test split; checks them against each run's metrics.json."""
    import torch
    from torch.utils.data import DataLoader

    from transit_hunter.config import CATALOG_DIR, LC_DIR, PipelineConfig
    from transit_hunter.model import build_model
    from transit_hunter.train import load_splits, predict
    from transit_hunter.dataset import InjectionDataset

    splits, star_table, toi = load_splits(LC_DIR, CATALOG_DIR)
    ds = InjectionDataset(splits["test"], PipelineConfig(), seed=123, toi_table=toi, star_table=star_table,
                          deterministic=True)       # the test set of train.eval_datasets
    tic = np.array([ds._tics[li] for li, _ in ds.index])
    batches = list(DataLoader(ds, batch_size=256, shuffle=False))
    res, p = {}, None
    for name, runs in groups.items():
        res[name] = []
        for d in runs:
            ck = torch.load(Path(d) / "model.pt", map_location="cpu")
            m = build_model(ck["model"], **ck["model_kw"])
            m.load_state_dict(ck["state_dict"])
            p = predict(m, batches, torch.device("cpu"), amp=False)
            pos = (p["y"] > 0.5) & (p["snr"] >= FINDABLE_SNR)
            mine = float((p["logit"][pos] > np.quantile(p["logit"][p["y"] < 0.5], 0.99)).mean())
            saved = json.loads((Path(d) / "metrics.json").read_text())["test"]["recall_at_1pct_fpr_findable"]
            log(f"{Path(d).name}: {mine:.4f} (Kaggle {saved:.4f})")
            if abs(mine - saved) > 0.01:
                raise SystemExit("the local test set does not match the one used on Kaggle")
            res[name].append(p["logit"])
        res[name] = np.stack(res[name])
    return res, p["y"], p["snr"], tic


# AI-assisted (Claude), 16 Dec
def split_reuse(groups: dict, old) -> tuple[dict, dict]:
    """(scores found in an older cache, groups that still have to be scored)."""
    have = {n: old[f"scores_{n}"] for n, runs in groups.items()
            if f"scores_{n}" in old and len(old[f"scores_{n}"]) == len(runs)}
    return have, {n: r for n, r in groups.items() if n not in have}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", required=True, help="name=glob of run folders; the first is the reference")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--cache", required=True, help="npz file for the window scores (git-ignored place)")
    ap.add_argument("--reuse", help="cache of an earlier comparison on the same test split")
    a = ap.parse_args(argv)
    groups = {g.split("=", 1)[0]: sorted(r for r in glob.glob(g.split("=", 1)[1]) if (Path(r) / "model.pt").exists())
              for g in a.group}
    if not all(groups.values()):
        raise SystemExit("a group has no models")
    old = dict(np.load(a.reuse)) if a.reuse else {}
    have, todo = split_reuse(groups, old)
    if todo:
        new, y, snr, tic = score_models(todo)
        if have and not (np.array_equal(y, old["y"]) and np.array_equal(tic, old["tic"])):
            raise SystemExit("the older cache was made on another test split")
    else:
        new, y, snr, tic = {}, old["y"], old["snr"], old["tic"]
    scores = {n: have[n] if n in have else new[n] for n in groups}
    np.savez_compressed(a.cache, y=y, snr=snr, tic=tic, **{f"scores_{k}": v for k, v in scores.items()})
    table = star_bootstrap(scores, y, snr, tic, a.n_boot)
    print(f"\n{len(np.unique(tic))} test stars, {int(((y > 0.5) & (snr >= FINDABLE_SNR)).sum())} findable transits, "
          f"{a.n_boot} draws\n\n| group | findable R@1% | difference | 95% interval | share of draws <= 0 |\n|---|---|---|---|---|")
    for i, (n, (r, d, lo, hi, p0)) in enumerate(table.items()):
        print(f"| {n} (n={len(groups[n])}) | {r:.3f} | " + ("reference | | |" if i == 0 else
              f"{d:+.3f} | {lo:+.3f} to {hi:+.3f} | {p0:.3f} |"))


if __name__ == "__main__":
    main()
