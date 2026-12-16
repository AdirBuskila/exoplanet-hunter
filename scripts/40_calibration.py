# AI-assisted (Claude): ensemble and calibration of the final detector and the strongest baseline. Daily task, 16 Dec 2026.
"""Questions (and rules, written before any score was seen):
1. Does averaging 5 trainings (an ensemble) find more? "Yes" only if the 95% range of the gain over the mean single network,
   with the test STARS drawn again, lies above zero. The report's main comparison stays single network against single network.
2. Is our lead over AstroNet the same between the two ensembles?
3. Are the probabilities honest? One temperature per network, fitted on the validation stars only. "Honest" = the calibration error
   (ECE) on the test stars is not above the 95th percentile of what a perfect model would show by luck.
4. What is a high score worth in the real search, where transits are rare?

Usage (CPU, roughly 20-30 minutes, scores are cached):
    python scripts/40_calibration.py --detector "results/kaggle/2026-12-15/outputs/unet_detloc_inv_s*" \
        --baseline "results/kaggle/2026-12-16/outputs/astronet_norm_inv_s*" --cache data/processed/calibration_scores.npz \
        --md results/calibration_<date>.md --fig results/calibration_<date>.png --base-rate 0.006
"""
import argparse
import glob
import importlib.util
import json
from pathlib import Path

import numpy as np

from transit_hunter.calibration import (ece_if_perfect, ensemble_prob, precision, reliability_table, shift_prior, sigmoid)
from transit_hunter.metrics import FINDABLE_SNR, ece, fit_temperature

_spec = importlib.util.spec_from_file_location("star_bootstrap", Path(__file__).with_name("27_star_bootstrap.py"))
_boot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_boot)
NAMES = ("TransitUNet", "AstroNet")
MIN_BIN = 30            # the figure leaves out bins with fewer windows (the table keeps them)


def score(groups: dict, log=print) -> dict:
    """Window logits of every model on the fixed validation, test and upside-down sets of train.py."""
    import torch
    from torch.utils.data import DataLoader

    from transit_hunter.config import CATALOG_DIR, LC_DIR, PipelineConfig
    from transit_hunter.model import build_model
    from transit_hunter.train import eval_datasets, inverted_dataset, load_splits, predict

    cfg = PipelineConfig()
    splits, star_table, toi = load_splits(LC_DIR, CATALOG_DIR)
    val, test, _ = eval_datasets(splits, cfg, star_table, toi)
    sets = dict(val=val, test=test, flipped=inverted_dataset(splits, cfg, star_table, toi))
    batches = {k: list(DataLoader(d, batch_size=256, shuffle=False)) for k, d in sets.items()}
    out = {f"tic_{k}": np.array([d._tics[li] for li, _ in d.index]) for k, d in sets.items()}
    log({k: len(d) for k, d in sets.items()})
    for name, runs in groups.items():
        rows = {k: [] for k in sets}
        for run in runs:
            ck = torch.load(Path(run) / "model.pt", map_location="cpu")
            m = build_model(ck["model"], **ck["model_kw"])
            m.load_state_dict(ck["state_dict"])
            for k in sets:
                p = predict(m, batches[k], torch.device("cpu"), amp=False)
                rows[k].append(p["logit"])
                out[f"y_{k}"], out[f"snr_{k}"] = p["y"], p["snr"]
            t = rows["test"][-1]
            y, snr = out["y_test"] > 0.5, out["snr_test"]
            mine = float((t[y & (snr >= FINDABLE_SNR)] > np.quantile(t[~y], 0.99)).mean())
            saved = json.loads((Path(run) / "metrics.json").read_text())["test"]["recall_at_1pct_fpr_findable"]
            log(f"{Path(run).name}: findable recall {mine:.4f} (Kaggle {saved:.4f})", flush=True)
            if abs(mine - saved) > 0.01:
                raise SystemExit("the local test set does not match the one used on Kaggle")
        for k in sets:
            out[f"{name}_{k}"] = np.stack(rows[k])
    return out


def star_ranges(scores: dict, pairs, y, snr, tic, n_boot=2000, seed=0):
    """Findable recall at 1% false alarms of each entry (scores: name -> [networks, windows], mean over networks), and the 95% range of
    the differences in `pairs` when the test stars are drawn again. The networks stay fixed."""
    y = np.asarray(y) > 0.5
    pos, neg = np.flatnonzero(y & (np.asarray(snr) >= FINDABLE_SNR)), np.flatnonzero(~y)
    stars, idx = np.unique(tic, return_inverse=True)
    rng = np.random.default_rng(seed)

    def all_recalls(w):
        return {n: np.mean([_boot.recall(r, w[idx[pos]], w[idx[neg]], pos, neg) for r in s]) for n, s in scores.items()}
    base = all_recalls(np.ones(len(stars), int))
    draws = [all_recalls(np.bincount(rng.integers(0, len(stars), len(stars)), minlength=len(stars))) for _ in range(n_boot)]
    diff = {(a, b): (base[a] - base[b], *np.percentile([d[a] - d[b] for d in draws], [2.5, 97.5])) for a, b in pairs}
    return base, diff


def figure(tables: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 5.0), dpi=150)
    ax.plot([0, 1], [0, 1], color="#8a8f98", lw=1, ls="--")
    ax.text(0.14, 0.09, "perfectly honest", color="#6b7078", fontsize=8, rotation=41, rotation_mode="anchor")
    for (name, t), c, mk in zip(tables.items(), ("#2a78d6", "#d9622b"), ("o", "s")):
        x, o, n = (np.array([r[k] for r in t if r["n"] >= MIN_BIN]) for k in ("predicted", "observed", "n"))
        ax.errorbar(x, o, yerr=1.96 * np.sqrt(np.clip(o * (1 - o), 0, None) / n), color=c, marker=mk, ms=5, lw=1.8, elinewidth=1, label=name)
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="probability the networks give", ylabel="share of windows that really have a transit",
           title="Are the probabilities honest? (test stars; bins with 30 or more windows)")
    ax.title.set_fontsize(8.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--md", type=Path, required=True)
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--base-rate", type=float, default=0.006, help="share of the search's windows with a real transit (estimate)")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    groups = {n: sorted(r for r in glob.glob(g) if (Path(r) / "model.pt").exists()) for n, g in zip(NAMES, (a.detector, a.baseline))}
    if not a.cache.exists():
        if not all(groups.values()):
            raise SystemExit("a group has no models")
        np.savez_compressed(a.cache, **score(groups))
    s = dict(np.load(a.cache))
    y, snr, empty = s["y_test"] > 0.5, s["snr_test"], s["y_test"] < 0.5

    entries, probs, single, rows = {}, {}, {}, []
    for n in NAMES:
        temps = [fit_temperature(z, s["y_val"]) for z in s[f"{n}_val"]]
        p_val = ensemble_prob(s[f"{n}_val"], temps)
        z_val = np.log(np.clip(p_val, 1e-9, 1) / np.clip(1 - p_val, 1e-9, 1))
        t_ens = fit_temperature(z_val, s["y_val"])        # averaging makes probabilities more timid: one more temperature
        p_avg = ensemble_prob(s[f"{n}_test"], temps)
        z_avg = np.log(np.clip(p_avg, 1e-9, 1) / np.clip(1 - p_avg, 1e-9, 1))
        probs[n] = sigmoid(z_avg / t_ens)
        single[n] = np.stack([sigmoid(z / t) for z, t in zip(s[f"{n}_test"], temps)])
        entries[f"{n}, one network"], entries[f"{n}, 5 together"] = s[f"{n}_test"], p_avg[None]
        raw = [ece(sigmoid(z), y) for z in s[f"{n}_test"]]
        cal = [ece(p, y) for p in single[n]]
        for label, e, ref in ((f"{n}, one network, as trained", np.mean(raw), [sigmoid(z) for z in s[f"{n}_test"]]),
                              (f"{n}, one network, with temperature", np.mean(cal), single[n]),
                              (f"{n}, 5 together (as the search does)", ece(p_avg, y), [p_avg]),
                              (f"{n}, 5 together, with one more temperature", ece(probs[n], y), [probs[n]])):
            luck = np.mean([ece_if_perfect(p) for p in ref], 0)
            rows.append((label, e, luck[0], luck[1]))
        print(n, "temperatures", np.round(temps, 2), "ensemble", round(t_ens, 2), flush=True)
    entries["both kinds, 10 together"] = np.mean([probs[n] for n in NAMES], 0)[None]
    u1, u5, a1, a5 = list(entries)[:4]
    pairs = [(u5, u1), (a5, a1), (u1, a1), (u5, a5), ("both kinds, 10 together", u5)]
    base, diff = star_ranges(entries, pairs, s["y_test"], snr, s["tic_test"], a.n_boot)

    def rng3(d):
        return f"{100 * d[0]:+.1f} points | {100 * d[1]:+.1f} to {100 * d[2]:+.1f}"
    flipped = {}
    for n in NAMES:
        one = [(f > np.quantile(z[empty], 0.99)).mean() for f, z in zip(s[f"{n}_flipped"], s[f"{n}_test"])]
        temps = [fit_temperature(z, s["y_val"]) for z in s[f"{n}_val"]]
        thr = np.quantile(entries[f"{n}, 5 together"][0][empty], 0.99)
        flipped[f"{n}, one network"] = np.mean(one)
        flipped[f"{n}, 5 together"] = (ensemble_prob(s[f"{n}_flipped"], temps) > thr).mean()
    L = [f"# Ensemble and calibration of the final networks ({a.md.stem[-10:]})", "",
         "AI-assisted (Claude), `scripts/40_calibration.py`. The questions and rules are in the script's header, written before the scores were seen.", "",
         f"Test: {len(np.unique(s['tic_test']))} stars, {y.size:,} windows, half with an artificial transit, {int((y & (snr >= FINDABLE_SNR)).sum())} of them clear "
         f"(signal-to-noise ratio >= 7). Both kinds of network: 5 trainings each, with flipped noise in the training.", "",
         "## Do five networks together find more?", "",
         "| Networks | Clear transits found at 1% false alarms | Flipped noise windows that pass |", "|---|---|---|"]
    L += [f"| {n} | {100 * v:.1f}% | {f'{100 * flipped[n]:.1f}%' if n in flipped else ''} |" for n, v in base.items()]
    L += ["", "| Comparison | Difference | 95% range (test stars drawn again) |", "|---|---|---|"]
    L += [f"| {x} minus {b} | {rng3(d)} |" for (x, b), d in diff.items()]
    L += ["", "## Are the probabilities honest?", "",
          "ECE = average distance between the probability a network gives and the share of windows that really have a transit. A perfect model does not get 0 either.", "",
          "| Networks | ECE | a perfect model gets on average | and at most (95%) | honest? |", "|---|---|---|---|---|"]
    L += [f"| {n} | {e:.3f} | {m:.3f} | {h:.3f} | {'yes' if e <= h else 'no'} |" for n, e, m, h in rows]
    table = reliability_table(entries[u5][0], y)
    L += ["", f"![Reliability]({a.fig.name})", "", "TransitUNet, 5 together, as the search uses them:", "",
          "| Probability given | windows | mean probability | really a transit |", "|---|---|---|---|"]
    L += [f"| {r['lo']:.1f}-{r['hi']:.1f} | {r['n']} | {100 * r['predicted']:.0f}% | {100 * r['observed']:.0f}% |" for r in table]
    L += ["", "## What is a score worth when transits are rare?", "",
          f"In the test half of the windows have a transit. In the real search it is about {100 * a.base_rate:.1f}% (see the reading below).", "",
          "| Score at least | transits found (all strengths) | empty windows that pass | alarms that are real, test mix (50%) | "
          f"alarms that are real at {100 * a.base_rate:.1f}% |", "|---|---|---|---|---|"]
    p = entries[u5][0]
    for c in (0.5, 0.7, 0.9, 0.96):
        tpr, n_f = (p[y] >= c).mean(), int((p[empty] >= c).sum())
        fpr = n_f / empty.sum()
        L.append(f"| {c:g} | {100 * tpr:.1f}% | {n_f} of {int(empty.sum())} | {100 * precision(tpr, fpr, 0.5):.0f}% | {100 * precision(tpr, fpr, a.base_rate):.0f}% |")
    L += ["", "| One window with the score | means, at " + f"{100 * a.base_rate:.1f}% |", "|---|---|"]
    L += [f"| {c:g} | {100 * shift_prior(c, a.base_rate):.1f}% |" for c in (0.5, 0.9, 0.96, 0.99)]
    a.md.write_text("\n".join(L) + "\n", encoding="utf-8")
    figure({n: reliability_table(entries[f"{n}, 5 together"][0], y) for n in NAMES}, a.fig)
    print("\n".join(L))


if __name__ == "__main__":
    main()
