# AI-assisted (Claude): do the networks use the light curve far from the dip, and which clear dips do they miss? 17 Dec 2026.
"""The reason for the transformer was: one dip has no second dip to compare with, so the network must judge it against the rest of the
window. The ablation (run 10/12) showed that the transformer helps a little; this script tests the REASON directly.

Part 1, context. Around the dip everything stays as it is; farther away than 6, 12, 24 or 48 hours the points are put in random order
(same values, no order). Empty windows get the same treatment around their strongest box-shaped dip, so the question is always "is THIS
dip a transit?". The threshold (1% of empty windows pass) is set again for every distance. No network is trained.
Rules, written before any score was seen (main distance: 12 hours; ranges = test stars drawn again, 95%):
  1. "TransitUNet uses the context" only if the loss of findable recall is above zero over the whole range.
  2. "The transformer is what uses it" only if TransitUNet loses more than the equally big network without transformer, range above zero.
  3. "The lead over AstroNet comes from context" only if TransitUNet loses more than AstroNet, range above zero.
A limit of the test: shuffled light does not exist in the training data, so a loss can partly be surprise; that is why only differences
between networks (2 and 3) say something about the architecture.
Control, added AFTER the first scores were seen: the far parts are not shuffled but reversed in time (12 hours). That makes the same seams
but keeps the waves of the star. "Real use of the context" needs the control to lose much less than the shuffling.

Part 2, missed dips. Only information: what do the findable transits (signal-to-noise ratio >= 7) that are missed have in common?

Usage (CPU, ~30-60 min the first time, scores are cached):
    python scripts/41_context_use.py --cache data/processed/context_use.npz --md results/context_use_<date>.md --fig results/context_use_<date>.png
"""
import argparse
import glob
import importlib.util
import json
from pathlib import Path

import numpy as np

from transit_hunter.context_use import dip_features, effects, reverse_far, shuffle_far, strongest_dip, surviving_depth
from transit_hunter.metrics import FINDABLE_SNR

_spec = importlib.util.spec_from_file_location("star_bootstrap", Path(__file__).with_name("27_star_bootstrap.py"))
_boot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_boot)
K = "results/kaggle/"
GROUPS = {                                        # key: (name in the report, runs)
    "unet": ("TransitUNet", K + "2026-12-02/outputs/unet_detloc_s*"),
    "notrans": ("the same size without transformer", K + "2026-12-15/outputs/unet_detloc_notrans_wide_s*"),
    "unet_inv": ("TransitUNet, final training", K + "2026-12-15/outputs/unet_detloc_inv_s*"),
    "astro_inv": ("AstroNet, final training", K + "2026-12-16/outputs/astronet_norm_inv_s*"),
}
HOURS = (None, 48, 24, 12, 6)                     # None = the whole light curve as it is
MAIN = HOURS.index(12)
FEATURES = {"log_snr": "signal-to-noise ratio (x2)", "log_dur": "length of the dip (x2)", "b": "grazing path (impact parameter)",
            "log_slow": "slow noise of the star", "depth_left": "share of the depth that is left", "missing": "missing points in the dip",
            "log_edge": "distance to the window's edge"}


def models(key):
    """The 5 trained networks of one group: (folder, network)."""
    import torch

    from transit_hunter.model import build_model
    runs = sorted(r for r in glob.glob(GROUPS[key][1]) if (Path(r) / "model.pt").exists())
    if len(runs) != 5:
        raise SystemExit(f"{key}: {len(runs)} models instead of 5")
    for run in runs:
        ck = torch.load(Path(run) / "model.pt", map_location="cpu")
        m = build_model(ck["model"], **ck["model_kw"])
        m.load_state_dict(ck["state_dict"])
        yield run, m.eval()


def test_windows():
    """The fixed test set of train.py as arrays, and the index of the dip in every window."""
    import torch
    from torch.utils.data import DataLoader

    from transit_hunter.config import CATALOG_DIR, LC_DIR, PipelineConfig
    from transit_hunter.train import eval_datasets, load_splits

    cfg = PipelineConfig()
    splits, star_table, toi = load_splits(LC_DIR, CATALOG_DIR)
    ds = eval_datasets({**splits, "val": splits["val"][:1]}, cfg, star_table, toi)[1]
    b = [x for x in DataLoader(ds, batch_size=256, shuffle=False)]
    x, y, snr, mask, par, sigma = (torch.cat([d[k] for d in b]).numpy() for k in ("x", "y", "snr", "mask", "params", "sigma"))
    tic = np.array([ds._tics[li] for li, _ in ds.index])
    centre = np.array([round(p[2] * (cfg.window - 1)) if t > 0.5 else strongest_dip(xi[0], cfg.cadence_days) for xi, t, p in zip(x, y, par)])
    return x, y, snr, mask, par, sigma, tic, centre, 60 / cfg.cadence_min


def score_control(log=print) -> dict:
    """Scores of every network with the far parts reversed in time instead of shuffled, at the main distance."""
    import torch
    x, _, _, _, _, _, _, centre, per_hour = test_windows()
    z = x.copy()
    for i in range(len(z)):
        z[i, 0] = reverse_far(x[i, 0], x[i, 1], centre[i], int(HOURS[MAIN] * per_hour))
    z, out = torch.from_numpy(z), {}
    with torch.no_grad():
        for key in GROUPS:
            out[f"c_{key}"] = np.stack([torch.cat([m(c)["window"] for c in z.split(256)]).numpy() for _, m in models(key)])
            log("control", key, flush=True)
    return out


def score_cleaning(d: dict, days=(2.0, 3.0, 4.0)) -> dict:
    """For every findable transit: the share of the dip that survives our cleaning with a running median of 2 (ours), 3 and 4 days, and the
    mean depth over the dip as a share of its deepest point (a dip is not a box)."""
    from dataclasses import replace

    from transit_hunter.config import CATALOG_DIR, LC_DIR, PipelineConfig
    from transit_hunter.inject import inject
    from transit_hunter.train import eval_datasets, load_splits
    splits, star_table, toi = load_splits(LC_DIR, CATALOG_DIR)
    ds = eval_datasets({**splits, "val": splits["val"][:1]}, PipelineConfig(), star_table, toi)[1]
    clear = np.flatnonzero((d["y"] > 0.5) & (d["snr"] >= FINDABLE_SNR))
    survive, shape = np.full((len(days), len(d["y"])), np.nan), np.full(len(d["y"]), np.nan)
    for k, n_days in enumerate(days):
        ds.cfg = cfg = replace(PipelineConfig(), detrend_window_days=n_days)
        lo, hi = cfg.pad, cfg.pad + cfg.window
        for i in clear:
            g = ds.get_numpy(i)
            p, (li, start) = g["transit"], ds.index[i]
            t, f = (v[start:start + cfg.context] for v in ds._lcs[li])
            put_in = (1 - inject(t, np.ones(t.size), p, exp_time_days=cfg.cadence_days)[0])[lo:hi]
            a, b = (ds._render(t, f, q, None, None, lo, hi)[0] for q in (p, None))
            survive[k, i] = surviving_depth(a, b, put_in, g["mask"])
            shape[i] = put_in[g["mask"] > 0.5].mean() / g["params"][0]
    return dict(survive=survive, shape=shape)


def score(log=print) -> dict:
    import torch
    x, y, snr, mask, par, sigma, tic, centre, per_hour = test_windows()
    log(len(y), "windows", flush=True)
    sets = []
    for h in HOURS:
        rng = np.random.default_rng(41)
        z = x.copy()
        for i in range(len(z)):
            z[i, 0] = shuffle_far(x[i, 0], x[i, 1], centre[i], None if h is None else int(h * per_hour), rng)
        sets.append(torch.from_numpy(z))
    out = dict(y=y, snr=snr, tic=tic, centre=centre)
    keys = ("slow_noise", "depth_left", "missing", "edge")
    feat = np.full((len(y), len(keys)), np.nan)
    for i in np.flatnonzero((y > 0.5) & (snr >= FINDABLE_SNR)):
        f = dip_features(x[i, 0], x[i, 1], mask[i], par[i][0] / sigma[i])
        feat[i] = [f[k] for k in keys]
    out.update({k: feat[:, j] for j, k in enumerate(keys)}, dur=par[:, 1], b=par[:, 4])
    neg, clear = y < 0.5, (y > 0.5) & (snr >= FINDABLE_SNR)
    for key in GROUPS:
        rows = []
        for run, m in models(key):
            with torch.no_grad():
                s = np.stack([torch.cat([m(c)["window"] for c in z.split(256)]).numpy() for z in sets])
            mine = float((s[0][clear] > np.quantile(s[0][neg], 0.99)).mean())
            saved = json.loads((Path(run) / "metrics.json").read_text())["test"]["recall_at_1pct_fpr_findable"]
            log(f"{Path(run).name}: findable recall {mine:.4f} (Kaggle {saved:.4f})", flush=True)
            if abs(mine - saved) > 0.01:
                raise SystemExit("the local test set does not match the one used on Kaggle")
            rows.append(s)
        out[f"s_{key}"] = np.stack(rows)                   # [networks, distances, windows]
    return out


def context_table(scores: dict, y, snr, tic, n_boot: int, seed: int = 0) -> tuple[dict, dict]:
    """(recall of every group at every distance, [draws, distances] of it when the test stars are drawn again)."""
    y = np.asarray(y) > 0.5
    pos, neg = np.flatnonzero(y & (np.asarray(snr) >= FINDABLE_SNR)), np.flatnonzero(~y)
    stars, idx = np.unique(tic, return_inverse=True)
    rng = np.random.default_rng(seed)

    def rec(w):
        return {g: np.array([np.mean([_boot.recall(s[net, h], w[idx[pos]], w[idx[neg]], pos, neg) for net in range(s.shape[0])])
                             for h in range(s.shape[1])]) for g, s in scores.items()}
    base = rec(np.ones(len(stars), int))
    draws = [rec(np.bincount(rng.integers(0, len(stars), len(stars)), minlength=len(stars))) for _ in range(n_boot)]
    return base, {g: np.stack([d[g] for d in draws]) for g in scores}


def found_share(s, y):
    """Share of the networks that find each window at 1% false alarms (whole light curve)."""
    return np.mean([z[0] > np.quantile(z[0][y < 0.5], 0.99) for z in s], 0)


def figure(base, draws, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft = "#191919", "#666666"
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=150, sharey=True)
    cols = [0, len(HOURS), MAIN]                    # untouched, control, shuffled
    xs, labels = np.arange(3), ["untouched", "far part\nreversed (control)", "far part\nshuffled"]
    for ax, pair, title in zip(axes, (("unet", "notrans"), ("unet_inv", "astro_inv")),
                               ("With and without the transformer", "Final training: against AstroNet")):
        for g, c, mk in zip(pair, ("#2a78d6", "#d9622b"), ("o", "s")):
            r, (lo, hi) = 100 * base[g][cols], 100 * np.percentile(draws[g][:, cols], [2.5, 97.5], axis=0)
            ax.fill_between(xs, lo, hi, color=c, alpha=0.10, lw=0)
            ax.plot(xs, r, color=c, lw=2, marker=mk, ms=7, mec="white", mew=1.2, label=GROUPS[g][0])
        ax.set_xticks(xs, labels)
        ax.set(xlim=(-0.25, 2.25), ylim=(40, 100))
        ax.set_xlabel("light curve farther than 12 hours from the dip", color=soft, fontsize=8.5)
        ax.set_title(title, fontsize=10, color=ink, loc="left")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(colors=soft, labelsize=8.5, length=0)
        ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    axes[0].set_ylabel("clear transits found at 1% false alarms (%)", color=soft, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--md", type=Path, required=True)
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args(argv)
    if not a.cache.exists():
        np.savez_compressed(a.cache, **score())
    d = dict(np.load(a.cache))
    if f"c_{next(iter(GROUPS))}" not in d:
        d.update(score_control())
        np.savez_compressed(a.cache, **d)
    if "survive" not in d:
        d.update(score_cleaning(d))
        np.savez_compressed(a.cache, **d)
    y, snr, tic = d["y"], d["snr"], d["tic"]
    d["depth_left"] = d["depth_left"] / d["shape"]         # against the mean depth that was put in, not the deepest point
    S = {g: d[f"s_{g}"] for g in GROUPS}
    n_h = len(HOURS)                       # the control is scored as one more column behind the distances
    full_b, full_d = context_table({g: np.concatenate([S[g], d[f"c_{g}"][:, None]], 1) for g in GROUPS}, y, snr, tic, a.n_boot)
    base, draws = {g: v[:n_h] for g, v in full_b.items()}, {g: v[:, :n_h] for g, v in full_d.items()}
    loss = {g: base[g][0] - base[g] for g in GROUPS}
    loss_d = {g: draws[g][:, :1] - draws[g] for g in GROUPS}

    def rng(v, dr):
        lo, hi = np.percentile(dr, [2.5, 97.5])
        return f"{100 * v:+.1f} | {100 * lo:+.1f} to {100 * hi:+.1f}"
    clear = (y > 0.5) & (snr >= FINDABLE_SNR)
    L = [f"# Do the networks use the context, and which clear dips do they miss? ({a.md.stem[-10:]})", "",
         "AI-assisted (Claude), `scripts/41_context_use.py`. The rules are in the script's header, written before the scores were seen.", "",
         f"{len(np.unique(tic))} test stars, {int(clear.sum())} findable artificial transits (signal-to-noise ratio >= 7), {int((y < 0.5).sum()):,} empty windows, "
         "5 trainings per network.", "", "## Part 1: the order of the light curve far from the dip is destroyed", "",
         "| Findable transits found (1% false alarms) | " + " | ".join("everything as it is" if h is None else f"order kept within {h} h" for h in HOURS) + " |",
         "|---" * (len(HOURS) + 1) + "|"]
    L += [f"| {GROUPS[g][0]} | " + " | ".join(f"{100 * r:.1f}%" for r in base[g]) + " |" for g in GROUPS]
    L += ["", f"![Context]({a.fig.name})", "", "Loss when only the order within 12 hours is kept (points):", "", "| | loss | 95% range |", "|---|---|---|"]
    L += [f"| {GROUPS[g][0]} | {rng(loss[g][MAIN], loss_d[g][:, MAIN])} |" for g in GROUPS]
    for p, q in (("unet", "notrans"), ("unet_inv", "astro_inv")):
        L.append(f"| {GROUPS[p][0]} loses more than {GROUPS[q][0]} by | {rng(loss[p][MAIN] - loss[q][MAIN], loss_d[p][:, MAIN] - loss_d[q][:, MAIN])} |")
    L += ["", "Control: beyond 12 hours the light curve is reversed in time instead of shuffled (same seams, the waves of the star survive):", "",
          "| | found | loss | 95% range | shuffling loses more by | 95% range |", "|---|---|---|---|---|---|"]
    for g in GROUPS:
        c, cd = full_b[g][0] - full_b[g][n_h], full_d[g][:, 0] - full_d[g][:, n_h]
        L.append(f"| {GROUPS[g][0]} | {100 * full_b[g][n_h]:.1f}% | {rng(c, cd)} | {rng(loss[g][MAIN] - c, loss_d[g][:, MAIN] - cd)} |")
    net = {g: full_b[g][n_h] - full_b[g][MAIN] for g in GROUPS}             # shuffled against reversed: the part that is not surprise
    net_d = {g: full_d[g][:, n_h] - full_d[g][:, MAIN] for g in GROUPS}
    L += ["", "| Loss beyond the control | points | 95% range |", "|---|---|---|"]
    for p, q in (("unet", "notrans"), ("unet_inv", "astro_inv")):
        L.append(f"| {GROUPS[p][0]} minus {GROUPS[q][0]} | {rng(net[p] - net[q], net_d[p] - net_d[q])} |")
    L += ["", "Empty windows that pass the threshold of the untouched light curves, after the far points are shuffled (1.0% before):", "",
          "| | " + " | ".join(f"within {h} h" for h in HOURS[1:]) + " |", "|---" * len(HOURS) + "|"]
    for g in GROUPS:
        thr = [np.quantile(s[0][y < 0.5], 0.99) for s in S[g]]
        L.append(f"| {GROUPS[g][0]} | " + " | ".join(f"{100 * np.mean([(s[h][y < 0.5] > t).mean() for s, t in zip(S[g], thr)]):.1f}%"
                                                      for h in range(1, len(HOURS))) + " |")

    # part 2
    X = np.column_stack([np.log2(snr), np.log2(np.maximum(d["dur"], 1e-3)), d["b"], np.log2(d["slow_noise"]), d["depth_left"], d["missing"],
                         np.log2(np.maximum(d["edge"], 1))])
    use = clear & np.isfinite(X).all(1)
    Z = (X[use] - X[use].mean(0)) / X[use].std(0)
    shares = {g: found_share(S[g], y) for g in ("unet_inv", "astro_inv")}
    L += ["", "## Part 2: what do the missed clear dips have in common?", "",
          f"{int(use.sum())} of {int(clear.sum())} findable transits can be measured. Final training, whole light curve. Change of the odds of being found when one "
          "property grows by one standard deviation and the others stay the same (above 1 = easier to find; 95% range over stars):", "",
          "| Property | TransitUNet | AstroNet |", "|---|---|---|"]
    eff = {g: effects(Z, shares[g][use], tic[use], a.n_boot) for g in shares}
    for j, name in enumerate(FEATURES.values()):
        L.append(f"| {name.replace(' (x2)', '')} | " + " | ".join("x{:.2f} ({:.2f} to {:.2f})".format(*np.exp(eff[g][j])) for g in shares) + " |")
    L += ["", "The same without a model: share found, in thirds of each property, only dips with a signal-to-noise ratio of 7 to 10:", "",
          "| Property | thirds at | TransitUNet low / middle / high | AstroNet low / middle / high |", "|---|---|---|---|"]
    band = use & (snr < 10)
    raw = {"length (hours)": d["dur"] * 24, "impact parameter": d["b"], "slow noise (1 = white)": d["slow_noise"], "share of the depth left": d["depth_left"]}
    for name, v in raw.items():
        q = np.quantile(v[band], [1 / 3, 2 / 3])
        t = np.digitize(v, q)
        L.append(f"| {name} | {q[0]:.2f}, {q[1]:.2f} | " + " | ".join(" / ".join(f"{100 * shares[g][band & (t == k)].mean():.0f}%" for k in range(3)) for g in shares) + " |")
    missed = use & (shares["unet_inv"] < 0.5)
    real = snr * d["depth_left"] / np.maximum(d["slow_noise"], 1)
    L += ["", f"Missed by most of the 5 TransitUNets: {int(missed.sum())} of {int(use.sum())}. With the depth that is really left and the star's own slow noise counted, "
          f"{100 * (real[missed] < 7).mean():.0f}% of them have a signal-to-noise ratio below 7, against {100 * (real[use & ~missed] < 7).mean():.0f}% of the found ones "
          f"(median {np.median(real[missed]):.1f} against {np.median(real[use & ~missed]):.1f})."]
    L += ["", "What our cleaning removes (the same light curve cleaned with and without the planet, so no noise in this number; medians):", "",
          "| Running median | dip left, missed ones | dip left, found ones |", "|---|---|---|"]
    L += [f"| {n} days{' (ours)' if n == 2 else ''} | {100 * np.nanmedian(v[missed]):.0f}% | {100 * np.nanmedian(v[use & ~missed]):.0f}% |" for n, v in zip((2, 3, 4), d["survive"])]
    L += ["", f"Measured depth, noise included: {100 * np.median(d['depth_left'][missed]):.0f}% of the true one for the missed dips, {100 * np.median(d['depth_left'][use & ~missed]):.0f}% for the found ones. "
          f"More than a fifth of the dip's points are missing in {100 * (d['missing'][missed] > 0.2).mean():.0f}% of the missed dips and {100 * (d['missing'][use & ~missed] > 0.2).mean():.0f}% of the found ones.", ""]
    both = use & (shares["astro_inv"] < 0.5) & missed
    L += [f"Of those {int(missed.sum())}, AstroNet misses {int(both.sum())} too."]
    a.md.write_text("\n".join(L) + "\n", encoding="utf-8")
    figure(full_b, full_d, a.fig)
    print("\n".join(L))


if __name__ == "__main__":
    main()
