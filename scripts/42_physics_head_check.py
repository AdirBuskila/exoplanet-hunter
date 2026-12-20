# AI-assisted (Claude): are the physics head's duration, depth and mid-time right on REAL transits, and better than a simple fit? 17 Dec 2026.
"""The physics head is the custom part of our network, but so far its numbers were only checked on artificial transits and never against a
method without a network. No network is trained here; five final detectors (unet_detloc_inv) are read out on
  - the M dwarf test set (artificial transits, the truth is known exactly), and
  - the real known single transits of script 38 (the "truth" is the ExoFOP catalogue, which has errors of its own).

Rules, written before any number was seen. Clear transits only (signal-to-noise ratio >= 7); real ones up to 9.2 hours (the length that 99%
of the training transits stay below). Typical error = median of |estimate / truth - 1| (mid-time: minutes). Ranges: stars drawn again, 95%.
  1. "It works on real transits" only if its duration AND depth errors are smaller than those of a constant guess (the median of the
     artificial test transits), whole range.
  2. "It is better than a simple fit" (strongest box + trapezoid fit) is decided per quantity and per sample, whole range.
  3. Fit started from the physics head: information, not a rule. Longer transits: information, not a rule.

Usage (CPU, ~15 min the first time, then cached):
    python scripts/42_physics_head_check.py --date 2026-12-16 --md results/physics_head_<date>.md
20 Dec: --models "<glob>" reads other networks (e.g. run 20's unet_detloc_noise_s*, whose head needs the star's noise level, which
is now always handed to the networks; the old ones ignore it). Their cache is a file of its own, and their window scores are not
compared with script 38's (those belong to the five final detectors).
"""
import argparse
import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.baseline import default_durations
from transit_hunter.config import DATA, PipelineConfig
from transit_hunter.dataset import load_binned
from transit_hunter.download import lc_path
from transit_hunter.metrics import FINDABLE_SNR
from transit_hunter.physics_check import compare, head_depth, refine_fit, rel_error, simple_fit

FOLDER = DATA / "processed" / "known_transits"
CACHE = DATA / "processed" / "physics_check.npz"
TRAINED_HOURS = 9.2
METHODS = {"head": "Physics head", "fit": "Simple fit (box + trapezoid)", "both": "Fit started from the physics head", "const": "Constant guess"}


def _script(name):
    spec = importlib.util.spec_from_file_location(name[:2], Path(__file__).with_name(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# AI-assisted (Claude), 20 Dec: cache per set of networks
def cache_for(models):
    """The default (five final detectors) keeps its old cache; any other set gets data/processed/physics_check_<folder name>.npz."""
    if not models:
        return CACHE
    name = Path(models.rstrip("*/\\")).name.rstrip("_*") or "models"
    return CACHE.with_name(f"physics_check_{name}.npz")


def real_windows(nets, check_scores=True):
    """Windows of the real transits, rebuilt from script 38's list; stops if the networks do not give the scores saved there."""
    from transit_hunter.search import render_window
    cfg = replace(PipelineConfig(), max_nan_frac=0.25)
    w = pd.read_csv(FOLDER / "windows.csv")
    pos = np.flatnonzero(w["kind"] == "transit")
    w = w.iloc[pos].merge(pd.read_csv(FOLDER / "transits.csv")[["toi", "depth_ppm", "duration_days", "teff", "disposition"]], on="toi", how="left", validate="1:1")
    xs, sig, frac = [], [], []
    for r in w.itertuples():
        time, flux = load_binned(lc_path(r.tic, int(r.sector), out_dir=FOLDER / "lc"), cfg)
        x, s = render_window(flux, int(r.start), cfg)
        a, b = time[r.start + cfg.pad], time[r.start + cfg.pad + cfg.window - 1]
        xs.append(x), sig.append(s), frac.append((r.t0 - a) / (b - a))
    x = np.stack(xs)
    old = np.load(FOLDER / "scores.npz")["scores_TransitUNet"][:, pos]
    _, win = read_heads(nets, x, np.array(sig))
    if check_scores and not np.allclose(win, old, atol=1e-2):
        raise SystemExit(f"scores differ from script 38 (largest difference {np.abs(win - old).max():.3g})")
    return x, dict(dur=w["duration_days"].to_numpy(), depth=w["depth_ppm"].to_numpy() * 1e-6, t0=np.array(frac), sigma=np.array(sig),
                   snr=w["snr"].to_numpy(), tic=w["tic"].to_numpy(), teff=w["teff"].to_numpy(), single=(w["group"] == "single").to_numpy())


def read_heads(nets, x, sigma):
    """Physics head outputs [networks, windows] and window logits. sigma [windows]: noise of one point (relative flux); only
    networks with depth_in_noise use it (20 Dec, AI-assisted (Claude))."""
    import torch
    out, win = {k: [] for k in ("rp", "b", "dur", "t0")}, []
    xs, ss = torch.from_numpy(x).split(256), torch.as_tensor(np.asarray(sigma), dtype=torch.float32).split(256)
    with torch.no_grad():
        for _, m in nets:
            parts = [m(c, s) for c, s in zip(xs, ss)]
            for k in out:
                out[k].append(torch.cat([p["phys"][k] for p in parts]).float().numpy())
            win.append(torch.cat([p["window"] for p in parts]).float().numpy())
    return {k: np.stack(v) for k, v in out.items()}, np.stack(win)


def estimates(nets, x, sigma, cadence: float, log=print) -> dict:
    """duration (days), depth (relative flux) and mid-time (fraction of the window) by every method, [networks or 1, transits]."""
    from concurrent.futures import ThreadPoolExecutor
    span = (x.shape[-1] - 1) * cadence
    ph, _ = read_heads(nets, x, sigma)
    out = {"head_dur": ph["dur"], "head_t0": ph["t0"],
           "head_depth": np.stack([head_depth({k: v[i] for k, v in ph.items()}, cadence) for i in range(len(nets))])}
    durations = default_durations(cadence)
    with ThreadPoolExecutor(8) as pool:
        fit = [list(pool.map(lambda v: simple_fit(v[0], v[1], cadence, durations), x))]
        log("simple fit done", flush=True)
        both = [list(pool.map(lambda i: refine_fit(x[i, 0], x[i, 1], cadence, ph["t0"][k, i] * span, ph["dur"][k, i]), range(len(x))))
                for k in range(len(nets))]
    for name, rows in (("fit", fit), ("both", both)):
        out[f"{name}_dur"] = np.array([[f["dur"] for f in r] for r in rows])
        out[f"{name}_t0"] = np.array([[f["t0"] / span for f in r] for r in rows])
        out[f"{name}_depth"] = np.array([[f["depth"] for f in r] for r in rows]) * sigma
    return out


def compute(models=None) -> dict:
    s38, s41 = _script("38_known_single_transits.py"), _script("41_context_use.py")
    cfg = PipelineConfig()
    nets = s38.load_models(models or s41.GROUPS["unet_inv"][1])
    d = {}
    x, truth = real_windows(nets, check_scores=not models)
    print(len(x), "real transits, scores as in script 38", flush=True)
    d.update({f"real_{k}": v for k, v in {**truth, **estimates(nets, x, truth["sigma"], cfg.cadence_days)}.items()})
    x, y, snr, _, par, sigma, tic, _, _ = s41.test_windows()
    sel = (y > 0.5) & (snr >= FINDABLE_SNR)
    x = x[sel]
    print(len(x), "clear artificial transits", flush=True)
    truth = dict(dur=par[sel, 1], depth=par[sel, 0], t0=par[sel, 2], sigma=sigma[sel], snr=snr[sel], tic=tic[sel])
    d.update({f"test_{k}": v for k, v in {**truth, **estimates(nets, x, truth["sigma"], cfg.cadence_days)}.items()})
    return d


def errors(d, sample: str, sel, what: str, span_min: float) -> dict:
    """name -> [networks, transits] errors of one quantity for the selected transits."""
    true = d[f"{sample}_{what}"][sel]
    out = {}
    for m in METHODS:
        if m == "const":
            if what == "t0":
                continue
            est = np.full((1, len(true)), np.median(d[f"test_{what}"]))
        else:
            est = d[f"{sample}_{m}_{what}"][:, sel]
        out[m] = np.abs(est - true) * span_min if what == "t0" else rel_error(est, true)
    return out


def report(d: dict, date: str) -> str:
    cfg = PipelineConfig()
    span_min = (cfg.window - 1) * cfg.cadence_min
    clear, short = d["real_snr"] >= FINDABLE_SNR, d["real_dur"] * 24 <= TRAINED_HOURS
    samples = [("Artificial transits of M dwarfs", "test", np.ones(len(d["test_dur"]), bool)),
               (f"Real transits up to {TRAINED_HOURS} h", "real", clear & short), (f"Real transits longer than {TRAINED_HOURS} h", "real", clear & ~short)]
    out = ["# Physics head: are its numbers right, also on real transits?", "",
           f"AI-assisted (Claude), `scripts/42_physics_head_check.py`; five final detectors, clear transits (signal-to-noise ratio >= {FINDABLE_SNR:g}); real transits: TOI list of {date}.",
           "Typical error = median of |estimate / truth - 1|, for the mid-time in minutes. A negative difference means that the physics head is better."]
    for title, s, sel in samples:
        out += ["", f"## {title} ({sel.sum()})", "", "| Quantity | Method | Typical error | 95% range | Physics head minus this | 95% range |", "|---|---|---|---|---|---|"]
        for what, label in (("dur", "Duration"), ("depth", "Depth"), ("t0", "Mid-time (min)")):
            f = (lambda v: f"{v:.1f}") if what == "t0" else (lambda v: f"{100 * v:.1f}%")
            g = (lambda v: f"{v:+.1f}") if what == "t0" else (lambda v: f"{100 * v:+.1f}")
            for m, r in compare(errors(d, s, sel, what, span_min), d[f"{s}_tic"][sel]).items():
                out.append(f"| {label} | {METHODS[m]} | {f(r['error'])} | {f(r['lo'])} to {f(r['hi'])} | " + ("| |" if m == "head" else
                           f"{g(r['diff'])} | {g(r['diff_lo'])} to {g(r['diff_hi'])} |"))
    out += ["", "## Too long or too short on average? (median of estimate / truth)", "", "| Sample | Quantity | " + " | ".join(list(METHODS.values())[:3]) + " |", "|---|---|---|---|---|"]
    for title, s, sel in samples:
        for what, label in (("dur", "Duration"), ("depth", "Depth")):
            out.append(f"| {title} | {label} | " + " | ".join(f"{np.median(d[f'{s}_{m}_{what}'][:, sel] / d[f'{s}_{what}'][sel], axis=1).mean():.2f}" for m in ("head", "fit", "both")) + " |")
    out += ["", "## Right dip? (mid-time within half a duration of the truth)", "", "| Sample | " + " | ".join(list(METHODS.values())[:3]) + " |", "|---|---|---|---|"]
    for title, s, sel in samples:
        out.append(f"| {title} | " + " | ".join(
            f"{(np.abs(d[f'{s}_{m}_t0'][:, sel] - d[f'{s}_t0'][sel]) * span_min < d[f'{s}_dur'][sel] * 720).mean():.1%}" for m in ("head", "fit", "both")) + " |")
    out += ["", "## By strength (typical error of the duration)", "", "| Sample | Strength | number | " + " | ".join(list(METHODS.values())[:3]) + " |", "|---|---|---|---|---|---|"]
    for title, s, sel in samples[:2]:
        for lo, hi in ((7, 10), (10, 15), (15, 25), (25, 1e9)):
            b = sel & (d[f"{s}_snr"] >= lo) & (d[f"{s}_snr"] < hi)
            e = errors(d, s, b, "dur", span_min)
            out.append(f"| {title} | " + (f"{lo}-{hi}" if hi < 1e9 else f"> {lo}") + f" | {b.sum()} | " + " | ".join(f"{np.median(e[m], axis=1).mean():.1%}" for m in ("head", "fit", "both")) + " |")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="date of the ExoFOP table that script 38 used")
    ap.add_argument("--md")
    ap.add_argument("--models", help="glob of run folders; default: the five final detectors (unet_detloc_inv)")
    a = ap.parse_args(argv)
    cache = cache_for(a.models)
    if not cache.exists():
        np.savez_compressed(cache, **compute(a.models))
    text = report(dict(np.load(cache)), a.date)
    print(text)
    if a.md:
        Path(a.md).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
