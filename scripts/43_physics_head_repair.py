# AI-assisted (Claude): does the physics head get the depth right once it knows the star's noise level? 17 Dec 2026.
"""Script 42 found that the physics head's depth is useless. Cause: the network sees the light curve divided by its noise, and the head is
never told the noise. Here only the physics head is trained again (CPU, the rest of each network stays frozen), in three versions on
exactly the same training windows:
  old    as it was (the control: is it the missing noise, or just the new training?)
  extra  log(noise) as one more input number
  units  the head names the depth in units of the noise, Rp/Rs follows from the known noise (model.py: depth_in_noise)
Rule, written before any number was seen: the cause is proven and full training with the cure is worth GPU time only if "units" has a
smaller depth error than "old" on the artificial AND on the real transits (up to 9.2 hours), whole 95% range, and its duration error
is not larger by more than 1 point. "extra" is information: will it also work for bright stars, whose noise it never saw?

Usage (CPU, ~25 min the first time; then cached):  python scripts/43_physics_head_repair.py --md results/physics_head_repair_<date>.md
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch

from transit_hunter.config import CATALOG_DIR, DATA, LC_DIR, PipelineConfig
from transit_hunter.metrics import FINDABLE_SNR
from transit_hunter.model import DUR_MAX, DUR_MIN, RP_MAX, RP_MIN, rp_from_noise_units
from transit_hunter.physics_check import compare, head_depth, rel_error

CACHE = DATA / "processed" / "physics_repair.npz"
N_TRAIN, EPOCHS, BATCH, VERSIONS = 40_000, 30, 512, ("old", "extra", "units")
NAMES = {"units": "Depth in noise units (the cure)", "old": "As it was (control)", "extra": "Noise as an extra input"}


def _script(name):
    spec = importlib.util.spec_from_file_location("s" + name[:2], Path(__file__).with_name(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def head_inputs(net, x) -> np.ndarray:
    """What the frozen network hands to its physics head, [windows, features]."""
    got = []
    hook = net.phys_head.register_forward_hook(lambda mod, args, out: got.append(args[0].float()))
    try:
        with torch.no_grad():
            for c in torch.from_numpy(x).split(256):
                net(c)
    finally:
        hook.remove()
    return torch.cat(got).numpy()


def train_windows():
    """Windows of the TRAINING stars, each with an artificial transit, as the network saw them in training (without flares and spots)."""
    from concurrent.futures import ThreadPoolExecutor

    from transit_hunter.dataset import InjectionDataset
    from transit_hunter.train import load_splits
    splits, star_table, toi = load_splits(LC_DIR, CATALOG_DIR)
    ds = InjectionDataset(splits["train"], PipelineConfig(), toi, deterministic=True, seed=43, p_inject=1.0, star_table=star_table)
    pick = np.random.default_rng(43).permutation(len(ds))[:N_TRAIN]
    with ThreadPoolExecutor(8) as pool:
        items = list(pool.map(lambda i: {k: np.asarray(v) for k, v in ds[int(i)].items()}, pick))
    return tuple(np.stack([b[k] for b in items]).astype(np.float32) for k in ("x", "params", "sigma"))


def outputs(head, f, sigma, version):
    raw = head(torch.cat([f, sigma.log().unsqueeze(1)], 1) if version == "extra" else f)
    rp = rp_from_noise_units(raw[:, 0], sigma) if version == "units" else RP_MIN * (RP_MAX / RP_MIN) ** torch.sigmoid(raw[:, 0])
    return dict(rp=rp, b=torch.sigmoid(raw[:, 1]), dur=DUR_MIN * (DUR_MAX / DUR_MIN) ** torch.sigmoid(raw[:, 2]))


def train_head(f, par, sigma, version, seed):
    """Same layers, same parameter loss as losses.py (Rp/Rs, b, duration), a fresh start."""
    torch.manual_seed(seed)
    n = f.shape[1] + (version == "extra")
    head = torch.nn.Sequential(torch.nn.Linear(n, 128), torch.nn.GELU(), torch.nn.Linear(128, 4))
    f, par, sigma = (torch.from_numpy(v) for v in (f, par, sigma))
    steps = EPOCHS * (len(f) // BATCH)
    opt = torch.optim.AdamW(head.parameters(), 2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for _ in range(EPOCHS):
        for i in torch.randperm(len(f))[:len(f) // BATCH * BATCH].split(BATCH):
            o = outputs(head, f[i], sigma[i], version)
            loss = ((o["rp"].log() - par[i, 3].clamp_min(1e-4).log()).abs() + (o["b"] - par[i, 4]).abs()
                    + (o["dur"].log() - par[i, 1].clamp_min(1e-3).log()).abs()).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return head.eval()


def compute() -> dict:
    s38, s41, s42 = (_script(n) for n in ("38_known_single_transits.py", "41_context_use.py", "42_physics_head_check.py"))
    cad = PipelineConfig().cadence_days
    nets = s38.load_models(s41.GROUPS["unet_inv"][1])
    xr, real = s42.real_windows(nets)
    xt, y, snr, _, par, sig, tic, _, _ = s41.test_windows()
    sel = (y > 0.5) & (snr >= FINDABLE_SNR)
    xt, test = xt[sel], dict(dur=par[sel, 1], depth=par[sel, 0], sigma=sig[sel], snr=snr[sel], tic=tic[sel])
    x, par, sigma = train_windows()
    print(len(x), "training windows; clear:", int(sel.sum()), "artificial,", len(xr), "real", flush=True)
    d = {f"{s}_{k}": v for s, t in (("test", test), ("real", real)) for k, v in t.items()}
    res = {}
    for k, (name, net) in enumerate(nets):
        f, ft, fr = head_inputs(net, x), head_inputs(net, xt), head_inputs(net, xr)
        for v in VERSIONS:
            head = train_head(f, par, sigma, v, seed=k)
            for s, g, sg in (("test", ft, test["sigma"]), ("real", fr, real["sigma"])):
                with torch.no_grad():
                    o = {q: w.numpy() for q, w in outputs(head, torch.from_numpy(g), torch.from_numpy(np.asarray(sg, np.float32)), v).items()}
                res.setdefault(f"{s}_{v}_dur", []).append(o["dur"])
                res.setdefault(f"{s}_{v}_depth", []).append(head_depth(o, cad))
        print(name, "done", flush=True)
    return {**d, **{k: np.stack(v) for k, v in res.items()}}


def report(d) -> str:
    clear, short = d["real_snr"] >= FINDABLE_SNR, d["real_dur"] * 24 <= 9.2
    samples = [("Artificial transits of M dwarfs", "test", np.ones(len(d["test_dur"]), bool)), ("Real transits up to 9.2 h", "real", clear & short),
               ("Real transits longer than 9.2 h", "real", clear & ~short)]
    out = ["# Physics head: repaired by telling it the noise level?", "",
           "AI-assisted (Claude), `scripts/43_physics_head_repair.py`. Only the physics head was trained again, on frozen networks (5 final detectors).",
           "Typical error = median of |estimate / truth - 1|; a negative difference means that the cure is better. Tilt = median estimate / truth.", "",
           "| Sample | Quantity | Version | Typical error | 95% range | Cure minus this (points) | 95% range | Tilt |", "|---|---|---|---|---|---|---|---|"]
    for title, s, sel in samples:
        for what in ("depth", "dur"):
            err = {v: rel_error(d[f"{s}_{v}_{what}"][:, sel], d[f"{s}_{what}"][sel]) for v in NAMES}
            for v, r in compare(err, d[f"{s}_tic"][sel]).items():
                tilt = np.median(d[f"{s}_{v}_{what}"][:, sel] / d[f"{s}_{what}"][sel], axis=1).mean()
                out.append(f"| {title} ({sel.sum()}) | {'Depth' if what == 'depth' else 'Duration'} | {NAMES[v]} | {r['error']:.1%} | {r['lo']:.1%} to {r['hi']:.1%} | "
                           + ("| |" if v == "units" else f"{100 * r['diff']:+.1f} | {100 * r['diff_lo']:+.1f} to {100 * r['diff_hi']:+.1f} |") + f" {tilt:.2f} |")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--md")
    a = ap.parse_args(argv)
    if not CACHE.exists():
        np.savez_compressed(CACHE, **compute())
    text = report(dict(np.load(CACHE)))
    print(text)
    if a.md:
        Path(a.md).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
