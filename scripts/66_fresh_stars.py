# AI-assisted (Claude): do the main results hold on stars that no training, tuning or comparison ever used? 26 Dec 2026.
"""Why: every comparison since 29 Nov (about 20 runs) used the same test split: 1,184 stars, 501 clear transits. Choosing between
versions on one test set makes the chosen one look better than it is. This is the one-time check on other stars.

RULES, written before any score was computed (26 Dec 2026):
- Stars: clean M dwarfs of sectors 25-30, 73-98 and 109 that are NOT in the main list (data/catalogs/mdwarf_targets.csv), so no
  network, validation set or test split ever contained them. A star flagged in ANY of these sectors is left out. One light curve per
  star, 8,000 stars, both drawn with seed 2026. Sectors 31-36 stay untouched for the next search.
- Same windows, transits and settings as the normal test (PipelineConfig defaults), injection seed 2026. All networks see the same windows.
- MAIN QUESTION: `detector` (unet_detloc_inv) minus `astronet` (astronet_norm_inv), findable recall at 1% false alarms, mean of 5
  seeds. The lead is CONFIRMED if the 95% range (stars and seeds drawn again, 2,000 times) lies above zero.
- SECOND QUESTION: does the transformer help? `plain` (unet_detloc) minus `no_transformer_wide` (equally big). Same criterion.
- Everything else is description. No setting is changed because of this test, and it is not repeated with other stars or seeds.

Usage (from the project folder; private scores in results/candidates/fresh_stars/):
    python scripts/66_fresh_stars.py --windows                 build the windows once
    python scripts/66_fresh_stars.py --score --part 0/2        one of 2 parallel parts (safe to start again)
    python scripts/66_fresh_stars.py --box                     the box search on the same windows
    python scripts/66_fresh_stars.py --report --md results/fresh_stars_2026-12-26.md
"""
import argparse
import glob
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.config import CATALOG_DIR, LC_DIR, RESULTS_DIR, PipelineConfig
from transit_hunter.metrics import FINDABLE_SNR

SECTORS = [*range(25, 31), *range(73, 99), 109]
N_STARS, SEED = 8000, 2026
K = "results/kaggle/"
GROUPS = {
    "detector": K + "2026-12-15/outputs/unet_detloc_inv_s*",
    "astronet": K + "2026-12-16/outputs/astronet_norm_inv_s*",
    "detector_noise": K + "2026-12-19/outputs/unet_detloc_noise_s?",
    "detector_two10": K + "2026-12-24/outputs/unet_detloc_noise_two10_s?",
    "plain": K + "2026-12-02/outputs/unet_detloc_s?",
    "no_transformer_wide": K + "2026-12-15/outputs/unet_detloc_notrans_wide_s?",
    "no_transformer": K + "2026-12-15/outputs/unet_detloc_notrans_s?",
}
OUT = RESULTS_DIR / "candidates" / "fresh_stars"
BINS = (0, 4, 6, 8, 10, 15, 25, np.inf)


def choose(tables: dict, main_tics: set, n: int = N_STARS, seed: int = SEED) -> pd.DataFrame:
    """tables: sector -> its target list. One random (tic, sector) row for each of n random never-used clean stars."""
    from transit_hunter.targets import FLAG_COLUMNS
    t = pd.concat([d.assign(sector=s) for s, d in tables.items()], ignore_index=True)
    bad = set(t.loc[t[FLAG_COLUMNS].astype(bool).any(axis=1), "tic"])
    t = t[~t["tic"].isin(bad | set(main_tics))].sort_values(["tic", "sector"])
    one = t.sample(frac=1, random_state=seed).drop_duplicates("tic").sort_values("tic")
    return one.sample(min(n, len(one)), random_state=seed).sort_values("tic").reset_index(drop=True)


def runs() -> list[tuple[str, Path]]:
    out = []
    for name, pattern in GROUPS.items():
        found = [Path(d) for d in sorted(glob.glob(pattern)) if (Path(d) / "model.pt").exists()]
        if len(found) != 5:
            raise SystemExit(f"{name}: 5 networks expected, {len(found)} found")
        out += [(name, d) for d in found]
    return out


def make_windows():
    import torch
    from torch.utils.data import DataLoader

    from transit_hunter.catalog import load_toi_table
    from transit_hunter.dataset import InjectionDataset
    from transit_hunter.targets import load_targets
    tables = {s: load_targets(CATALOG_DIR.with_name(f"catalogs_s{s:03d}") / "mdwarf_targets.csv") for s in SECTORS}
    main_tics = set(load_targets(CATALOG_DIR / "mdwarf_targets.csv")["tic"])
    pick = choose(tables, main_tics)
    # sectors 89-98 were moved into lc_older when they were merged
    paths, lost = [], 0
    for r in pick.itertuples():
        name = f"TIC{r.tic}_S{r.sector:03d}_SPOC.npz"
        hit = [p for p in (LC_DIR.with_name(f"lc_s{r.sector:03d}") / name, LC_DIR.with_name("lc_older") / name) if p.exists()]
        paths += hit[:1]
        lost += not hit
    print(f"{len(pick)} stars, {lost} without a light curve", flush=True)
    if lost > 0.02 * len(pick):
        raise SystemExit("too many light curves are missing: check the file names")
    ds = InjectionDataset(paths, PipelineConfig(), toi_table=load_toi_table(CATALOG_DIR / "exofop_toi.csv"), deterministic=True,
                          seed=SEED, star_table=pick[["tic", "radius", "mass"]])
    parts = list(DataLoader(ds, batch_size=256, shuffle=False))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "windows.npz", tic=np.array([ds._tics[li] for li, _ in ds.index]),
             **{k: torch.cat([b[k] for b in parts]).numpy() for k in ("x", "y", "snr", "sigma")})
    print(f"{len(ds)} windows of {len(set(ds._tics))} stars", flush=True)


def score(part: str, threads: int):
    import torch

    from transit_hunter.model import build_model
    torch.set_num_threads(threads)
    i, n = map(int, part.split("/"))
    z = np.load(OUT / "windows.npz")
    x, sigma = torch.from_numpy(z["x"]), torch.from_numpy(z["sigma"])
    for name, d in runs()[i::n]:
        f = OUT / f"{name}__{d.name}.npy"
        if f.exists():
            continue
        ck = torch.load(d / "model.pt", map_location="cpu")
        m = build_model(ck["model"], **ck["model_kw"])
        m.load_state_dict(ck["state_dict"])
        m.eval()
        with torch.no_grad():
            s = torch.cat([m(x[j:j + 256], sigma[j:j + 256])["window"].float() for j in range(0, len(x), 256)]).numpy()
        np.save(f, s)
        print(d.name, "done", flush=True)


def box():
    from transit_hunter.baseline import box_search, default_durations
    x = np.load(OUT / "windows.npz")["x"][:, 0]
    durations = default_durations(PipelineConfig().cadence_days)
    np.save(OUT / "box.npy", np.array([box_search(w, durations)[0] for w in x]))


def recall_by_snr(scores, y, snr) -> list[float]:
    """Share found at 1% false alarms per SNR bin, mean over the networks (rows of scores)."""
    thr = np.quantile(scores[:, ~y], 0.99, axis=1, keepdims=True)
    hit = scores > thr
    return [float(hit[:, y & (snr >= lo) & (snr < hi)].mean()) for lo, hi in zip(BINS[:-1], BINS[1:])]


def report(md: str):
    spec = importlib.util.spec_from_file_location("boot", Path(__file__).with_name("27_star_bootstrap.py"))
    boot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(boot)
    z = np.load(OUT / "windows.npz")
    y, snr, tic = z["y"] > 0.5, z["snr"], z["tic"]
    s = {}
    for name, d in runs():
        s.setdefault(name, []).append(np.load(OUT / f"{name}__{d.name}.npy"))
    s = {k: np.stack(v) for k, v in s.items()}
    s["box"] = np.load(OUT / "box.npy")[None]
    n_pos, n_neg = int((y & (snr >= FINDABLE_SNR)).sum()), int((~y).sum())
    lines = ["# The main results on stars never used before (26 Dec 2026)", "",
             "AI-assisted (Claude), made by `scripts/66_fresh_stars.py`; the rules at the top of that file were written before any score.", "",
             f"{len(np.unique(tic)):,} clean M dwarfs of sectors 25-30, 73-98 and 109, {len(y):,} windows, {n_pos:,} clear artificial transits "
             f"(SNR >= {FINDABLE_SNR:.0f}), {n_neg:,} empty windows.", "",
             "| Question | first | second | difference | 95% range |", "|---|---|---|---|---|"]
    pairs = [("**Main:** detector against AstroNet", "astronet", "detector"),
             ("**Second:** with against without transformer, same size", "no_transformer_wide", "plain"),
             ("with against without transformer (smaller)", "no_transformer", "plain"),
             ("physics head told the noise against not", "detector", "detector_noise"),
             ("two-transit training against run 20's", "detector_noise", "detector_two10"),
             ("detector against box search", "box", "detector")]
    for label, ref, new in pairs:
        t = boot.star_bootstrap({ref: s[ref], new: s[new]}, y, snr, tic)
        r, d, lo, hi, _ = t[new]
        lines.append(f"| {label} | {r:.3f} | {t[ref][0]:.3f} | {d:+.3f} | {lo:+.3f} to {hi:+.3f} |")
    lines += ["", "Share found at 1% false alarms, by strength of the dip (SNR):", "",
              "| SNR | n | " + " | ".join(s) + " |", "|---" * (len(s) + 2) + "|"]
    by = {k: recall_by_snr(v, y, snr) for k, v in s.items()}
    for j, (lo, hi) in enumerate(zip(BINS[:-1], BINS[1:])):
        lines.append(f"| {lo}-{hi} | {int((y & (snr >= lo) & (snr < hi)).sum())} | " + " | ".join(f"{by[k][j]:.3f}" for k in s) + " |")
    text = "\n".join(lines) + "\n"
    Path(md).write_text(text, encoding="utf-8")
    each = {k: [[round(r, 4) for r in recall_by_snr(v[i:i + 1], y, snr)] for i in range(len(v))] for k, v in s.items()}
    Path(md).with_suffix(".json").write_text(json.dumps({          # the curves of the poster: one list per network
        "bins": [f"{lo}-{hi}" for lo, hi in zip(BINS[:-2], BINS[1:-1])] + [f"> {BINS[-2]}"], **each}), encoding="utf-8")
    print(text)


def main(argv=None):
    ap = argparse.ArgumentParser()
    for f in ("windows", "score", "box", "report"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--md", default="results/fresh_stars_2026-12-26.md")
    a = ap.parse_args(argv)
    if a.windows:
        make_windows()
    if a.score:
        score(a.part, a.threads)
    if a.box:
        box()
    if a.report:
        report(a.md)


if __name__ == "__main__":
    main()
