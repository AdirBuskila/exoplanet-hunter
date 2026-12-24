# AI-assisted (Claude): does training with two transits per window cure the weakness found by script 60? 24 Dec 2026.
"""Usage:
    for i in 0 1 2 3; do python scripts/63_two_transit_training.py --date <d> --group "one=<runs>/unet_detloc_noise_s?" --part $i/4 & done; wait
    ... the same with --group "two=<runs>/unet_detloc_noise_two_s?"
    python scripts/63_two_transit_training.py --date <d>      seconds: joins the parts and writes results/two_transit_training_<d>.md (counts only)

Script 60: an equal second dip 1-3 days away lowers the chance to find the first one from 61% to 39%. Run 23 trains the recommended detector again with a
second transit in 30% of its transit windows. Both groups of 5 networks search the same light curves, all of stars of the test split, which neither saw in training:
  flipped   every test light curve upside down. Cut of the group = lowest score (steps of 0.01) with at most 0.01 events per light curve, as in the searches.
  planted   one light curve per star, N_STARS stars: an artificial transit of SNR 10-20 and 2-4 hours, alone, and with an equally deep one 1-3 days away.
Rule, written before run 23 started: the cure WORKS if the share of first dips above the group's own cut, with the neighbour, is higher for "two" than for "one" over the
whole 95% range (stars resampled). Whether it is FREE is decided on the normal test (scripts 26 and 27): at most 1 point less than 0.897.
"""
import argparse
import glob
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.config import CATALOG_DIR, LC_DIR, RESULTS_DIR, ROOT

N_STARS, NOISE_PER_LC = 400, 0.01
PRIV = RESULTS_DIR / "candidates"


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name[:-3], Path(__file__).with_name(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def score_cut(scores, n_lc: int) -> float:
    """Lowest score, in steps of 0.01, with at most NOISE_PER_LC flipped events per light curve."""
    s = np.asarray(scores, float)
    for c in np.round(np.arange(0.10, 1.0, 0.01), 2):
        if (s >= c).sum() <= NOISE_PER_LC * n_lc:
            return float(c)
    return 1.0


def share_range(x, seed: int = 0, n: int = 4000) -> tuple[float, float, float]:
    """Mean over stars (one row per star) with its 95% range, stars drawn again."""
    x = np.asarray(x, float)
    m = x[np.random.default_rng(seed).integers(len(x), size=(n, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def load_group(pattern: str, device):
    import torch
    from transit_hunter.model import build_model
    from transit_hunter.search import Member
    out = []
    for d in sorted(map(Path, glob.glob(pattern))):
        if not (d / "metrics.json").exists():
            continue
        conf, ck = json.loads((d / "config.json").read_text()), torch.load(d / "model.pt", map_location=device)
        net = build_model(ck["model"], **ck["model_kw"])
        net.load_state_dict(ck["state_dict"])
        out.append(Member(d.name, -1, float(json.loads((d / "metrics.json").read_text())["temperature"]), net.to(device).eval(), dict(conf["pipeline"]), None))
    if not out:
        raise FileNotFoundError(f"no finished runs: {pattern}")
    return out


def plant(time, flux, starts, cfg, seed: int, s59):
    """(mid-time, length, light curve with one transit, with two), or None if there is no room for a neighbour."""
    from transit_hunter.inject import inject
    from transit_hunter.preprocess import detrend, robust_sigma
    rng = np.random.default_rng([63, seed])
    snr, dur, b = rng.uniform(10, 20), rng.uniform(2, 4) / 24, rng.uniform(0, 0.7)
    free = s59.free_steps(time, flux, starts, cfg, [])
    if len(free) < 50:
        return None
    t1 = float(time[rng.choice(free)])
    near = free[(np.abs(time[free] - t1) > 1.0) & (np.abs(time[free] - t1) < 3.0)]
    n_in = int((np.isfinite(flux) & (np.abs(time - t1) <= dur / 2)).sum())
    sigma = robust_sigma(detrend(np.asarray(flux, float), round(cfg.detrend_window_days / cfg.cadence_days)))
    if len(near) < 20 or n_in < 0.7 * dur / cfg.cadence_days or not sigma > 0:
        return None
    p = s59.shape(min(snr * sigma / np.sqrt(n_in), 0.2), dur, b, 0.4, 0.25, cfg.cadence_days)
    p.t0 = t1
    one = inject(time, flux, p, cfg.cadence_days)[0]
    p.t0 = float(time[rng.choice(near)])
    return t1, dur, one, inject(time, one, p, cfg.cadence_days)[0]


def score_part(name: str, pattern: str, i: int, n: int, folder: Path):
    import torch
    from transit_hunter.dataset import load_binned, tic_of
    from transit_hunter.search import invert, members_pipeline, search_many, window_starts
    from transit_hunter.train import load_splits
    torch.set_num_threads(max(1, 16 // n))
    device = torch.device("cpu")
    s58, s59 = _script("58_real_vs_injected.py"), _script("59_same_star_copies.py")
    members = load_group(pattern, device)
    cfg = members_pipeline(members)
    paths = load_splits(LC_DIR, CATALOG_DIR)[0]["test"]
    flipped = []
    mine = paths[i::n]
    for c in range(0, len(mine), 40):
        lcs = [(t, invert(f)) for t, f in (load_binned(p, cfg) for p in mine[c:c + 40])]
        for p, (t, f), r in zip(mine[c:c + 40], lcs, search_many(lcs, members, device, cfg)):
            ev = s59.events_of(t, f, r, cfg)
            flipped += [dict(tic=tic_of(p), score=s) for s in (ev["score"] if len(ev) else [])]
    pd.DataFrame(flipped, columns=["tic", "score"]).assign(n_lc=len(mine)).to_csv(folder / f"flipped_{name}_{i}of{n}.csv", index=False)
    stars = pd.DataFrame(dict(path=paths, tic=[tic_of(p) for p in paths])).drop_duplicates("tic").sample(frac=1, random_state=63).head(N_STARS)
    rows = []
    for r in stars.iloc[i::n].itertuples():
        time, flux = load_binned(r.path, cfg)
        made = plant(time, flux, window_starts(flux, cfg), cfg, int(r.tic), s59)
        if made is None:
            continue
        t1, dur, *fluxes = made
        res = search_many([(time, x) for x in fluxes], members, device, cfg)
        sc = [float(s58.best_scores([0], [t1], [dur], s59.events_of(time, x, q, cfg).assign(lc_id=0))[0]) for x, q in zip(fluxes, res)]
        rows.append(dict(tic=r.tic, alone=sc[0], neighbour=sc[1]))
    pd.DataFrame(rows).to_csv(folder / f"planted_{name}_{i}of{n}.csv", index=False)


def join(folder: Path, name: str):
    """(cut, table of planted scores), or None if this group was not scored completely."""
    fl, pl = (sorted(folder.glob(f"{k}_{name}_*of*.csv")) for k in ("flipped", "planted"))
    if not pl or len(fl) != len(pl) or len(pl) != int(pl[0].stem.split("of")[-1]):
        return None
    parts = [pd.read_csv(p) for p in fl]
    if any(p.empty for p in parts):
        raise ValueError("a part without any flipped event: its number of light curves is unknown")
    f = pd.concat(parts)
    return score_cut(f["score"], sum(int(p["n_lc"].iloc[0]) for p in parts)), pd.concat(map(pd.read_csv, pl), ignore_index=True).sort_values("tic").reset_index(drop=True)


def report(groups: dict, date: str, two: str = "sometimes two") -> str:
    text = {"one": "at most one transit per window (now)", "two": two}
    L = [f"# Does training with two transits per window cure the weakness? - {date}", "",
         "AI-assisted (Claude), daily task. Script: `scripts/63_two_transit_training.py` (method and rule at its top). Counts only.", "",
         "| trained with | score cut | stars | first dip found, alone | with an equal one 1-3 days away | change (95%) |", "|---|---|---|---|---|---|"]
    hit = {}
    for k, (cut, t) in groups.items():
        a, b = (t["alone"] >= cut).astype(float), (t["neighbour"] >= cut).astype(float)
        hit[k] = (a, b)
        m, lo, hi = share_range(b - a)
        L.append(f"| {text[k]} | {cut:.2f} | {len(t)} | {a.mean():.2f} | {b.mean():.2f} | {m:+.2f} ({lo:+.2f} to {hi:+.2f}) |")
    if len(hit) == 2:
        if list(groups["one"][1]["tic"]) != list(groups["two"][1]["tic"]):
            raise ValueError("the two groups were not scored on the same stars")
        for j, what in ((1, "with the neighbour"), (0, "alone")):
            m, lo, hi = share_range(hit["two"][j] - hit["one"][j])
            L.append(f"\nTwo minus one, {what}: {m:+.2f} ({lo:+.2f} to {hi:+.2f})." + (f" By the fixed rule the cure {'WORKS' if lo > 0 else 'is NOT shown to work'}." if j else ""))
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True)
    ap.add_argument("--group", help='"one=<glob of run folders>" or "two=<glob>"')
    ap.add_argument("--part", default="0/1", help="i/n: every n-th light curve, starting with the i-th")
    ap.add_argument("--two-label", default="sometimes two", help="how the table calls the second group")
    a = ap.parse_args(argv)
    folder = PRIV / f"two_transit_parts_{a.date}"                             # private: star numbers
    folder.mkdir(parents=True, exist_ok=True)
    if a.group:
        name, pattern = a.group.split("=", 1)
        if name not in ("one", "two"):
            ap.error("the group is called one or two")
        i, n = map(int, a.part.split("/"))
        return score_part(name, pattern, i, n, folder)
    groups = {k: g for k in ("one", "two") if (g := join(folder, k))}
    if not groups:
        ap.error("no group is scored completely")
    text = report(groups, a.date, a.two_label)
    (ROOT / "results" / f"two_transit_training_{a.date}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
