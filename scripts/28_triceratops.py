# AI-assisted (Claude): false-positive probabilities with TRICERATOPS. Daily task, 15 Dec 2026.
"""Usage:
    python scripts/28_triceratops.py --events <csv: tic, sector, t_start, t_end[, fit_t0]> --out-dir <PRIVATE folder>
                                     [--tics 1,2] [--n 1000000] [--repeats 3] [--workers 4]
    python scripts/28_triceratops.py --known <private vetting_known csv> --date <YYYY-MM-DD> --out-dir <PRIVATE folder>
        control: one dip of every confirmed planet and of every known eclipsing binary in our sample, treated as if
        it had been seen only once -> results/triceratops_known_<date>.md (committed: counts only)

What the numbers mean: src/transit_hunter/fpp.py. A dip needs its target pixel file in data/processed/tpf (the list of
pixels that were added up). TRICERATOPS lives in its own environment, made once with:
    uv venv --python 3.11 .venv_tri/v
    uv pip install --python .venv_tri/v/Scripts/python.exe triceratops "setuptools<80"
"""
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.centroid import tpf_path
from transit_hunter.config import DATA, RESULTS_DIR, ROOT, PipelineConfig
from transit_hunter.dataset import load_binned
from transit_hunter.download import star_light_curves
from transit_hunter.fpp import P_MAX_D, aperture_offsets, prepare_dip, shortest_period, verdict

TRI_PYTHON = ROOT / ".venv_tri" / "v" / "Scripts" / "python.exe"
CACHE = DATA / "processed" / "triceratops"
KNOWN_P_MIN = 1.0          # control: pretend the dip was seen once, so nothing is known about the period


def prepare(ev, cfg: PipelineConfig, p_min: float | None = None, p_max: float = P_MAX_D) -> dict:
    """Everything the worker needs for one event (a row with tic, sector, t_start, t_end)."""
    tic, sector = int(ev.tic), int(ev.sector)
    files = star_light_curves(tic)                   # every downloaded block of sectors (23 Dec; before: only 99-108)
    time, flux = load_binned(files[sector], cfg)
    d = prepare_dip(time, flux, ev.t_start, ev.t_end, getattr(ev, "fit_t0", None))
    if p_min is None:
        good = []
        for p in files.values():
            t, f = load_binned(p, cfg)
            good.append(t[np.isfinite(f)])
        p_min = shortest_period(np.concatenate(good), d["t0"], ev.t_end - ev.t_start)
    with np.load(tpf_path(tic, sector, DATA / "processed" / "tpf")) as z:
        ap = aperture_offsets(z["aperture"], z["target_xy"])
    return dict(tic=tic, sector=sector, t=d["t"], flux=d["flux"], err=d["err"], depth=d["depth"], ap_offsets=ap,
                p_min=p_min, p_max=p_max, exptime=cfg.cadence_days)


def run_one(ev, cfg, work: Path, n: int, repeats: int, p_min=None, p_max: float = P_MAX_D) -> dict:
    """Prepare one event, run the worker (cached by file), return a flat row."""
    stem = f"TIC{int(ev.tic)}_S{int(ev.sector):03d}_{0.5 * (ev.t_start + ev.t_end):.2f}_N{n}" + (f"_P{p_min:.2f}-{p_max:.2f}" if p_max != P_MAX_D else "")
    inp, out, log = work / f"{stem}.npz", work / f"{stem}.json", work / f"{stem}.log"
    row = dict(tic=int(ev.tic), sector=int(ev.sector), t_mid=0.5 * (ev.t_start + ev.t_end))
    try:
        if not out.exists():
            np.savez(inp, **prepare(ev, cfg, p_min, p_max))
            with open(log, "w") as fh:
                subprocess.run([str(TRI_PYTHON), str(ROOT / "scripts" / "triceratops_worker.py"), str(inp.resolve()),
                                str(out.resolve()), str(n), str(repeats)], cwd=CACHE, stdout=fh, stderr=fh,
                               check=True, timeout=5400)
        res = json.loads(out.read_text())
        with np.load(inp) as z:
            row.update(p_min=float(z["p_min"]), depth=float(z["depth"]), err=float(z["err"]))
    except Exception as e:
        print(f"TIC {int(ev.tic)} S{int(ev.sector)}: failed ({type(e).__name__}), see {log.name}", flush=True)
        return dict(row, verdict="failed")
    return dict(row, **summarise(res))


def summarise(res: dict) -> dict:
    """Median FPP / NFPP over the repeats, their range, and the explanation with the most weight besides a planet here."""
    runs = [r for r in res["runs"] if not r["degenerate"]]
    if not runs:
        return dict(fpp=np.nan, nfpp=np.nan, verdict="failed")
    fpp, nfpp = np.array([r["fpp"] for r in runs]), np.array([r["nfpp"] for r in runs])
    probs = pd.DataFrame([r["probs"] for r in runs]).fillna(0).mean()
    bad = probs.drop([k for k in ("TP", "PTP", "DTP") if k in probs])
    return dict(fpp=float(np.median(fpp)), fpp_min=float(fpp.min()), fpp_max=float(fpp.max()), nfpp=float(np.median(nfpp)),
                nfpp_max=float(nfpp.max()), n_stars_possible=res["n_stars_possible"], fluxratio=res["fluxratio"],
                best_other=bad.idxmax() if len(bad) else "", best_other_prob=float(bad.max()) if len(bad) else 0.0,
                verdict=verdict(float(np.median(fpp)), float(np.median(nfpp))))


def known_sample(df: pd.DataFrame, snr=(7.0, 40.0), target_snr: float = 11.0) -> pd.DataFrame:
    """One dip per confirmed-planet star and per known eclipsing binary: the one whose local SNR is closest to the
    candidates' (about 11), among dips of 7-40 sigma that pass our own light-curve checks."""
    d = df[df["group"].isin(["planet", "eb"]) & df["local_snr"].between(*snr) & df["passed"].astype(bool)]
    d = d.assign(far=(np.log(d["local_snr"] / target_snr)).abs()).sort_values("far")
    return d.drop_duplicates(["group", "tic"]).drop(columns="far").reset_index(drop=True)


def known_report(res: pd.DataFrame, date: str, n: int) -> str:
    names = ["validated_like", "likely_planet", "unclear", "false_positive", "neighbour", "failed"]
    L = [f"# TRICERATOPS on known objects - {date}", "",
         "AI-assisted (Claude), daily task. Script: `scripts/28_triceratops.py --known`; method: `src/transit_hunter/fpp.py`.", "",
         "TRICERATOPS (Giacalone et al. 2021) gives each dip a false-positive probability (FPP): the chance that it is not a",
         "planet of our star. Here it gets ONE dip of each known object and is not told the period (1-400 days allowed), as for",
         f"a real single transit. Only dips of 7-40 sigma that pass our own light-curve checks. {n:,} random draws, median of the repeats.", "",
         "| true nature | stars | median FPP | " + " | ".join(x.replace("_", " ") for x in names) + " |",
         "|---|---|---|" + "---|" * len(names)]
    clear = res["depth"] > res["err"]      # error bar of one 10-minute point, red noise included
    for g, label, sel in (("planet", "confirmed planets", clear), ("eb", "known eclipsing binaries", clear),
                          ("eb", "known eclipsing binaries, dip smaller than the error bar of one point", ~clear),
                          ("planet", "confirmed planets, dip smaller than the error bar of one point", ~clear)):
        r = res[(res["group"] == g) & sel]
        if not len(r):
            continue
        L.append(f"| {label} | {len(r)} | {r['fpp'].median():.3f} | " + " | ".join(str(int((r["verdict"] == x).sum())) for x in names) + " |")
    big = res[(res["group"] == "planet") & clear & (res["radius_earth"] > 7)]
    small = res[(res["group"] == "planet") & clear & (res["radius_earth"] <= 7)]
    L += ["", f"Planets up to 7 Earth radii: {len(small)}, median FPP {small['fpp'].median():.3f}, {int((small['fpp'] > 0.5).sum())} above 0.5. "
          f"Bigger planets: {len(big)}, median FPP {big['fpp'].median():.3f}, {int((big['fpp'] > 0.5).sum())} above 0.5."]
    L += ["", "Classes: validated like = FPP < 0.015 and NFPP < 0.001; likely planet = FPP < 0.5 and NFPP < 0.001; neighbour = NFPP > 0.1",
          "(limits of the paper); false positive = FPP > 0.9 (our own limit); unclear = the rest.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--events", type=Path)
    g.add_argument("--known", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tics", help="only these stars (comma-separated)")
    ap.add_argument("--date")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--period", type=float, help="AI-assisted (Claude), 23 Dec: the period is known (days, +- 1%): for a dip that comes back")
    a = ap.parse_args()
    if a.known and not a.date:
        ap.error("--known needs --date")
    ev = known_sample(pd.read_csv(a.known)) if a.known else pd.read_csv(a.events)
    if a.tics:
        ev = ev[ev["tic"].isin([int(x) for x in a.tics.split(",")])]
    ev = ev.head(a.limit) if a.limit else ev
    cfg, work = PipelineConfig(max_nan_frac=0.25), a.out_dir / "triceratops"
    for d in (work, CACHE):
        d.mkdir(parents=True, exist_ok=True)
    print(f"{len(ev)} dips", flush=True)

    def one(e):
        if a.period:
            r = run_one(e, cfg, work, a.n, a.repeats, 0.99 * a.period, 1.01 * a.period)
        else:
            r = run_one(e, cfg, work, a.n, a.repeats, KNOWN_P_MIN if a.known else None)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        return r

    with ThreadPoolExecutor(a.workers) as ex:
        res = pd.DataFrame(list(ex.map(one, ev.itertuples())))
    if a.known:
        res["group"] = ev["group"].to_numpy()
        for c in ("local_snr", "radius_earth"):
            res[c] = ev[c].to_numpy()
    res.to_csv(a.out_dir / ("triceratops_known.csv" if a.known else "triceratops.csv"), index=False)
    if a.known:
        out = RESULTS_DIR / f"triceratops_known_{a.date}.md"
        out.write_text(known_report(res, a.date, a.n), encoding="utf-8")
        print(out)


if __name__ == "__main__":
    main()
