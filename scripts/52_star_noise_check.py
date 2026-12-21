# AI-assisted (Claude): second look at the "unclear" dips: does the star's own flickering explain them? 21 Dec 2026.
"""Usage:
    python scripts/52_star_noise_check.py --calibrate [--per-noise 2]     planets against upside-down noise, both past all light-curve checks
    python scripts/52_star_noise_check.py --open                          the open dips (verdict keep / unclear) of all searches
Private tables in results/candidates/star_noise/. Method: src/transit_hunter/variability.py.

Calibration: the upside-down dips of the four searches above their cuts that passed the light-curve checks (noise), and for each of them
--per-noise artificial planets that the search found, of the closest local SNR, so that plain strength cannot tell the two groups apart.
RULE, written down before the open dips were measured: with the margin (dip against the strongest other dip of its light curve, both measured on the light curve as TESS saw it)
    supported   margin above the value that only 10% of the noise dips reach
    noise-like  margin below the value that 95% of the planets reach
    open        in between
"""
import argparse
import importlib.util
import os
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one thread per process: many light curves at once instead

import numpy as np
import pandas as pd

from transit_hunter.config import DATA, RESULTS_DIR
from transit_hunter.dataset import load_binned
from transit_hunter.search import _star_lookup, invert
from transit_hunter.targets import load_targets
from transit_hunter.variability import dip_against_star

HERE, OUT = Path(__file__).resolve().parent, RESULTS_DIR / "candidates" / "star_noise"
P = DATA / "processed"
S79 = ("search_2026-12-20_s79_84", P / "lc_s79_84", DATA / "catalogs_s79_84", 0.97)
_CHAIN = None


def chain():
    global _CHAIN
    if _CHAIN is None:
        spec = importlib.util.spec_from_file_location("chain47", HERE / "47_full_chain_injection.py")
        _CHAIN = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_CHAIN)
        _CHAIN.SEARCHES.setdefault("79-84", S79)
    return _CHAIN


def match_planets(planets: pd.DataFrame, noise: pd.DataFrame, k: int) -> pd.DataFrame:
    """For each noise dip the k unused planets with the closest local SNR."""
    left, take = np.log(planets["local_snr"]), []
    for s in np.log(noise["local_snr"]):
        best = (left - s).abs().nsmallest(k).index
        take += list(best)
        left = left.drop(best)
    return planets.loc[take].reset_index(drop=True)


def one(job: dict) -> dict:
    """Load the light curve as the search saw it and measure the dip."""
    c = chain()
    f = c.lc_file(job["search"], job["tic"], job["sector"])
    try:
        if job["truth"] == "planet":
            t, y, _ = c.injected_curve(f, job["star"], int(job["lc_id"]), pd.Series(job))
        else:
            t, y = load_binned(f, c.CFG)
            y = invert(y) if job["truth"] == "noise" else y
        return {**job, **dip_against_star(t, y, job["t_start"], job["t_end"], job["truth"] == "noise")}
    except (ValueError, np.linalg.LinAlgError) as e:
        return {**job, "error": str(e)}


def run(rows: pd.DataFrame, workers: int) -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as ex:
        res = pd.DataFrame(list(ex.map(one, rows.to_dict("records"), chunksize=4)))
    return res.drop(columns="star", errors="ignore")


def calibration_set(k: int) -> pd.DataFrame:
    c, noise = chain(), []
    for name, (folder, _, cat, cut) in c.SEARCHES.items():
        f = pd.read_csv(RESULTS_DIR / "candidates" / folder / "vetted_flipped.csv")
        noise.append(f[(f["score"] >= cut) & f["passed"].astype(bool)].assign(search=name))
    noise = pd.concat(noise, ignore_index=True).drop_duplicates("tic").assign(truth="noise")
    light = pd.read_csv(c.PRIV / "light.csv")
    light = light[light["passed"].astype(bool) & ~light["tic"].isin(noise["tic"])]
    light = light.sample(frac=1, random_state=21).drop_duplicates("tic").reset_index(drop=True)
    planets = match_planets(light, noise, k).assign(truth="planet")
    stars = {s: _star_lookup(load_targets(c.SEARCHES[s][2] / "mdwarf_targets.csv")) for s in planets["search"].unique()}
    planets["star"] = [stars[s].get(int(t)) for s, t in zip(planets["search"], planets["tic"])]
    cols = ["truth", "tic", "sector", "search", "lc_id", "t0", "rp", "t_start", "t_end", "local_snr", "score"]
    return pd.concat([planets[cols + ["star"]], noise[[x for x in cols if x in noise]]], ignore_index=True)


def limits(cal: pd.DataFrame, col: str = "margin") -> tuple[float, float]:
    """(noise-like below, supported above) by the rule at the top."""
    g = cal.dropna(subset=[col]).groupby("truth")[col]
    return float(g.get_group("planet").quantile(0.05)), float(g.get_group("noise").quantile(0.90))


def verdict(margin: float, low: float, high: float) -> str:
    if not np.isfinite(margin):
        return "not measured"
    return "supported" if margin > high else "noise-like" if margin < low else "open"


def open_dips() -> pd.DataFrame:
    parts = []
    for name, (folder, *_) in chain().SEARCHES.items():
        d = RESULTS_DIR / "candidates" / folder
        looks = pd.read_csv(sorted(p for p in d.glob("by_eye_*.csv") if "before" not in p.name)[-1])
        looks = looks[looks["verdict"].str.contains("keep|unclear")]
        ev = pd.read_csv(d / "vetted.csv").sort_values("score", ascending=False).drop_duplicates(["tic", "sector"])
        parts.append(looks[["tic", "sector", "verdict"]].merge(ev, on=["tic", "sector"], how="left").assign(search=name, truth="real"))
    return pd.concat(parts, ignore_index=True)[["truth", "tic", "sector", "search", "verdict", "t_start", "t_end", "local_snr", "score"]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--open", action="store_true")
    ap.add_argument("--per-noise", type=int, default=2)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.calibrate:
        rows = calibration_set(a.per_noise)
        if a.limit:
            rows = rows.sample(a.limit, random_state=1)
        res = run(rows, a.workers)
        res.to_csv(OUT / ("calibration_try.csv" if a.limit else "calibration.csv"), index=False)
        print(res.groupby("truth")[["local_snr", "snr_gp", "other_dip", "other_bump", "margin"]].describe(percentiles=[0.05, 0.5, 0.9]).T.to_string())
    if a.open:
        low, high = limits(pd.read_csv(OUT / "calibration.csv"))
        res = run(open_dips(), a.workers)
        res["second_look"] = [verdict(m, low, high) for m in res["margin"]]
        res.to_csv(OUT / "open.csv", index=False)
        print(f"noise-like below {low:.2f}, supported above {high:.2f}")
        print(res.drop(columns=["truth", "t_start", "t_end"]).round(2).to_string())


if __name__ == "__main__":
    main()
