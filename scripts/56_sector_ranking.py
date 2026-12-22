# AI-assisted (Claude): which TESS sectors are worth searching next? Answered from the star lists alone. Daily task, 22 Dec 2026.
"""Usage:
    python scripts/56_sector_ranking.py --fetch --sectors 1-72 [--share 0.15]   star lists and star values (needs the internet, safe to repeat)
    python scripts/56_sector_ranking.py --sectors 1-72 --date <d>     expected planets per block of sectors -> results/sector_ranking_<d>.md

No light curve is downloaded. The noise of a star is guessed from its brightness: a random light curve of equally bright stars in the
sectors we did search lends its noise and its usable share. Everything else is the calculation of script 33 (planet frequencies, share
of artificial transits found, share that passes the checks). --check compares this guess with script 33 on the sectors already searched.
"""
import argparse
import importlib.util
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter import yields
from transit_hunter.config import CATALOG_DIR, ROOT
from transit_hunter.search import recovered
from transit_hunter.targets import TEFF_MAX, fetch_sector_targets, select_mdwarfs

PARAMS = ["tic", "teff", "logg", "radius", "mass", "tmag"]
CACHE = CATALOG_DIR / "tic_params_ranking.csv"      # cool stars of the older sectors
ASKED = CATALOG_DIR / "tic_params_ranking_asked.csv"   # every star already asked for (the hot ones have no row above)
SEARCHES = {     # search -> its sectors, score cut and what script 33 expects there (1-2 transits, real noise, all checks)
    "2026-12-15": (range(99, 109), 0.96, 3.7), "2026-12-16_older": (range(89, 99), 0.97, 6.4),
    "2026-12-17_s85_88": (range(85, 89), 0.93, 5.9), "2026-12-20_s79_84": (range(79, 85), 0.97, 3.1),
    "2026-12-22_s76_78": (range(76, 79), 0.91, 0.7), "2026-12-22_s73_75": (range(73, 76), 0.96, 0.9)}
TMAG_EDGES = np.arange(6, 17.01, 0.5)
MIN_HOURS = 1.5


def script33():
    p = Path(__file__).resolve().parent / "33_expected_yield.py"
    spec = importlib.util.spec_from_file_location(p.stem, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_sectors(text: str) -> list[int]:
    lo, _, hi = text.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


def blocks(sectors, size: int) -> list[list[int]]:
    sectors = sorted(sectors)
    return [sectors[i:i + size] for i in range(0, len(sectors), size)]


def known_params() -> pd.DataFrame:
    files = [*CATALOG_DIR.parent.glob("catalogs*/tic_params*.csv")]
    return pd.concat([pd.read_csv(f)[PARAMS] for f in files if f != ASKED], ignore_index=True).drop_duplicates("tic")


def query_cool(ids: list[int]) -> pd.DataFrame:
    """TIC values of the stars at or below our temperature limit (the others are of no use here)."""
    from astroquery.mast import Catalogs
    d = Catalogs.query_criteria(catalog="Tic", ID=ids, Teff=[0, TEFF_MAX]).to_pandas()
    return pd.DataFrame({"tic": d["ID"].astype("int64"), "teff": d["Teff"], "logg": d["logg"], "radius": d["rad"], "mass": d["mass"], "tmag": d["Tmag"]})


def in_sample(tic, share: float) -> np.ndarray:
    """A fixed random share of the stars (a scrambled star number decides), so --fetch and the ranking use the same ones."""
    x = np.asarray(tic, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)      # wraps around on purpose
    return (x >> np.uint64(40)).astype(float) / 2 ** 24 < share


def fetch(sectors, share: float = 1.0, threads: int = 6, batch: int = 1000) -> None:
    with ThreadPoolExecutor(threads) as pool:
        pairs = pd.concat(pool.map(lambda s: fetch_sector_targets([s]), sectors))
    asked = set(pd.read_csv(ASKED)["tic"]) if ASKED.exists() else set()
    stars = pairs["tic"].drop_duplicates()
    todo = sorted(set(stars[in_sample(stars, share)]) - asked - set(known_params()["tic"]))
    print(f"{pairs['tic'].nunique()} stars in {len(sectors)} sectors, {len(todo)} to look up", flush=True)
    failed = 0
    parts = [todo[i:i + batch] for i in range(0, len(todo), batch)]

    def ask(ids):
        try:
            return ids, query_cool(ids)
        except Exception as e:
            return ids, e
    with ThreadPoolExecutor(threads) as pool:
        for i, (ids, d) in enumerate(pool.map(ask, parts), 1):
            if isinstance(d, Exception):
                failed += 1
                print(f"  one request failed: {str(d)[:100]}", flush=True)
                continue
            d.to_csv(CACHE, mode="a", header=not CACHE.exists(), index=False)
            pd.DataFrame({"tic": ids}).to_csv(ASKED, mode="a", header=not ASKED.exists(), index=False)
            if i % 25 == 0:
                print(f"  {i}/{len(parts)}", flush=True)
    print(f"done, {failed} requests failed" + (" (run again)" if failed else ""))


def star_list(sectors, params: pd.DataFrame, share: float = 1.0) -> pd.DataFrame:
    rows = fetch_sector_targets(sectors).merge(select_mdwarfs(params), on="tic", how="inner")
    return rows[in_sample(rows["tic"], share)].reset_index(drop=True)


def lend_noise(tmag, pool: pd.DataFrame, rng) -> pd.DataFrame:
    """For every star the noise and usable share of one random light curve of similar brightness (same half-magnitude bin; a star
    outside the range of the pool takes the nearest filled bin)."""
    edge = TMAG_EDGES[1:-1]
    have = {b: g.index.to_numpy() for b, g in pool.reset_index(drop=True).groupby(np.digitize(pool["tmag"], edge))}
    filled = np.array(sorted(have))
    want = np.digitize(np.nan_to_num(np.asarray(tmag, float), nan=float(np.nanmedian(tmag))), edge)
    near = filled[np.abs(want[:, None] - filled[None]).argmin(axis=1)]
    pick = np.empty(len(near), dtype=int)
    for b in np.unique(near):
        pick[near == b] = rng.choice(have[b], (near == b).sum())
    return pool[["sigma", "frac"]].iloc[pick].reset_index(drop=True)


def expect(job) -> dict:
    """Expected planets with 1-2 transits in one block of sectors, from its star list."""
    rows, pool, rep, hit, vetted, factor, n, seed = job
    rng = np.random.default_rng(seed)
    rows = rows[(rows["radius"] > 0) & (rows["mass"] > 0)].reset_index(drop=True)
    lent = lend_noise(rows["tmag"], pool, rng)
    star = rows.drop_duplicates("tic").reset_index(drop=True)
    index = pd.Series(star.index, index=star["tic"])
    t0 = rows["sector"].to_numpy() * 27.3
    lcs = dict(star=index[rows["tic"]].to_numpy(), t0=t0, t1=t0 + 26.5, frac=lent["frac"].to_numpy(), sigma=lent["sigma"].to_numpy())
    stars = dict(r_star=star["radius"].to_numpy(float), rho=(star["mass"] / star["radius"] ** 3).to_numpy(float))
    out = yields.expected_by_cell(stars, lcs, script33().found_function(rep, hit, vetted), rng, n=n, depth_factor=factor, min_duration_d=MIN_HOURS / 24)
    each = [float((yields.RATE / 100 * out[f"found_{k}"]).sum()) for k in ("1", "2", "3+")]
    return dict(light_curves=len(rows), stars=len(star), bright=int((rows["tmag"] < 13).sum()), tmag=float(rows["tmag"].median()),
                expected=each[0] + each[1], repeating=each[2])


def load_searches(params: pd.DataFrame):
    """The lending pool (brightness, noise, usable share of every searched light curve) and the artificial planets of all searches,
    each judged at the score cut of its own search."""
    pool, reps, hits = [], [], []
    for i, (name, (_, cut, _)) in enumerate(SEARCHES.items()):
        d = ROOT / "results" / "candidates" / f"search_{name}"
        inj, ev = pd.read_csv(d / "injections_recovered.csv"), pd.read_csv(d / "injected_events.csv")
        p = inj.merge(pd.read_csv(d / "stars.csv")[["tic", "searched_frac"]], on="tic").merge(params[["tic", "tmag"]], on="tic")
        p["sigma"] = p["depth"] * np.sqrt(np.maximum(p["duration"] * 144, 1)) / p["snr"]
        p = p.rename(columns={"searched_frac": "frac"})
        pool.append(p.loc[np.isfinite(p["sigma"]) & (p["sigma"] > 0) & p["tmag"].notna(), ["tmag", "sigma", "frac"]].assign(search=name))
        rep = inj[~inj["tuning"]]
        reps.append(rep.assign(search=name))
        hits.append(recovered(rep, ev[ev["score"] >= cut]))
    return pd.concat(pool, ignore_index=True), pd.concat(reps, ignore_index=True), np.concatenate(hits)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sectors", default="1-72")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--share", type=float, default=0.15, help="use only this random share of the stars and scale the counts up")
    ap.add_argument("--check", action="store_true", help="the sectors already searched, against script 33")
    ap.add_argument("--block", type=int, default=6, help="sectors per search")
    ap.add_argument("--n", type=int, default=10, help="random planets per star and cell")
    ap.add_argument("--date", default=pd.Timestamp.now().strftime("%Y-%m-%d"))
    ap.add_argument("--csv", type=Path, help="also write the table here")
    a = ap.parse_args(argv)
    if a.fetch:
        return fetch(parse_sectors(a.sectors), a.share)
    params = known_params()
    pool, rep, hit = load_searches(params)
    curve = pd.read_csv(ROOT / "results" / "candidates" / "full_chain" / "pass_curve.csv")
    vetted = script33().full_chain_share(curve)
    mid = rep[rep["b"] < 0.5]
    factor = float((mid["depth"] / mid["rp"] ** 2).median())
    if a.check:      # the pool and the found shares come from the OTHER searches, as for sectors nobody has looked at
        todo = {name: (list(s), name) for name, (s, _, _) in SEARCHES.items()}
    else:
        todo = {f"{b[0]}-{b[-1]}": (b, None) for b in blocks(parse_sectors(a.sectors), a.block)}
    jobs = []
    for i, (s, leave_out) in enumerate(todo.values()):
        keep = (rep["search"] != leave_out).to_numpy()
        jobs.append((star_list(s, params, a.share), pool[pool["search"] != leave_out], rep[keep], hit[keep], vetted, factor, a.n, i))
    with ProcessPoolExecutor(8) as ex:
        t = pd.DataFrame(list(ex.map(expect, jobs)), index=pd.Index(todo, name="sectors")).reset_index()
    count = ["light_curves", "stars", "bright", "expected", "repeating"]
    t[count] = t[count] / a.share
    t[count[:3]] = t[count[:3]].round().astype(int)
    if a.check:
        t["script_33"] = [SEARCHES[n][2] for n in t["sectors"]]
    print(t.round(2).to_string(index=False), "\ntotal", round(t["expected"].sum(), 1), t["light_curves"].sum())
    if a.csv:
        t.to_csv(a.csv, index=False)


if __name__ == "__main__":
    main()
