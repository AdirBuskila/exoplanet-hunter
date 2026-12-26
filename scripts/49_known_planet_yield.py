# AI-assisted (Claude): does the search find as many KNOWN planets as our own estimate says? Daily task, 17 Dec 2026.
"""Usage:
    python scripts/49_known_planet_yield.py --date <d>      a few seconds on one CPU core; writes results/known_planet_yield_<d>.md (counts only)

scripts/33_expected_yield.py multiplies (how common planets are) x (chance that the search finds a dip of a given strength) x (chance to pass
the checks). The second factor comes from artificial planets. Here it meets real ones: for each catalogued planet (ExoFOP, up to 4 Earth radii)
on a searched star, its catalogue depth and duration and the noise of that light curve give a signal-to-noise ratio, and the same table gives the
chance that at least one of its transits is above the score cut. The sum of the chances is compared with the number really found.
Rule, written before any number was seen: for planets with one or two transits, all searches together, the factor passes if the number
found lies inside the central 95% of the predicted distribution.
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter import yields
from transit_hunter.catalog import load_toi_table
from transit_hunter.config import DATA, RESULTS_DIR, ROOT, PipelineConfig
from transit_hunter.dataset import load_binned
from transit_hunter.search import recovered, toi_recovery

P = DATA / "processed"
SEARCHES = {"99-108": ("search_2026-12-15", P / "lc", 0.96), "89-98": ("search_2026-12-16_older", P / "lc_older", 0.97),
            "85-88": ("search_2026-12-17_s85_88", P / "lc_s85_88", 0.93),
            # added 23 Dec (the 17 Dec report had only the three above); cuts as in each search's own report
            "79-84": ("search_2026-12-20_s79_84", P / "lc_s79_84", 0.97), "76-78": ("search_2026-12-22_s76_78", P / "lc_s76_78", 0.91),
            "73-75": ("search_2026-12-22_s73_75", P / "lc_s73_75", 0.96), "28-30": ("search_2026-12-23_s28_30", P / "lc_s28_30", 0.97),
            "25-27": ("search_2026-12-23_s25_27", P / "lc_s25_27", 0.92),
            # added 26 Dec, the last search (newer networks)
            "31-36": ("search_2026-12-26_s31_36", P / "lc_s31_36", 0.95)}


def _yield_script():
    spec = importlib.util.spec_from_file_location("expected_yield", Path(__file__).with_name("33_expected_yield.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def chance_table(y, rep: pd.DataFrame, hit: np.ndarray) -> np.ndarray:
    """(length, SNR) -> share of artificial planets found, the same table as in script 33 (empty bins: all lengths together)."""
    length = np.clip(np.searchsorted(y.LENGTH_EDGES_H, rep["duration"].to_numpy() * 24, side="right") - 1, 0, 2)
    allsnr = y.binned_share(rep["snr"].to_numpy(), hit)
    rows = [y.binned_share(rep["snr"].to_numpy()[length == i], hit[length == i]) for i in range(3)]
    return np.array([np.where(np.isfinite(r), r, allsnr) for r in rows])


def chance(y, table: np.ndarray, snr, dur_days) -> np.ndarray:
    """Chance that the search finds each transit; 0 below one hour, because the search drops such short events."""
    snr, dur = np.asarray(snr, float), np.asarray(dur_days, float)
    i = np.clip(np.searchsorted(y.LENGTH_EDGES_H, dur * 24, side="right") - 1, 0, 2)
    each = np.array([yields.curve(snr, y.SNR_EDGES, row) for row in table])
    return np.where(dur >= 1 / 24, each[i, np.arange(len(snr))], 0.0)


def count_distribution(p) -> np.ndarray:
    """Probability of 0, 1, 2 ... successes when planet i is found with chance p[i]."""
    d = np.array([1.0])
    for q in p:
        d = np.convolve(d, [1 - q, q])
    return d


def central_range(p, share: float = 0.95) -> tuple[int, int]:
    c = np.cumsum(count_distribution(p))
    lo, hi = (1 - share) / 2, (1 + share) / 2
    return int(np.searchsorted(c, lo)), int(np.searchsorted(c, hi))


def known_transits(name: str) -> pd.DataFrame:
    """One row per predicted transit of a known planet in searched data: its SNR, its chance to be found, and whether it was."""
    y = _yield_script()
    folder, lc_dir, cut = SEARCHES[name]
    d = RESULTS_DIR / "candidates" / folder
    inj, cols = pd.read_csv(d / "injections_recovered.csv"), ["lc_id", "t_start", "t_end", "score"]
    ev, found = pd.read_csv(d / "events.csv", usecols=cols), pd.read_csv(d / "injected_events.csv")
    rep = inj[~inj["tuning"]]
    table = chance_table(y, rep, np.asarray(recovered(rep, found[found["score"] >= cut]), bool))
    toi = load_toi_table()
    toi = toi[toi["tic"].isin(set(inj["tic"])) & toi["disposition"].isin(["CP", "KP", "PC", "APC"]) & (toi["rp_earth"] <= 4)]
    cfg, info = PipelineConfig(max_nan_frac=0.25), {}
    for x in inj[inj["tic"].isin(set(toi["tic"]))].itertuples():
        t, f = load_binned(lc_dir / f"TIC{x.tic}_S{int(x.sector):03d}_SPOC.npz", cfg)
        info[x.lc_id] = (x.tic, t, np.isfinite(f))
    r = toi_recovery(ev[ev["score"] >= cut], info, toi)
    sigma = (inj["depth"] * np.sqrt(np.maximum(inj["duration"] * 144, 1)) / inj["snr"]).set_axis(inj["lc_id"])
    r["snr"] = r["depth_ppm"] * 1e-6 / sigma.reindex(r["lc_id"]).to_numpy() * np.sqrt(np.maximum(r["duration_days"] * 144, 1))
    r["p"] = chance(y, table, r["snr"].fillna(0), r["duration_days"])
    return r.assign(search=name)


def per_planet(tr: pd.DataFrame) -> pd.DataFrame:
    g = tr.groupby(["search", "toi"])
    out = pd.DataFrame(dict(n=g.size(), p=1 - g["p"].apply(lambda v: np.prod(1 - v)), found=g["recovered"].any(), snr=g["snr"].max(),
                            hours=g["duration_days"].first() * 24)).reset_index()
    out["kind"] = np.where(out["n"] >= 3, "3+", "1-2")
    return out


def length_table(tr: pd.DataFrame) -> list[str]:
    """Added AFTER the first result, to find out why planets with 3+ transits miss the estimate: single transits by length."""
    strong, h = tr[tr["snr"] >= 7], tr.loc[tr["snr"] >= 7, "duration_days"] * 24
    lines = ["", "Single transits with SNR 7 or more, by length (looked at after the tables above, to find the cause):", "",
             "| length | transits | expected | found |", "|---|---|---|---|"]
    for lo, hi, text in ((0, 1, "under 1 h"), (1, 1.5, "1-1.5 h"), (1.5, 2, "1.5-2 h"), (2, np.inf, "over 2 h")):
        g = strong[(h >= lo) & (h < hi)]
        lines.append(f"| {text} | {len(g)} | {g['p'].sum():.1f} | {int(g['recovered'].sum())} |")
    return lines


def without_short(tr: pd.DataFrame, min_hours: float = 1.5) -> list[str]:
    """The comparison again with no chance for transits shorter than min_hours (script 33 --min-hours)."""
    lines = ["", f"Again, with transits under {min_hours:g} hours counted as never found:", "", "| transits in our data | found, expected | central 95% | really found |",
             "|---|---|---|---|"]
    pl = per_planet(tr.assign(p=tr["p"].where(tr["duration_days"] * 24 >= min_hours, 0.0)))
    for kind, g in pl.groupby("kind"):
        lo, hi = central_range(g["p"])
        lines.append(f"| {kind} | {g['p'].sum():.1f} | {lo}-{hi} | {int(g['found'].sum())} |")
    return lines


def report(pl: pd.DataFrame, date: str, tr: pd.DataFrame | None = None) -> str:
    lines = [f"# Known planets: does the search find as many as our estimate says? - {date}", "",
             "AI-assisted (Claude), daily task. Script: `scripts/49_known_planet_yield.py` (method and rule at its top). Counts only.", "",
             "| transits in our data | sectors | known planets | found, expected | central 95% | really found |", "|---|---|---|---|---|---|"]
    for kind in ("1-2", "3+"):
        k = pl[pl["kind"] == kind]
        for name, g in [*((n, k[k["search"] == n]) for n in SEARCHES), ("**all**", k)]:
            lo, hi = central_range(g["p"])
            lines.append(f"| {kind} | {name} | {len(g)} | {g['p'].sum():.1f} | {lo}-{hi} | {int(g['found'].sum())} |")
    lines += ["", "By the strongest transit of each planet (all planets, all searches):", "",
              "| SNR from the catalogue depth | planets | expected | found |", "|---|---|---|---|"]
    for lo, hi in ((0, 4), (4, 7), (7, 10), (10, 15), (15, np.inf)):
        g = pl[(pl["snr"] >= lo) & (pl["snr"] < hi)]
        lines.append(f"| {lo}-{hi} | {len(g)} | {g['p'].sum():.1f} | {int(g['found'].sum())} |")
    if tr is not None:
        lines += length_table(tr) + without_short(tr)
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True)
    a = ap.parse_args(argv)
    tr = pd.concat([known_transits(n) for n in SEARCHES], ignore_index=True)
    pl = per_planet(tr)
    tr.to_csv(RESULTS_DIR / "candidates" / "known_planet_yield_transits.csv", index=False)   # private: star numbers
    text = report(pl, a.date, tr)
    (ROOT / "results" / f"known_planet_yield_{a.date}.md").write_text(text, encoding="utf-8")
    print(text)
    print("no depth in the catalogue:", int(tr["snr"].isna().sum()), "transits")


if __name__ == "__main__":
    main()
