# AI-assisted (Claude): why do real transits score lower than artificial ones? Artificial copies in the planet's OWN light curve. 23 Dec 2026.
"""Usage:
    for i in 0 1 2 3; do python scripts/59_same_star_copies.py --date <d> --part $i/4 & done; wait      side by side, 4 CPU threads each
    python scripts/59_same_star_copies.py --date <d>      seconds: joins the parts, writes results/same_star_copies_<d>.md (counts only)

Script 58 compared each real transit with artificial ones of the same strength in OTHER stars. Real ones do worse. Two possible causes:
  star     planets are known around bright, well-studied stars, and their light curves may hide a dip better than the strength (SNR) says;
  transit  the real dip is not what the catalogue says (depth, length, time), or it looks different from our artificial ones.
Here each planet's transit (catalogue depth and length, drawn with batman as in training) is planted COPIES times at random other moments of
the same light curve, at least a day from any known transit, and the same networks search it again.
Rules, written before any copy was scored (planets averaged first, 95% range from resampling stars, as in script 58):
  transit  if the average rank of the real transits among their own copies leaves out 0.5;
  star     if (share of copies above the cut) - (share of artificial twins in other stars above the cut) leaves out 0.
Both can be true. The depth is also measured in the same simple way for real transits and copies, to see whether the catalogue depth is there.
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.catalog import load_toi_table
from transit_hunter.config import DATA, RESULTS_DIR, ROOT
from transit_hunter.dataset import FOLD_CSV_NAME, load_binned, read_folds
from transit_hunter.inject import TransitParams, inject, true_depth
from transit_hunter.preprocess import detrend, robust_sigma
from transit_hunter.search import EventRules, allowed_members, covered_mask, extract_events, load_members, members_pipeline, search_many, window_starts

COPIES, AWAY_D = 16, 1.0
RULES = EventRules(step_thr=0.5, min_dur_min=45.0)                      # the rules of all searches


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name[3:-3], Path(__file__).with_name(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def shape(depth: float, dur: float, b: float, u1: float, u2: float, cadence: float, period: float = 30.0) -> TransitParams:
    """A transit with this full depth (limb darkening and binning included) and this first-to-last-contact length, both in the catalogue's sense."""
    t = np.arange(-dur, dur, cadence)

    def make(rp):
        a = np.sqrt((1 + rp) ** 2 - b ** 2 + (b * np.sin(np.pi * dur / period)) ** 2) / np.sin(np.pi * dur / period)
        return TransitParams(0.0, rp, float(a), b, period, u1, u2)

    lo, hi = 1e-4, 0.5
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if true_depth(t, make(mid), cadence) < depth else (lo, mid)
    return make((lo + hi) / 2)


def measured_depth(time, rel, t0: float, dur: float) -> float:
    """Mean of the middle 60% of the dip below the mean of its surroundings (0.75-1.5 lengths away); NaN with too little data."""
    x = np.abs(np.asarray(time) - t0) / dur
    ins, out = rel[x < 0.3], rel[(x > 0.75) & (x < 1.5)]
    ins, out = ins[np.isfinite(ins)], out[np.isfinite(out)]
    return float(out.mean() - ins.mean()) if len(ins) >= 3 and len(out) >= 5 else np.nan


def free_steps(time, flux, starts, cfg, transits: list[tuple[float, float]]) -> np.ndarray:
    """Searched steps at least AWAY_D from every known transit (mid-time, length)."""
    ok = covered_mask(len(flux), starts, cfg) & np.isfinite(flux)
    for t, d in transits:
        ok &= np.abs(time - t) > AWAY_D + d / 2
    return np.flatnonzero(ok)


def events_of(time, flux, r: dict, cfg) -> pd.DataFrame:
    rel = detrend(np.asarray(flux, float), round(cfg.detrend_window_days / cfg.cadence_days))
    win = pd.DataFrame(dict(start=r["starts"], t_start=r["t_start"], prob_mean=r["prob_mean"], prob_std=r["prob_std"], **r["phys"]))
    return extract_events(time, rel, robust_sigma(rel), r["step_prob"], win, cfg, RULES)


def catalogued_transits(toi: pd.DataFrame, tic: int, time) -> list[tuple[float, float]]:
    """(mid-time, length) of every catalogued transit of this star in the light curve, also short or weak ones."""
    out = []
    for r in toi[toi["tic"] == tic].itertuples():
        if np.isfinite(r.period) and r.period > 0 and np.isfinite(r.epoch_btjd):
            n = np.arange(np.ceil((time[0] - r.epoch_btjd) / r.period), np.floor((time[-1] - r.epoch_btjd) / r.period) + 1)
            out += [(float(r.epoch_btjd + k * r.period), float(r.duration_days) if np.isfinite(r.duration_days) else 0.1) for k in n]
    return out


def run(real: pd.DataFrame, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """real: script 58's private table. Returns (real transits with measured depth and a fresh score, copies)."""
    import torch
    known, s58 = _script("49_known_planet_yield.py"), _script("58_real_vs_injected.py")
    device = torch.device("cpu")
    members = load_members(DATA / "processed" / "models_cf_inv", device)
    cfg, folds = members_pipeline(members), read_folds(DATA / "catalogs" / FOLD_CSV_NAME)
    pts = round(cfg.detrend_window_days / cfg.cadence_days)
    toi, copies, again = load_toi_table(), [], []
    for (name, lc_id), g in real.groupby(["search", "lc_id"], sort=False):
        folder, lc_dir, cut = known.SEARCHES[name]
        lcs = pd.read_csv(RESULTS_DIR / "candidates" / folder / "injections_recovered.csv", usecols=["lc_id", "tic", "sector"]).set_index("lc_id")
        tic, sector = int(lcs.loc[lc_id, "tic"]), int(lcs.loc[lc_id, "sector"])
        time, flux = load_binned(lc_dir / f"TIC{tic}_S{sector:03d}_SPOC.npz", cfg)
        starts, mem = window_starts(flux, cfg), allowed_members(tic, folds, members)
        times = catalogued_transits(toi, tic, time)
        free, rel = free_steps(time, flux, starts, cfg, times), detrend(np.asarray(flux, float), pts)
        sc = s58.best_scores([0] * len(g), g["t_pred"], g["dur"], events_of(time, flux, search_many([(time, flux)], mem, device, cfg)[0], cfg).assign(lc_id=0))
        again.append(g.assign(again=sc, cut=cut, measured=[measured_depth(time, rel, r.t_pred, r.dur) for r in g.itertuples()], n_models=len(mem)))
        if len(free) < 100:
            log(f"{name} light curve {lc_id}: only {len(free)} free steps, no copies")
            continue
        for toi_id, p in g.groupby("toi"):
            rng = np.random.default_rng([2026, int(lc_id), int(round(toi_id * 100))])
            depth, dur, items, info = float(p["depth_ppm"].iloc[0]) * 1e-6, float(p["dur"].iloc[0]), [], []
            for _ in range(COPIES):
                q = shape(depth, dur, float(rng.uniform(0, 0.9)), float(rng.uniform(0.2, 0.6)), float(rng.uniform(0.1, 0.4)), cfg.cadence_days)
                q.t0 = float(time[rng.choice(free)])
                new = inject(time, flux, q, cfg.cadence_days)[0]
                items.append((time, new))
                info.append(dict(search=name, lc_id=lc_id, toi=toi_id, tic=tic, t0=q.t0, dur=dur, b=q.b, cut=cut, snr=float(p["snr"].iloc[0]),
                                 depth=depth, measured=measured_depth(time, detrend(np.asarray(new, float), pts), q.t0, dur)))
            for i, (r, (_, new)) in enumerate(zip(search_many(items, mem, device, cfg), items)):
                info[i]["score"] = float(s58.best_scores([0], [info[i]["t0"]], [dur], events_of(time, new, r, cfg).assign(lc_id=0))[0])
            copies += info
        log(f"{name} light curve {lc_id}: {g['toi'].nunique()} planets done")
    return pd.concat(again, ignore_index=True), pd.DataFrame(copies)


def compare(real: pd.DataFrame, copies: pd.DataFrame) -> pd.DataFrame:
    """Per real transit: rank among its own copies (ties half), share of copies above the cut, measured depths relative to the catalogue."""
    by, rows = dict(list(copies.groupby(["search", "lc_id", "toi"]))), []
    for r in real.itertuples():
        c = by.get((r.search, r.lc_id, r.toi))
        if c is None:
            rows.append((np.nan,) * 3)
            continue
        s = c["score"].to_numpy()
        rows.append(((s < r.score).mean() + (s == r.score).mean() / 2, (s >= r.cut).mean(), (c["measured"] / c["depth"]).median()))
    out = real.assign(**dict(zip(("own_rank", "own_chance", "copy_depth"), map(np.array, zip(*rows)))))
    return out.assign(real_depth=out["measured"] / (out["depth_ppm"] * 1e-6))


def table(d: pd.DataFrame, parts) -> list[str]:
    s58 = _script("58_real_vs_injected.py")
    lines = ["| {} | transits | planets | rank of real among its own copies (95%) | above the cut: other stars | copies in the same star | real | copies minus other stars (95%) | real minus copies (95%) | depth found / catalogue: copies | real |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, g in parts:
        if not len(g):
            continue
        t = g[g["chance"].notna()]                                           # with twins in other stars
        lo, hi = s58.star_range(g, "own_rank")
        a = s58.star_range(t.assign(x=t["own_chance"] - t["chance"]), "x") if len(t) else (np.nan, np.nan)
        b = s58.star_range(g.assign(x=g["found"] - g["own_chance"]), "x")
        lines.append(f"| {name} | {len(g)} | {g.groupby(['search', 'toi']).ngroups} | {s58.average(g, 'own_rank'):.2f} ({lo:.2f}-{hi:.2f}) | {s58.average(t, 'chance') if len(t) else np.nan:.2f} | "
                     f"{s58.average(g, 'own_chance'):.2f} | {s58.average(g, 'found'):.2f} | {a[0]:+.2f} to {a[1]:+.2f} | {b[0]:+.2f} to {b[1]:+.2f} | "
                     f"{g['copy_depth'].median():.2f} | {g['real_depth'].median():.2f} |")
    return lines


def report(d: pd.DataFrame, date: str) -> str:
    few, strong = d["n_transits"] <= 2, d["snr"] >= 10
    groups = [("groups", [("**all**", d), ("1-2 transits in our data", d[few]), ("3 or more", d[~few]), ("SNR 7-10", d[~strong]), ("SNR over 10", d[strong]),
                          ("SNR over 10, 1-2 transits", d[strong & few])]),
              ("sectors", list(d.groupby("search", sort=False)))]
    lines = [f"# Why do real transits score lower than artificial ones? Copies in the same star - {date}", "",
             "AI-assisted (Claude), daily task. Script: `scripts/59_same_star_copies.py` (method and rules at its top). Counts only.", "",
             f"{COPIES} artificial copies of each known planet's transit per light curve, planted at other moments of its own light curve."]
    for title, parts in groups:
        t = table(d, parts)
        lines += ["", t[0].format(title), *t[1:]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True)
    ap.add_argument("--part", help="i/n: score every n-th light curve, starting with the i-th; without it the finished parts are joined")
    a = ap.parse_args(argv)
    priv = RESULTS_DIR / "candidates"
    folder = priv / f"same_star_parts_{a.date}"                              # private: star numbers
    if a.part:
        import torch
        i, n = map(int, a.part.split("/"))
        torch.set_num_threads(max(1, 16 // n))
        real = pd.read_csv(priv / "real_vs_injected_transits.csv")           # written by script 58
        key = real["search"] + "/" + real["lc_id"].astype(str)
        again, copies = run(real[key.isin(key.unique()[i::n])], log=lambda m: print(m, flush=True))
        folder.mkdir(parents=True, exist_ok=True)
        copies.to_csv(folder / f"copies_{i}of{n}.csv", index=False)
        again.to_csv(folder / f"real_{i}of{n}.csv", index=False)
        return
    again, copies = (pd.concat(map(pd.read_csv, sorted(folder.glob(f"{k}_*.csv"))), ignore_index=True) for k in ("real", "copies"))
    if len(again) != len(pd.read_csv(priv / "real_vs_injected_transits.csv")):
        raise SystemExit("some parts are missing (or were made with another n)")
    d = compare(again, copies)
    print("largest difference between the score of the search and the score calculated again:", (d["again"] - d["score"]).abs().max())
    d.to_csv(priv / "same_star_real.csv", index=False)
    text = report(d[d["own_rank"].notna()], a.date)
    (ROOT / "results" / f"same_star_copies_{a.date}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
