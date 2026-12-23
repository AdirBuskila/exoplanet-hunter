# AI-assisted (Claude): does a second dip in the same 7-day window lower the score of the first? 23 Dec 2026.
"""Usage:
    for i in 0 1 2 3; do python scripts/60_second_dip_in_window.py --date <d> --part $i/4 & done; wait      side by side, 4 CPU threads each
    python scripts/60_second_dip_in_window.py --date <d>      seconds: joins the parts, writes results/second_dip_<d>.md (counts only)

Script 59: copies of a known planet's transit score lowest where the star's other transits are near. The networks were trained on windows with
one planted transit at most, so they may distrust a window with two. That is only a correlation; here are two paired tests.
  A  ordinary stars: light curves of clean stars (sectors 99-108; no known object, no deep dip) with one artificial transit of SNR 10-25 and
     2-4 hours. The same transit is searched alone and with a second one 1-3 days away: half as deep, equally deep, twice as deep.
  B  stars with known planets: the first COPIES_B copies of script 59, searched again after the star's own catalogued transits were taken out
     (replaced by the neighbouring brightness plus noise drawn from the rest of the light curve).
Rule, written before any score: a second dip lowers the score if the 95% range (stars resampled) of the change in the share above the cut leaves
out 0 in test A for the equally deep one. Test B then says how much of script 59's gap this explains.
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.catalog import load_toi_table
from transit_hunter.config import DATA, RESULTS_DIR, ROOT
from transit_hunter.dataset import FOLD_CSV_NAME, load_binned, read_folds
from transit_hunter.inject import inject
from transit_hunter.preprocess import detrend
from transit_hunter.search import allowed_members, load_members, members_pipeline, search_many, window_starts

N_STARS, COPIES_B, FACTORS = 240, 4, (0.5, 1.0, 2.0)
PRIV = RESULTS_DIR / "candidates"


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name[3:-3], Path(__file__).with_name(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def take_out(time, flux, transits, trend_points: int, rng, margin_d: float = 0.02) -> np.ndarray:
    """The light curve without these transits (mid-time, length): in-transit points become the running median plus noise drawn from other points."""
    inside = np.zeros(len(time), bool)
    for t, d in transits:
        inside |= np.abs(time - t) <= d / 2 + margin_d
    inside &= np.isfinite(flux)
    if not inside.any():
        return flux
    hidden = np.where(inside, np.nan, flux)
    rel = detrend(hidden, trend_points)                                      # NaN inside; the trend is bridged there
    good = np.isfinite(rel)
    trend = np.interp(time, time[good], hidden[good] / (1 + rel[good]))
    out = np.array(flux, float)
    out[inside] = trend[inside] * (1 + rng.choice(rel[good], int(inside.sum())))
    return out


def test_a(i: int, n: int, members, cfg, folds, device) -> pd.DataFrame:
    s58, s59, known = (_script(x) for x in ("58_real_vs_injected.py", "59_same_star_copies.py", "49_known_planet_yield.py"))
    folder, lc_dir, cut = known.SEARCHES["99-108"]
    inj = pd.read_csv(PRIV / folder / "injections_recovered.csv")
    ok = (inj["group"] == "clean") & ~inj["tuning"] & inj["snr"].between(10, 25) & (inj["duration"] * 24).between(2, 4)
    pick = inj[ok].drop_duplicates("tic").sample(frac=1, random_state=2026).head(N_STARS)
    rows = []
    for r in pick.iloc[i::n].itertuples():
        time, flux = load_binned(lc_dir / f"TIC{r.tic}_S{r.sector:03d}_SPOC.npz", cfg)
        rng = np.random.default_rng([60, int(r.lc_id)])
        free = s59.free_steps(time, flux, window_starts(flux, cfg), cfg, [])
        near = free[(np.abs(time[free] - r.t0) > 1.0) & (np.abs(time[free] - r.t0) < 3.0)]
        if len(near) < 20:
            continue
        b, u1, u2, t2 = float(r.b), 0.4, 0.25, float(time[rng.choice(near)])
        first = s59.shape(r.depth, r.duration, b, u1, u2, cfg.cadence_days)
        first.t0 = float(r.t0)
        one, fluxes = inject(time, flux, first, cfg.cadence_days)[0], []
        for f in FACTORS:
            q = s59.shape(min(r.depth * f, 0.2), r.duration, b, u1, u2, cfg.cadence_days)
            q.t0 = t2
            fluxes.append(inject(time, one, q, cfg.cadence_days)[0])
        res = search_many([(time, x) for x in [one, *fluxes]], allowed_members(int(r.tic), folds, members), device, cfg)
        sc = [float(s58.best_scores([0], [r.t0], [r.duration], s59.events_of(time, x, q, cfg).assign(lc_id=0))[0]) for x, q in zip([one, *fluxes], res)]
        rows.append(dict(tic=r.tic, snr=r.snr, gap_d=abs(t2 - r.t0), cut=cut, alone=sc[0], **{f"with_{f:g}": v for f, v in zip(FACTORS, sc[1:])}))
    return pd.DataFrame(rows)


def test_b(i: int, n: int, date: str, members, cfg, folds, device) -> pd.DataFrame:
    s58, s59, known = (_script(x) for x in ("58_real_vs_injected.py", "59_same_star_copies.py", "49_known_planet_yield.py"))
    c = pd.concat(map(pd.read_csv, sorted((PRIV / f"same_star_parts_{date}").glob("copies_*.csv"))), ignore_index=True)
    c = c.groupby(["search", "lc_id", "toi"], sort=True).head(COPIES_B)
    toi, out = load_toi_table(), []
    pts = round(cfg.detrend_window_days / cfg.cadence_days)
    for (name, lc_id), g in list(c.groupby(["search", "lc_id"]))[i::n]:
        folder, lc_dir, _ = known.SEARCHES[name]
        lcs = pd.read_csv(PRIV / folder / "injections_recovered.csv", usecols=["lc_id", "tic", "sector"]).set_index("lc_id")
        tic, sector = int(lcs.loc[lc_id, "tic"]), int(lcs.loc[lc_id, "sector"])
        time, flux = load_binned(lc_dir / f"TIC{tic}_S{sector:03d}_SPOC.npz", cfg)
        times = s59.catalogued_transits(toi, tic, time)
        clean, items = take_out(time, flux, times, pts, np.random.default_rng([61, int(lc_id)])), []
        for r in g.itertuples():
            q = s59.shape(r.depth, r.dur, r.b, 0.4, 0.25, cfg.cadence_days)
            q.t0 = r.t0
            items += [(time, inject(time, x, q, cfg.cadence_days)[0]) for x in (flux, clean)]
        res = search_many(items, allowed_members(tic, folds, members), device, cfg)
        sc = [float(s58.best_scores([0], [r.t0], [r.dur], s59.events_of(time, items[2 * j + k][1], res[2 * j + k], cfg).assign(lc_id=0))[0])
              for j, r in enumerate(g.itertuples()) for k in (0, 1)]
        near = [min((abs(r.t0 - t) for t, _ in times), default=99.0) for r in g.itertuples()]
        out.append(g.assign(kept=sc[0::2], taken_out=sc[1::2], near_d=near))
    return pd.concat(out, ignore_index=True)


def change(d: pd.DataFrame, a: str, b: str, seed: int = 0, n: int = 4000) -> tuple[float, float, float, float, float]:
    """share above the cut in a, in b, and b - a with its 95% range over stars (each star counts once)."""
    p = pd.DataFrame(dict(tic=d["tic"], a=(d[a] >= d["cut"]).astype(float), b=(d[b] >= d["cut"]).astype(float))).groupby("tic").mean().to_numpy()
    m = p[np.random.default_rng(seed).integers(len(p), size=(n, len(p)))].mean(axis=1)
    lo, hi = np.percentile(m[:, 1] - m[:, 0], [2.5, 97.5])
    return p[:, 0].mean(), p[:, 1].mean(), (p[:, 1] - p[:, 0]).mean(), lo, hi


def report(a: pd.DataFrame, b: pd.DataFrame, date: str) -> str:
    L = [f"# Does a second dip in the same window lower the score? - {date}", "",
         "AI-assisted (Claude), daily task. Script: `scripts/60_second_dip_in_window.py` (method and rule at its top). Counts only.", "",
         f"## A. Ordinary stars: one artificial transit, alone and with a second one 1-3 days away ({len(a)} stars)", "",
         "| second transit | first one above the cut, alone | with the second | change (95%) | median score alone | with |", "|---|---|---|---|---|---|"]
    for f, text in zip(FACTORS, ("half as deep", "equally deep", "twice as deep")):
        x, y, m, lo, hi = change(a, "alone", f"with_{f:g}")
        L.append(f"| {text} | {x:.2f} | {y:.2f} | {m:+.2f} ({lo:+.2f} to {hi:+.2f}) | {a['alone'].median():.3f} | {a[f'with_{f:g}'].median():.3f} |")
    L += ["", f"## B. Stars with known planets: copies with the star's own transits kept and taken out ({len(b)} copies, {b['tic'].nunique()} stars)", "",
          "| nearest own transit | copies | stars | above the cut, kept | taken out | change (95%) |", "|---|---|---|---|---|---|"]
    for text, m in (("all", b["near_d"] >= 0), ("within 3.5 days", b["near_d"] < 3.5), ("3.5 days or more", b["near_d"] >= 3.5)):
        g = b[m]
        if len(g):
            x, y, c, lo, hi = change(g, "kept", "taken_out")
            L.append(f"| {text} | {len(g)} | {g['tic'].nunique()} | {x:.2f} | {y:.2f} | {c:+.2f} ({lo:+.2f} to {hi:+.2f}) |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True)
    ap.add_argument("--part", help="i/n: score every n-th light curve, starting with the i-th; without it the finished parts are joined")
    args = ap.parse_args(argv)
    folder = PRIV / f"second_dip_parts_{args.date}"                          # private: star numbers
    if args.part:
        import torch
        i, n = map(int, args.part.split("/"))
        torch.set_num_threads(max(1, 16 // n))
        device = torch.device("cpu")
        members = load_members(DATA / "processed" / "models_cf_inv", device)
        cfg, folds = members_pipeline(members), read_folds(DATA / "catalogs" / FOLD_CSV_NAME)
        folder.mkdir(parents=True, exist_ok=True)
        test_a(i, n, members, cfg, folds, device).to_csv(folder / f"a_{i}of{n}.csv", index=False)
        test_b(i, n, args.date, members, cfg, folds, device).to_csv(folder / f"b_{i}of{n}.csv", index=False)
        return
    a, b = (pd.concat(map(pd.read_csv, sorted(folder.glob(f"{k}_*.csv"))), ignore_index=True) for k in "ab")
    text = report(a, b, args.date)
    (ROOT / "results" / f"second_dip_{args.date}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
