# AI-assisted (Claude): how many planets should the search have found? Daily task, 16 Dec 2026.
"""Usage:
    python scripts/33_expected_yield.py --search results/candidates/search_<d> --vetting results/candidates/vetting_injection_<d>.csv --date <d>

Combines (see src/transit_hunter/yields.py) how common planets around M dwarfs are (Kepler; Dressing & Charbonneau 2015), our
stars' sizes, the noise and coverage of each light curve, the measured chance that the search finds a transit of a given
strength above a score cut, and the share of injected planets that pass the checks. Writes results/expected_yield_<d>.md (counts only).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter import yields
from transit_hunter.catalog import load_toi_table
from transit_hunter.config import LC_DIR, ROOT, PipelineConfig
from transit_hunter.dataset import load_binned
from transit_hunter.search import recovered, toi_recovery
from transit_hunter.targets import load_targets

SNR_EDGES = np.array([0, 2, 4, 5.5, 7, 10, 15, 25, np.inf])
KINDS = ["1", "2", "3+"]
LENGTH_EDGES_H = np.array([0, 2, 3, np.inf])   # short transits are found less often at the same SNR


def light_curves(inj: pd.DataFrame, stars: pd.DataFrame, targets: pd.DataFrame, lc_dir: Path):
    """The arrays yields.expected_by_cell needs. Noise per point comes from the injection table: SNR = depth / noise *
    sqrt(points in transit). It uses the points really present, so a gap inside the injected transit adds a little scatter."""
    span = {}
    for s in sorted(inj["sector"].unique()):
        t = [np.load(p)["time"] for p in sorted(lc_dir.glob(f"TIC*_S{int(s):03d}_SPOC.npz"))[:5]]
        span[s] = (min(np.nanmin(x) for x in t), max(np.nanmax(x) for x in t))
    lc = inj[["tic", "sector", "depth", "duration", "snr"]].copy()
    lc["sigma"] = lc["depth"] * np.sqrt(np.maximum(lc["duration"] * 144, 1)) / lc["snr"]
    lc = lc.merge(targets.drop_duplicates("tic")[["tic", "radius", "mass"]], on="tic").merge(stars[["tic", "searched_frac"]], on="tic")
    n_all = lc["tic"].nunique()
    lc = lc[(lc["radius"] > 0) & (lc["mass"] > 0) & np.isfinite(lc["sigma"]) & (lc["sigma"] > 0)]
    star = lc.drop_duplicates("tic").reset_index(drop=True)
    index = pd.Series(star.index, index=star["tic"])
    arrays = dict(star=index[lc["tic"]].to_numpy(), t0=lc["sector"].map(lambda s: span[s][0]).to_numpy(float),
                  t1=lc["sector"].map(lambda s: span[s][1]).to_numpy(float), frac=lc["searched_frac"].to_numpy(float),
                  sigma=lc["sigma"].to_numpy(float))
    return dict(r_star=star["radius"].to_numpy(float), rho=(star["mass"] / star["radius"] ** 3).to_numpy(float)), arrays, n_all


def binned_share(snr, hit) -> np.ndarray:
    b = np.clip(np.searchsorted(SNR_EDGES, snr, side="right") - 1, 0, len(SNR_EDGES) - 2)
    return np.array([np.mean(hit[b == i]) if (b == i).any() else np.nan for i in range(len(SNR_EDGES) - 1)])


def full_chain_share(curve: pd.DataFrame) -> np.ndarray:
    """AI-assisted (Claude), 17 Dec: the share of planets found by the search that pass ALL checks, the pixel ones too
    (scripts/47_full_chain_injection.py --report), for each of our SNR ranges."""
    i = np.searchsorted(curve["snr_lo"].to_numpy(), SNR_EDGES[:-1], side="right") - 1
    return curve["both"].to_numpy()[i]


def known_planets(search: Path, inj: pd.DataFrame, cuts, lc_dir: Path = LC_DIR, r_max: float = 4.0) -> pd.DataFrame:
    """The check against reality: catalogued planets and open candidates (ExoFOP, up to r_max Earth radii) on our stars, by the number of
    their predicted transits that fall in our data, and how many of them have at least one transit above each cut."""
    events = pd.read_csv(search / "events.csv")
    toi = load_toi_table()
    toi = toi[toi["tic"].isin(set(inj["tic"])) & toi["disposition"].isin(["CP", "KP", "PC", "APC"]) & (toi["rp_earth"] <= r_max)]
    cfg, info = PipelineConfig(max_nan_frac=0.25), {}
    for x in inj[inj["tic"].isin(set(toi["tic"]))].itertuples():
        t, f = load_binned(lc_dir / f"TIC{x.tic}_S{int(x.sector):03d}_SPOC.npz", cfg)
        info[x.lc_id] = (x.tic, t, np.isfinite(f))
    rec = {c: toi_recovery(events[events["score"] >= c], info, toi).groupby("toi")["recovered"] for c in cuts}
    n = rec[cuts[0]].size()
    kind = pd.Series(np.where(n >= 3, "3+", n.astype(str)), index=n.index)
    return pd.DataFrame({"known": kind.value_counts(), **{c: g.any().groupby(kind).sum() for c, g in rec.items()}}).reindex(KINDS).fillna(0).astype(int)


# AI-assisted (Claude), 22 Dec: moved out of main() so that script 56 (which older sectors are worth searching) uses the same rule
def found_function(rep: pd.DataFrame, hit: np.ndarray, vetted: np.ndarray):
    """found_at(snr, duration in days) for yields.expected_by_cell: share of injected transits found (`hit`), by SNR and length, times the share that passes the checks."""
    overall = binned_share(rep["snr"].to_numpy(), hit)
    length = np.clip(np.searchsorted(LENGTH_EDGES_H, rep["duration"].to_numpy() * 24, side="right") - 1, 0, 2)
    by_len = [binned_share(rep["snr"].to_numpy()[length == i], hit[length == i]) for i in range(3)]
    by_len = np.array([np.where(np.isfinite(x), x, overall) for x in by_len])   # (length, SNR)

    def found_at(snr, dur):
        each = np.array([yields.curve(snr, SNR_EDGES, row * vetted) for row in by_len])
        i = np.clip(np.searchsorted(LENGTH_EDGES_H, dur * 24, side="right") - 1, 0, 2)
        return each[i, np.arange(len(snr))]
    return found_at


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", type=Path, required=True)
    ap.add_argument("--vetting", type=Path)
    ap.add_argument("--pass-curve", type=Path, help="17 Dec: pass_curve.csv of script 47 instead of --vetting: all checks, not only the light-curve ones")
    ap.add_argument("--date", required=True)
    ap.add_argument("--cuts", type=float, nargs="+", default=[0.96, 0.9, 0.7, 0.5])
    ap.add_argument("--n", type=int, default=40)
    # AI-assisted (Claude), 17 Dec: below ~1.5 h there are almost no artificial planets (< 1%), and no real planet was found there (script 49)
    ap.add_argument("--min-hours", type=float, default=1.0, help="shorter transits count as never found (1.0 = what the search drops)")
    ap.add_argument("--lc-dir", type=Path, default=LC_DIR)      # 16 Dec: another search, e.g. data/processed/lc_older
    ap.add_argument("--targets", type=Path, help="its star list (default: the main one)")
    ap.add_argument("--md", type=Path, help="output file (default results/expected_yield_<date>.md)")
    a = ap.parse_args(argv)
    if not (a.vetting or a.pass_curve):
        ap.error("give --vetting or --pass-curve")
    inj = pd.read_csv(a.search / "injections_recovered.csv")
    events = pd.read_csv(a.search / "injected_events.csv")
    stars, lcs, n_all = light_curves(inj, pd.read_csv(a.search / "stars.csv"), load_targets(a.targets) if a.targets else load_targets(), a.lc_dir)
    if a.pass_curve:
        vetted = full_chain_share(pd.read_csv(a.pass_curve))
    else:
        vet = pd.read_csv(a.vetting)
        vetted = binned_share(vet["snr"].to_numpy(), vet["flags"].isna().to_numpy())
        vetted = np.where(np.isfinite(vetted), vetted, np.nanmin(vetted))   # not measured below SNR 7: the lowest measured share
    rep = inj[~inj["tuning"]]
    mid = rep[rep["b"] < 0.5]
    factor = float((mid["depth"] / mid["rp"] ** 2).median())
    ok = rep["snr"] >= 7
    out, curves = {}, {}
    for c in a.cuts:
        hit = recovered(rep, events[events["score"] >= c])
        curves[c] = binned_share(rep["snr"].to_numpy(), hit)
        print(f"cut {c}: by duration at SNR >= 7",
              pd.Series(hit[ok]).groupby(pd.cut(rep.loc[ok, "duration"].to_numpy() * 24, [0, 1.5, 2, 3, 4, 6, 24])).mean().round(2).to_dict())
        found_at = found_function(rep, hit, vetted)
        out[c] = yields.expected_by_cell(stars, lcs, found_at,
                                         np.random.default_rng(0), n=a.n, depth_factor=factor, min_duration_d=a.min_hours / 24)
    rng = np.random.default_rng(1)
    rates = yields.draw_rates(rng, 4000)

    def total(cell):      # median and 68% range over the occurrence errors
        d = np.tensordot(rates, cell, axes=([1, 2], [0, 1]))
        return float(np.median(d)), *np.percentile(d, [16, 84]), d

    first = out[a.cuts[0]]
    lines = [f"# How many planets should the search have found? - {a.date}", "",
             "AI-assisted (Claude), daily task. Script: `scripts/33_expected_yield.py`. Counts only.", "",
             f"{len(stars['r_star']):,} of {n_all:,} searched M dwarfs (the others have no radius or mass), {len(lcs['star']):,} light curves. Planet "
             "frequencies: Dressing & Charbonneau 2015 (Kepler M dwarfs), 0.5-4 Earth radii, periods 0.5-200 days. Larger planets "
             "and longer periods are not included.", "",
             "## Expected number of planets", "",
             f"`crossing`: planets that cross their star at least once in searched data. `found`: at least one transit above the score cut that also passes the {'light-curve and pixel' if a.pass_curve else 'light-curve'} checks."
             + (f" Transits shorter than {a.min_hours:g} hours are counted as never found." if a.min_hours > 1 else ""),
             "", "| transits in our data | crossing | " + " | ".join(f"found, score >= {c:g}" for c in a.cuts) + " |",
             "|---|---|" + "---|" * len(a.cuts)]
    for k in KINDS:
        f = [total(out[c][f"found_{k}"]) for c in a.cuts]
        lines.append(f"| {k} | {total(first[f'seen_{k}'])[0]:.1f} | " + " | ".join(f"{x[0]:.2f} ({x[1]:.2f}-{x[2]:.2f})" for x in f) + " |")
    known = known_planets(a.search, inj, a.cuts, a.lc_dir)
    lines += ["", "Median, and in brackets the 68% range, over the errors of the planet frequencies alone.", "",
              "## Check against the planets already known", "",
              "Catalogued planets and open candidates (ExoFOP) up to 4 Earth radii on the same stars, by how many of their predicted transits fall "
              "in our data. The checks are not applied here. TESS chose many of these stars because a planet was already suspected, so this "
              "number can be higher than for stars picked at random.", "",
              "| transits in our data | known | " + " | ".join(f"found, score >= {c:g}" for c in a.cuts) + " |",
              "|---|---|" + "---|" * len(a.cuts),
              *[f"| {k} | " + " | ".join(str(v) for v in known.loc[k]) + " |" for k in KINDS], "",
              "One or two transits (what this project looks for):", "",
              "| score cut | expected, all planets | already known among the found |", "|---|---|---|"]
    for c in a.cuts:
        d = total(out[c]["found_1"] + out[c]["found_2"])
        lines.append(f"| {c:g} | {d[0]:.1f} ({d[1]:.1f}-{d[2]:.1f}) | {int(known.loc[['1', '2'], c].sum())} |")
    lines += ["",
              "## Where they would be (one or two transits, first score cut)", "",
              "| radius (Earth) | " + " | ".join(f"{lo:g}-{hi:g} d" for lo, hi in zip(yields.PERIOD_EDGES, yields.PERIOD_EDGES[1:])) + " |",
              "|---|" + "---|" * 5]
    cell = yields.RATE / 100 * (first["found_1"] + first["found_2"])
    for (lo, hi), r in zip(zip(yields.RADIUS_EDGES, yields.RADIUS_EDGES[1:]), cell):
        lines.append(f"| {lo:g}-{hi:g} | " + " | ".join(f"{v:.3f}" for v in r) + " |")
    lines += ["", "## Inputs", "", "| transit SNR | " + " | ".join(f"found, score >= {c:g}" for c in a.cuts) + " | passes the checks |",
              "|---|" + "---|" * (len(a.cuts) + 1)]
    for i, (lo, hi) in enumerate(zip(SNR_EDGES, SNR_EDGES[1:])):
        lines.append(f"| {lo:g}-{hi:g} | " + " | ".join(f"{curves[c][i]:.2f}" for c in a.cuts) + f" | {vetted[i]:.2f} |")
    lines += ["", f"Median noise per 10-minute point: {np.median(lcs['sigma']) * 1e3:.1f} parts per thousand. Central transits are {factor:.2f} x (Rp/Rs)^2 deep. "
              + ("The share that passes the checks is measured on artificial planets that the search found, with all checks (`scripts/47_full_chain_injection.py`)."
                 if a.pass_curve else "The share that passes the checks was not measured below SNR 7; the value at 7-10 is used there, which is probably too high.")]
    md = a.md or ROOT / "results" / f"expected_yield_{a.date}.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
