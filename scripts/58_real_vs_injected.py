# AI-assisted (Claude): do real planet transits get the same score as artificial ones of equal strength and length? Daily task, 23 Dec 2026.
"""Usage:
    python scripts/58_real_vs_injected.py --date <d>      under a minute; writes results/real_vs_injected_<d>.md (counts only)

Every expected number of planets (script 33) assumes that the search sees a real transit as easily as an artificial one. Script 49 tests this
with a coarse table. Here each real transit (catalogued planets up to 4 Earth radii, all searches) is compared with its own "twins": artificial
transits of the same search with nearly the same length and signal-to-noise ratio (SNR). Its rank = the share of twins with a lower score. If
real and artificial transits are alike, the ranks average 0.5.
Several transits of one planet are averaged first, and planets are resampled by star (bootstrap), because they are not independent.
Rule, written before the ranks were calculated (but after seeing in script 49's table that sectors 28-30 found 0 of 16): there is a difference if
the 95% range of the average rank, all searches together, leaves out 0.5.
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.config import RESULTS_DIR, ROOT

MIN_SNR, MIN_HOURS, MAX_HOURS = 7.0, 1.5, 9.2      # findable, not below the length limit of the search, not above the training lengths
WIDTH, MIN_TWINS = 1.25, 20                        # a twin differs by at most this factor in SNR and in length


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name[3:-3], Path(__file__).with_name(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def best_scores(lc_id, t, dur, events: pd.DataFrame) -> np.ndarray:
    """Highest score of an event that touches [t - dur, t + dur]; 0 without one. The same rule for real and artificial transits."""
    by = {k: g[["t_start", "t_end", "score"]].to_numpy() for k, g in events.groupby("lc_id")}
    out = np.zeros(len(t))
    for i, (k, m, d) in enumerate(zip(lc_id, t, dur)):
        g = by.get(k)
        if g is not None:
            s = g[(g[:, 0] <= m + d) & (g[:, 1] >= m - d), 2]
            out[i] = s.max() if len(s) else 0.0
    return out


def compare(real: pd.DataFrame, twins: pd.DataFrame, cut: float) -> pd.DataFrame:
    """rank (ties count half) and the twins' chance to be above the cut, per real transit. Both tables: snr, dur (days), score."""
    ls, ld, sc = np.log(twins["snr"].to_numpy()), np.log(twins["dur"].to_numpy()), twins["score"].to_numpy()
    w, rows = np.log(WIDTH), []
    for r in real.itertuples():
        s = sc[(np.abs(ls - np.log(r.snr)) <= w) & (np.abs(ld - np.log(r.dur)) <= w)]
        ok = len(s) >= MIN_TWINS
        rows.append((len(s), ((s < r.score).mean() + (s == r.score).mean() / 2) if ok else np.nan, (s >= cut).mean() if ok else np.nan))
    return real.assign(**dict(zip(("twins", "rank", "chance"), map(np.array, zip(*rows)))), found=real["score"] >= cut)


def average(d: pd.DataFrame, column: str) -> float:
    return float(d.groupby(["search", "toi"])[column].mean().mean())


def star_range(d: pd.DataFrame, column: str, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% range of the average over planets, resampling whole stars."""
    p = d.groupby(["search", "toi", "tic"], as_index=False)[column].mean()
    g = p.groupby("tic")[column].agg(["sum", "count"]).to_numpy()
    pick = np.random.default_rng(seed).integers(len(g), size=(n, len(g)))
    m = g[pick].sum(axis=1)
    return tuple(np.percentile(m[:, 0] / m[:, 1], [2.5, 97.5]))


def row(name: str, d: pd.DataFrame) -> str:
    lo, hi = star_range(d, "rank")
    dl, dh = star_range(d.assign(diff=d["found"] - d["chance"]), "diff")
    return (f"| {name} | {len(d)} | {d.groupby(['search', 'toi']).ngroups} | {average(d, 'rank'):.2f} ({lo:.2f}-{hi:.2f}) | {average(d, 'chance'):.2f} | "
            f"{average(d, 'found'):.2f} | {dl:+.2f} to {dh:+.2f} |")


def report(d: pd.DataFrame, date: str, dropped: int) -> str:
    head = ["| {} | transits | planets | average rank (95% range) | above the cut: artificial twins | above the cut: real | difference (95%) |", "|---|---|---|---|---|---|---|"]
    lines = [f"# Does the search see real transits as easily as artificial ones? - {date}", "",
             "AI-assisted (Claude), daily task. Script: `scripts/58_real_vs_injected.py` (method and rule at its top). Counts only.", "",
             f"Catalogued planets up to 4 Earth radii, transits with SNR {MIN_SNR:g} or more and {MIN_HOURS:g}-{MAX_HOURS:g} hours long. {dropped} more had fewer than {MIN_TWINS} twins.", "",
             head[0].format("sectors"), head[1]]
    lines += [row(n, g) for n, g in d.groupby("search", sort=False)] + [row("**all**", d)]
    h = d["dur"] * 24
    for title, parts in (("length", [("1.5-2 h", h < 2), ("2-3 h", (h >= 2) & (h < 3)), ("over 3 h", h >= 3)]),
                         ("SNR", [("7-10", d["snr"] < 10), ("10-15", (d["snr"] >= 10) & (d["snr"] < 15)), ("over 15", d["snr"] >= 15)])):
        lines += ["", head[0].format(title), head[1]] + [row(n, d[m]) for n, m in parts if m.any()]
    if "n_transits" in d:        # added AFTER the first result: only planets with 1-2 transits count in the expected number
        few = d["n_transits"] <= 2
        lines += ["", "Added after the tables above were seen:", "", head[0].format("transits of the planet in our data"), head[1]]
        lines += [row(n, d[m]) for n, m in (("1-2", few), ("3 or more", ~few)) if m.any()]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True)
    a = ap.parse_args(argv)
    known, parts = _script("49_known_planet_yield.py"), []
    for name, (folder, _, cut) in known.SEARCHES.items():
        f = RESULTS_DIR / "candidates" / folder
        real = known.known_transits(name).rename(columns=dict(duration_days="dur"))
        real["n_transits"] = real.groupby("toi")["toi"].transform("size")
        real = real[(real["snr"] >= MIN_SNR) & real["dur"].between(MIN_HOURS / 24, MAX_HOURS / 24)]
        if real.empty:
            continue
        cols = ["lc_id", "t_start", "t_end", "score"]
        inj = pd.read_csv(f / "injections_recovered.csv")
        twins = inj[~inj["tuning"] & (inj["snr"] > 0)].rename(columns=dict(duration="dur"))
        twins = twins.assign(score=best_scores(twins["lc_id"], twins["t0"], twins["dur"], pd.read_csv(f / "injected_events.csv", usecols=cols)))
        real = real.assign(score=best_scores(real["lc_id"], real["t_pred"], real["dur"], pd.read_csv(f / "events.csv", usecols=cols)))
        parts.append(compare(real, twins, cut))
    d = pd.concat(parts, ignore_index=True)
    d.to_csv(RESULTS_DIR / "candidates" / "real_vs_injected_transits.csv", index=False)      # private: star numbers
    text = report(d[d["rank"].notna()], a.date, int(d["rank"].isna().sum()))
    (ROOT / "results" / f"real_vs_injected_{a.date}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
