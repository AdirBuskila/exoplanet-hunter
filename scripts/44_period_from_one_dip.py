# AI-assisted (Claude): how well does ONE dip tell the planet's size and orbital period? Checked on real planets. 17 Dec 2026.
"""For a candidate seen once we want to say "about this big, and probably this orbital period". Before saying it about a candidate, the
method (src/transit_hunter/single_period.py) is tested on real planets and candidates whose period IS known (27 days or longer): it gets
one dip from one sector, the star's density from the TESS Input Catalog, and nothing else.

Sample: the clear transits (signal-to-noise ratio >= 7) of script 38 with a catalogued period. Because only periods >= 27 days were chosen
there, the method is told "at least 27 days" as well; a shorter period that the rest of the sector rules out is dropped in any case.
The stellar density gets an error of 20% (the catalogue's masses and radii are good to ~5% for small stars, worse for evolved ones).

Rules, written before any number was seen:
  1. "The ranges are honest" if the true period lies in the 68% range and in the 95% range as often as it should, within what luck allows
     for this number of stars (95% binomial range). If not, the error ranges must not be quoted for a candidate without a warning.
  2. "One dip tells the period" only if the typical error factor is smaller than that of a constant guess (the median period of the other
     stars), whole 95% range over stars.
  3. The size is right if the typical difference from the catalogue's Rp/Rs (square root of the depth) is below 15%.

Added AFTER the first result (rule 1 failed): many catalogue periods are not periods. If a planet was seen twice, two years apart, ExoFOP lists
the two years; the planet may have crossed 20 times in between. So the same two rules are applied once more to the planets whose period was
measured independently: NASA Exoplanet Archive, same star, catalogue period = a whole number n of published periods (within 0.005 orbits).

Usage (CPU, ~15 min, cached):
    python scripts/44_period_from_one_dip.py --md results/period_from_one_dip_<date>.md --png results/period_from_one_dip_<date>.png
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from transit_hunter.config import DATA, PipelineConfig
from transit_hunter.download import lc_path
from transit_hunter.inject import star_density
from transit_hunter.metrics import FINDABLE_SNR

FOLDER = DATA / "processed" / "known_transits"
CACHE = DATA / "processed" / "period_from_one_dip.csv"
RHO_ERR, P_MIN = 0.2, 27.0
Q = [0.025, 0.16, 0.5, 0.84, 0.975]


def sample() -> pd.DataFrame:
    w = pd.read_csv(FOLDER / "windows.csv")
    w = w[(w["kind"] == "transit") & (w["snr"] >= FINDABLE_SNR) & (w["group"] == "long")][["toi", "tic", "sector", "snr", "t0"]]
    t = pd.read_csv(FOLDER / "transits.csv")[["toi", "disposition", "period", "duration_days", "depth_ppm", "teff"]]
    w = w.merge(t, on="toi", validate="1:1")
    cache = FOLDER / "tic_params.csv"
    if not cache.exists():
        from transit_hunter.targets import fetch_tic_params
        fetch_tic_params(sorted(set(w["tic"]))).to_csv(cache, index=False)
    s = pd.read_csv(cache)[["tic", "radius", "mass"]]
    w = w.merge(s, on="tic", how="left")
    w["rho"] = [star_density(m, r) for m, r in zip(w["mass"], w["radius"])]
    return w[w["period"] >= P_MIN].reset_index(drop=True)


def one(r: dict) -> dict:
    from transit_hunter.dataset import load_binned
    from transit_hunter.single_period import cdf_at, fit_shape, period_draws, quantiles, transit_excluded
    cfg = replace(PipelineConfig(), max_nan_frac=0.25)
    out = dict(toi=r["toi"])
    if not np.isfinite(r["rho"]):
        return {**out, "note": "no stellar density"}
    try:
        time, flux = load_binned(lc_path(r["tic"], int(r["sector"]), out_dir=FOLDER / "lc"), cfg)
        s = fit_shape(time, flux, r["t0"] - r["duration_days"] / 2, r["t0"] + r["duration_days"] / 2)
    except Exception as e:
        return {**out, "note": f"{type(e).__name__}: {e}"[:80]}
    T, k, t0 = (float(np.median(s[v])) for v in ("dur", "k", "t0"))
    ex = transit_excluded([(time, flux)], t0, T, k ** 2)
    d = period_draws(s, r["rho"], RHO_ERR, np.random.default_rng(int(r["tic"]) % 2 ** 32), p_min=P_MIN, excluded=ex)
    q = quantiles(d["period"], d["weight"], Q)
    return {**out, "note": "ok", "fit_dur": T, "fit_k": k, "fit_b": float(np.median(s["b"])), "beta": s["beta"], "accepted": s["accepted"],
            "n_eff": d["n_eff"], "cdf": cdf_at(d["period"], d["weight"], r["period"]),
            "cdf_pub": cdf_at(d["period"], d["weight"], r["pub_period"]) if np.isfinite(r["pub_period"]) else np.nan, **{f"p{i}": float(v) for i, v in enumerate(q)}}


def published(w: pd.DataFrame) -> pd.DataFrame:
    """Adds `pub_period` (NaN if none) and `pub_n` (catalogue period / published period) from the NASA Exoplanet Archive."""
    files = sorted((DATA / "catalogs").glob("nasa_periods_*.csv"))
    if not files:
        import io
        import urllib.parse
        from transit_hunter.targets import EXOARCHIVE_TAP, _get
        q = "select pl_name,tic_id,pl_orbper from pscomppars where pl_orbper > 10 and tic_id is not null"
        files = [DATA / "catalogs" / f"nasa_periods_{pd.Timestamp.now():%Y-%m-%d}.csv"]
        pd.read_csv(io.BytesIO(_get(EXOARCHIVE_TAP + "?" + urllib.parse.urlencode({"query": q, "format": "csv"})))).to_csv(files[0], index=False)
    a = pd.read_csv(files[-1])
    return match_published(w, pd.to_numeric(a["tic_id"].astype(str).str.replace("TIC", "").str.strip(), errors="coerce"), a["pl_orbper"])


def match_published(w: pd.DataFrame, tics, periods, tol: float = 0.005) -> pd.DataFrame:
    by = pd.DataFrame(dict(tic=np.asarray(tics), p=np.asarray(periods, float))).dropna().groupby("tic")["p"].apply(list)
    pub, num = [], []
    for tic, per in zip(w["tic"], w["period"]):
        hits = [(round(per / p), p) for p in by.get(tic, []) if round(per / p) >= 1 and abs(per / p - round(per / p)) < tol]
        n, p = min(hits) if hits else (np.nan, np.nan)
        pub.append(p), num.append(n)
    return w.assign(pub_period=pub, pub_n=num)


def luck(p: float, n: int) -> tuple[float, float]:
    from scipy.stats import binom
    return binom.ppf(0.025, n, p) / n, binom.ppf(0.975, n, p) / n


def factor(est, true):
    return np.exp(np.abs(np.log(np.asarray(est) / np.asarray(true))))


def boot(values, rng, n: int = 4000):
    v = np.asarray(values)
    return np.percentile(np.median(v[rng.integers(0, len(v), (n, len(v)))], axis=1), [2.5, 97.5])


def report(d: pd.DataFrame, date: str) -> str:
    ok = d[(d["note"] == "ok") & np.isfinite(d["p2"])].reset_index(drop=True)
    rng = np.random.default_rng(0)
    out = ["# What does one dip tell about the planet?", "",
           f"AI-assisted (Claude), `scripts/44_period_from_one_dip.py`, {date}. {len(ok)} real planets and candidates with a known period of 27 days or more, one clear dip each "
           f"({len(d) - len(ok)} of {len(d)} could not be used).", "",
           "## Are the ranges honest?", "", "| Sample | number | True period inside the 68% range | luck allows | inside the 95% range | luck allows | true period longer than the middle estimate |", "|---|---|---|---|---|---|---|"]
    conf = ok["disposition"].isin(["CP", "KP"])
    groups = [("all", np.ones(len(ok), bool)), ("confirmed planets", conf), ("open candidates", ~conf),
              ("strength 7-15", ok["snr"] < 15), ("strength > 15", ok["snr"] >= 15),
              ("period 27-60 d", ok["period"] < 60), ("period > 60 d", ok["period"] >= 60)]
    for name, m in groups:
        g, n = ok[m], int(np.sum(m))
        if n < 5:
            continue
        in68, in95 = ((g["cdf"] > 0.16) & (g["cdf"] < 0.84)).mean(), ((g["cdf"] > 0.025) & (g["cdf"] < 0.975)).mean()
        a, b = luck(0.68, n), luck(0.95, n)
        out.append(f"| {name} | {n} | {in68:.0%} | {a[0]:.0%} to {a[1]:.0%} | {in95:.0%} | {b[0]:.0%} to {b[1]:.0%} | {(g['cdf'] > 0.5).mean():.0%} |")
    out += ["", "## How good is the period?", ""] + period_table(ok, rng)
    if "pub_period" in ok:
        m = ok[np.isfinite(ok["pub_period"])]
        wrong, short = m[m["pub_n"] > 1], m[m["pub_period"] < P_MIN]
        m = m[m["pub_period"] >= P_MIN].assign(period=lambda x: x["pub_period"]).reset_index(drop=True)
        m["cdf"] = m["cdf_pub"]
        out += ["", "## Only planets with an independently published period (added after the first result)", "",
                f"NASA Exoplanet Archive: {len(m) + len(short)} of the {len(ok)} have one. For {len(wrong)} of them the catalogue period is {int(wrong['pub_n'].min())} to {int(wrong['pub_n'].max())} times too long "
                f"(the time between two dips that were seen, not the orbit). {len(short)} have a true period below 27 days and are left out here, because the method was told at least 27 days.", "",
                "| number | inside the 68% range | luck allows | inside the 95% range | luck allows | true period longer than the middle estimate |", "|---|---|---|---|---|---|"]
        n, c = len(m), m["cdf"]
        x, y = luck(0.68, n), luck(0.95, n)
        out += [f"| {n} | {((c > 0.16) & (c < 0.84)).mean():.0%} | {x[0]:.0%} to {x[1]:.0%} | {((c > 0.025) & (c < 0.975)).mean():.0%} | {y[0]:.0%} to {y[1]:.0%} | {(c > 0.5).mean():.0%} |", ""]
        out += period_table(m, rng)
    rk = ok["fit_k"] / np.sqrt(ok["depth_ppm"] * 1e-6) - 1
    rt = ok["fit_dur"] / ok["duration_days"] - 1
    out += ["", "## Size and length of the dip against the catalogue", "", "| Quantity | Typical difference | Tilt (median of fit / catalogue) |", "|---|---|---|",
            f"| Rp/Rs | {np.median(np.abs(rk)):.1%} | {1 + np.median(rk):.2f} |", f"| Length | {np.median(np.abs(rt)):.1%} | {1 + np.median(rt):.2f} |"]
    return "\n".join(out) + "\n"


def period_table(ok: pd.DataFrame, rng) -> list[str]:
    const = np.array([np.median(np.delete(ok["period"].to_numpy(), i)) for i in range(len(ok))])
    e1, e0 = factor(ok["p2"], ok["period"]), factor(const, ok["period"])
    i = rng.integers(0, len(ok), (4000, len(ok)))
    diff = np.percentile(np.median(e1[i], axis=1) - np.median(e0[i], axis=1), [2.5, 97.5])
    out = ["Error factor 2 = twice too long or half of the truth.", "", "| Method | Typical error factor | 95% range | within a factor of 2 |", "|---|---|---|---|"]
    for name, e in (("From one dip (middle estimate)", e1), ("Constant guess", e0)):
        lo, hi = boot(e, rng)
        out.append(f"| {name} | {np.median(e):.2f} | {lo:.2f} to {hi:.2f} | {(e < 2).mean():.0%} |")
    r = np.corrcoef(np.log(ok["p2"]), np.log(ok["period"]))[0, 1]
    return out + ["", f"Difference of the typical factors: {np.median(e1) - np.median(e0):+.2f} ({diff[0]:+.2f} to {diff[1]:+.2f}). The 68% range is typically a factor "
                  f"{np.median(ok['p3'] / ok['p1']):.1f} wide from end to end. Correlation of estimate and truth (logarithms): {r:.2f}."]


def picture(d: pd.DataFrame, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ok = d[(d["note"] == "ok") & np.isfinite(d["p2"])]
    m = np.isfinite(ok["pub_period"])
    cat, ok = ok[~m | (ok["pub_n"] > 1)], ok[m & (ok["pub_period"] >= P_MIN)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    x, y = ok["pub_period"], ok["p2"]
    ax[0].plot(cat["period"], cat["p2"], "x", ms=4, color="#c9825a", label="listed period, not confirmed or known to be wrong")
    ax[0].errorbar(x, y, yerr=[y - ok["p1"], ok["p3"] - y], fmt="o", ms=3, lw=0.6, color="#2a6fbb", ecolor="#a9c6e6", label="period measured independently (line: 68% range)")
    lim = [20, 2000]
    ax[0].plot(lim, lim, color="#444", lw=1)
    ax[0].set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="known period [days]", ylabel="period estimated from one dip [days]",
              title="Period from one dip against the known period")
    ax[0].legend(fontsize=7, loc="upper left")
    n, _, _ = ax[1].hist(ok["cdf_pub"], bins=10, range=(0, 1), color="#2a6fbb", edgecolor="white")
    ax[1].axhline(len(ok) / 10, color="#444", lw=1)
    ax[1].text(0.02, len(ok) / 10 * 1.04, "honest: this line", fontsize=8, color="#444")
    ax[1].set(xlabel="where the true period falls in the estimated range (0 = bottom, 1 = top)", ylabel="number of planets", title="Are the ranges honest? (independently measured periods)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--md")
    ap.add_argument("--png")
    ap.add_argument("--date", default=pd.Timestamp.now().strftime("%Y-%m-%d"))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    w = published(sample())
    if a.limit:
        w = w.head(a.limit)
    if CACHE.exists() and not a.limit:
        res = pd.read_csv(CACHE)
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            res = pd.DataFrame(list(pool.map(one, w.to_dict("records"))))
        if not a.limit:
            res.to_csv(CACHE, index=False)
    d = w.merge(res, on="toi", validate="1:1")
    print(d["note"].value_counts().to_string())
    text = report(d, a.date)
    print(text)
    if a.md:
        open(a.md, "w", encoding="utf-8").write(text)
    if a.png:
        picture(d, a.png)


if __name__ == "__main__":
    main()
