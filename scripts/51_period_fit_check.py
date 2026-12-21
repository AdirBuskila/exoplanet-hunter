# AI-assisted (Claude), 21 Dec 2026: is the size from a folded dip right? Tested on planets with published sizes.
"""Usage: python scripts/51_period_fit_check.py [--n 24] [--md results/period_fit_check_<date>.md]

Confirmed planets of our M dwarf lists (ExoFOP disposition CP / KP) with a clear dip: BLS within 2% of the known period (ExoFOP's mid-time
drifts too far over the years to start from it), then the same refinement, size grid and odd/even test as script 50 (own 2-minute data only). Compares the size with ExoFOP's."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter import period_fit as pf
from transit_hunter.config import CATALOG_DIR, DATA, PipelineConfig
from transit_hunter.dataset import load_binned
from transit_hunter.download import star_light_curves
from transit_hunter.inject import star_density
from transit_hunter.single_period import quantiles, radius_earth


def one(r):
    segs = [load_binned(p, PipelineConfig(max_nan_frac=0.25)) for _, p in sorted(star_light_curves(int(r["tic"])).items())]
    t, f, e = pf.join(segs)
    T = r["duration"] / 24
    b = pf.bls(t, f, e, pf.frequency_periods(0.98 * r["period"], 1.02 * r["period"], T, t[-1] - t[0]), [0.7 * T, T])
    fit = pf.refine(t, f, e, b["period"], b["t0"], b["duration"], n=21)
    if fit["snr"] < 15:
        return None
    rho = star_density(r["mass"], r["radius"])
    ks = np.exp(np.linspace(np.log(0.03), np.log(0.8), 60))
    g = pf.size_grid(t, f, e, fit, rho, ks=ks, n_rho=5, n_b=31)
    g = pf.size_grid(t, f, e, fit, rho, ks=ks, n_rho=5, n_b=31, inflate=max(1.0, np.sqrt(g["chi2"] / g["n"])))
    q = radius_earth(quantiles(g["k"], g["weight"], [0.025, 0.5, 0.975]), r["radius"])
    rep = pf.report(t, f, e, fit)
    return dict(name=r["name"], snr=fit["snr"], published=r["rp"], low=q[0], size=q[1], high=q[2],
                p_grazing=float(g["weight"][g["b"] > 1 - g["k"]].sum()), odd_even_sigma=rep["odd_even_sigma"])


def planets(n: int) -> list[dict]:
    """Confirmed planets around our M dwarfs, one per star, deepest dips first (star's size and mass as ExoFOP gives them)."""
    c = pd.read_csv(CATALOG_DIR / "exofop_toi.csv", low_memory=False)
    s = pd.concat([pd.read_csv(p) for p in [CATALOG_DIR / "mdwarf_targets.csv", *sorted(DATA.glob("catalogs_*/mdwarf_targets.csv"))]])
    col = {"TIC ID": "tic", "TOI": "name", "Period (days)": "period", "Duration (hours)": "duration",
           "Planet Radius (R_Earth)": "rp", "Stellar Radius (R_Sun)": "radius", "Stellar Mass (M_Sun)": "mass", "Depth (ppm)": "depth"}
    c = c[c["TIC ID"].isin(s["tic"]) & c["TFOPWG Disposition"].isin(["CP", "KP"])][list(col)].rename(columns=col)
    c = c[(c["period"] > 1) & c[["duration", "rp", "radius", "mass"]].notna().all(axis=1)]
    return c.sort_values("depth", ascending=False).drop_duplicates("tic").head(n).to_dict("records")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--md", type=Path)
    a = ap.parse_args(argv)
    with ProcessPoolExecutor(12) as pool:
        d = pd.DataFrame([r for r in pool.map(one, planets(a.n)) if r])
    d["ratio"] = d["size"] / d["published"]
    inside = (d["low"] <= d["published"]) & (d["published"] <= d["high"])
    line = (f"{len(d)} planets with a folded signal of 15 or more: size / published size median {d['ratio'].median():.2f} "
            f"(middle 68%: {d['ratio'].quantile(0.16):.2f} to {d['ratio'].quantile(0.84):.2f}); published size inside our 95% range: "
            f"{inside.sum()} of {len(d)}; called grazing (more than 95% sure): {(d['p_grazing'] > 0.95).sum()}; "
            f"odd and even transits differ by more than 4 sigma: {(d['odd_even_sigma'] > 4).sum()}.")
    print(d.round(2).to_string(index=False)); print(line)
    if a.md:
        a.md.write_text("# Size from a folded dip, tested on confirmed planets\n\nAI-assisted (Claude), script 51. Sizes in Earth radii.\n\n"
                        + line + "\n\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [d.columns, ["---"] * d.shape[1], *d.round(2).to_numpy()]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
