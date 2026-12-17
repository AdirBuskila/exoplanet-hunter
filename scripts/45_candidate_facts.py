# AI-assisted (Claude): fact sheet of one candidate star: size, length and possible orbital period from its single dip. 17 Dec 2026.
"""Usage (writes only to the PRIVATE, git-ignored folder):
    python scripts/45_candidate_facts.py --events <candidates.csv> --tic <star> --out-dir results/candidates/facts [--companion-tic <star>]

Fits the dip (src/transit_hunter/single_period.py, tested on real planets in script 44), throws out every period that would need a dip where
the star's other light curves (2-minute data and the cached full-frame light curves of script 23) show none, and writes the numbers a
follow-up observer or an ExoFOP entry needs. With --companion-tic the same dip is also read as a dip of that neighbour: it then is
shallower by the brightness ratio of the two stars, and the neighbour's own radius and density are used.

These are the properties IF the dip is a planet. Nothing here is evidence that it is one.
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.config import CATALOG_DIR, BTJD_OFFSET, PipelineConfig
from transit_hunter.dataset import load_binned
from transit_hunter.download import star_light_curves
from transit_hunter.inject import star_density
from transit_hunter.single_period import fit_shape, period_draws, quantiles, radius_earth, transit_excluded

Q = [0.025, 0.16, 0.5, 0.84, 0.975]
RHO_ERR, R_ERR = 0.2, 0.05


def ffi_cached(tic: int, skip) -> dict:
    spec = importlib.util.spec_from_file_location("s23", Path(__file__).with_name("23_other_sectors.py"))
    s23 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s23)
    out = {}
    for p in sorted(s23.FFI_DIR.glob(f"TIC{tic}_S*_*.npz")):
        s, src = int(p.name.split("_S")[1][:3]), p.stem.split("_")[-1]
        if s not in skip and s not in {a for a, _ in out}:
            with np.load(p) as z:
                out[(s, src)] = s23.to_grid(z["time"], z["flux"], float(z["exp_d"]))
    return out


def host_rows(name: str, shape: dict, r_star: float, m_star: float, dilution: float, ex, seed: int = 0) -> list[tuple]:
    """Planet properties if the dip belongs to this star. dilution: light of our star / light of this star."""
    rng = np.random.default_rng(seed)
    s = {**shape, "k": shape["k"] * np.sqrt(dilution)}
    d = period_draws(s, star_density(m_star, r_star), RHO_ERR, rng, n=200000, excluded=ex, t0=float(np.median(shape["t0"])))
    r = radius_earth(d["k"], r_star) * np.exp(R_ERR * rng.normal(size=len(d["k"])))
    a_au = (m_star * (d["period"] / 365.25) ** 2) ** (1 / 3)
    rows = [(f"{name}: radius [Earth radii]", quantiles(r, d["weight"], Q)), (f"{name}: period [days]", quantiles(d["period"], d["weight"], Q)),
            (f"{name}: distance to the star [au]", quantiles(a_au, d["weight"], Q))]
    if d["n_eff"] < 200:
        rows.append((f"{name}: WARNING, only {d['n_eff']:.0f} effective draws", np.full(5, np.nan)))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--tic", type=int, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--companion-tic", type=int)
    ap.add_argument("--targets", type=Path, default=CATALOG_DIR / "mdwarf_targets.csv", help="star list with radius and mass")
    a = ap.parse_args(argv)
    ev = pd.read_csv(a.events)
    e = ev[ev["tic"] == a.tic].sort_values("score", ascending=False).iloc[0]
    cfg = PipelineConfig(max_nan_frac=0.25)
    own = {(s, "2min"): load_binned(p, cfg) for s, p in star_light_curves(a.tic).items()}
    time, flux = own[(int(e["sector"]), "2min")]
    shape = fit_shape(time, flux, e["t_start"], e["t_end"], steps=4000, burn=1000)
    half = [np.median(shape["k"][:len(shape["k"]) // 2]), np.median(shape["k"][len(shape["k"]) // 2:])]
    t0, T, k = (float(np.median(shape[v])) for v in ("t0", "dur", "k"))
    lcs = {**own, **ffi_cached(a.tic, {s for s, _ in own})}
    ex = transit_excluded(list(lcs.values()), t0, T, k ** 2)
    one = np.ones(len(shape["t0"]))
    rows = [("mid-time [BJD, TDB]", quantiles(shape["t0"], one, Q) + BTJD_OFFSET), ("length [hours]", quantiles(shape["dur"] * 24, one, Q)),
            ("Rp/Rs on our star", quantiles(shape["k"], one, Q)), ("impact parameter b", quantiles(shape["b"], one, Q))]
    t = pd.read_csv(a.targets)
    s = t[t["tic"] == a.tic].iloc[0]
    rows += host_rows("our star", shape, s["radius"], s["mass"], 1.0, ex)
    if a.companion_tic:
        from transit_hunter.targets import fetch_tic_params
        c = fetch_tic_params([a.companion_tic], verbose=False).iloc[0]
        print(f"companion: Tmag {c['tmag']:.2f}, Teff {c['teff']}, radius {c['radius']}, mass {c['mass']}")
        rows += host_rows("companion", shape, c["radius"], c["mass"], 10 ** (-0.4 * (s["tmag"] - c["tmag"])), ex)
    n_ex = {f"S{sec} {src}": float(x[2].mean()) for (sec, src), x in zip(sorted(lcs), transit_excluded([lcs[q] for q in sorted(lcs)], t0, T, k ** 2))}
    out = [f"# TIC {a.tic}: facts about the dip (PRIVATE, candidate, not a discovery)", "",
           f"AI-assisted (Claude), `scripts/45_candidate_facts.py`, {pd.Timestamp.now():%Y-%m-%d}. Sector {int(e['sector'])}. These numbers hold only IF the dip is a planet.", "",
           "| Quantity | middle | 68% range | 95% range |", "|---|---|---|---|"]
    for n, q in rows:
        f = "{:.4f}" if "BJD" in n or "Rp/Rs" in n else "{:.2f}"
        out.append(f"| {n} | {f.format(q[2])} | {f.format(q[1])} to {f.format(q[3])} | {f.format(q[0])} to {f.format(q[4])} |")
    out += ["", f"Red-noise factor {shape['beta']:.2f}; accepted steps {shape['accepted']:.0%}; Rp/Rs from the first and second half of the walk: {half[0]:.4f}, {half[1]:.4f}.",
            "Share of each light curve where a second dip like this one would have been seen, and was not: " + ", ".join(f"{n} {v:.0%}" for n, v in n_ex.items()) + "."]
    if T * 24 > 2 * e["duration_h"] or k ** 2 > 3 * abs(e["depth"]):
        out += ["", f"**WARNING: the fit does not describe the dip** (found: {e['duration_h']:.1f} h, {e['depth']:.2%} deep; fitted: {T * 24:.1f} h, {k ** 2:.2%}). Probably a slow change of the star. "
                "Do not use the numbers above."]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    p = a.out_dir / f"TIC{a.tic}.md"
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
