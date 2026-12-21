# AI-assisted (Claude), 21 Dec 2026: period fit over all sectors for a candidate whose dip comes back.
"""Usage (writes only to the PRIVATE, git-ignored folder):
    python scripts/50_period_fit.py --tic <star> --duration-h 2.3 --out-dir results/candidates/period_fit [--p-min 1 --p-max 30 --nulls 14]

Joins the star's 2-minute light curves and its cached full-frame ones (script 23 downloads them), runs BLS on them, on the same data upside
down, and on `nulls` copies in which every sector is moved by a random time (src/transit_hunter/period_fit.py). Writes numbers and a picture.
Look at the picture: a real transit is there in every sector, also in the ones where no single dip stood out."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from transit_hunter import period_fit as pf
from transit_hunter.config import PipelineConfig
from transit_hunter.dataset import load_binned
from transit_hunter.download import star_light_curves


def segments_of(tic: int) -> dict:
    import importlib.util
    spec = importlib.util.spec_from_file_location("s45", Path(__file__).with_name("45_candidate_facts.py"))
    s45 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s45)
    own = {(s, "2min"): load_binned(p, PipelineConfig(max_nan_frac=0.25)) for s, p in star_light_curves(tic).items()}
    return dict(sorted({**own, **s45.ffi_cached(tic, {s for s, _ in own})}.items()))


def one(job):
    kind, seed, segs, periods, durs = job
    if kind == "shifted":
        segs = pf.shifted(segs, np.random.default_rng(seed))
    t, f, e = pf.join(segs)
    return kind, pf.bls(t, -f if kind == "flipped" else f, e, periods, durs)


def picture(path, tic, t, f, e, fit, rep, n_all):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P, t0, T = fit["period"], fit["t0"], fit["duration"]
    fig, ax = plt.subplots(3, 1, figsize=(11, 10))
    x = (t - t0 + P / 2) % P - P / 2
    for a, half, w in ((ax[0], P / 2, T / 2), (ax[1], 4 * T, T / 6)):
        edges = np.arange(-half, half + w, w)
        i = np.digitize(x, edges)
        c = [(edges[k - 1] + w / 2, np.average(f[i == k], weights=e[i == k] ** -2), (e[i == k] ** -2).sum() ** -0.5)
             for k in range(1, len(edges)) if (i == k).sum() > 3]
        near = np.abs(x) < half
        a.plot(x[near] * 24, f[near] * 100, ".", ms=1.5, color="0.8")
        a.errorbar([v[0] * 24 for v in c], [v[1] * 100 for v in c], [v[2] * 100 for v in c], fmt="o", ms=3, color="#0072B2")
        a.set(xlabel="hours from mid-transit", ylabel="flux change [%]", ylim=(-6, 4))
    ax[0].set_title(f"TIC {tic}: folded at {P:.5f} d ({n_all} transit times with data)", fontsize=10)
    r = rep["transits"]
    ax[2].errorbar([v["t"] for v in r], [100 * v["depth"] for v in r], [100 * v["error"] for v in r], fmt="o", color="#D55E00")
    ax[2].axhline(100 * rep["depth"][0], color="0.4", lw=1)
    ax[2].axhline(0, color="0.7", lw=1, ls=":")
    ax[2].set(xlabel="time [BTJD days]", ylabel="depth of each transit [%]")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tic", type=int, required=True)
    ap.add_argument("--duration-h", type=float, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--p-min", type=float, default=1.0)
    ap.add_argument("--p-max", type=float, default=30.0)
    ap.add_argument("--nulls", type=int, default=14)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args(argv)
    lcs = segments_of(a.tic)
    segs, T = list(lcs.values()), a.duration_h / 24
    t, f, e = pf.join(segs)
    periods = pf.frequency_periods(a.p_min, a.p_max, T, t[-1] - t[0])
    durs = T * np.array([0.7, 1.0, 1.4])
    print(f"{len(lcs)} sectors, {len(t)} points, {len(periods)} periods", flush=True)
    jobs = [("real", 0, segs, periods, durs), ("flipped", 0, segs, periods, durs)]
    jobs += [("shifted", s, segs, periods, durs) for s in range(a.nulls)]
    with ProcessPoolExecutor(a.workers) as pool:
        res = list(pool.map(one, jobs))
    best, null = res[0][1], [r["snr"] for k, r in res if k == "shifted"]
    fit = pf.refine(t, f, e, best["period"], best["t0"], best["duration"])
    rep = pf.report(t, f, e, fit)
    out = dict(tic=a.tic, sectors=[f"{s} {src}" for s, src in lcs], bls=best, flipped_snr=res[1][1]["snr"], shifted_snr=sorted(null), fit=fit, **rep)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / f"TIC{a.tic}_period.json").write_text(json.dumps(out, indent=1))
    picture(a.out_dir / f"TIC{a.tic}_period.png", a.tic, t, f, e, fit, rep, len(rep["transits"]))
    print(json.dumps({k: v for k, v in out.items() if k != "transits"}, indent=1))
    for r in rep["transits"]:
        print(f"  n {r['n']:4d}  t {r['t']:.3f}  depth {100 * r['depth']:.2f} +- {100 * r['error']:.2f} %")


if __name__ == "__main__":
    main()
