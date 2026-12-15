# AI-assisted (Claude): do the surviving dips come back in TESS's full-frame images? Daily task, 15 Dec 2026.
"""Usage:
    python scripts/23_other_sectors.py --events <candidates.csv> --tics 1,2,3 --out-dir <PRIVATE folder>

Our search used the 2-minute light curves of sectors 99-108. TESS also photographed the whole field every 30, 10 or 3
minutes, and MIT's Quick-Look Pipeline (QLP) made light curves from those images for most bright enough stars, back to
2018. Same star, years of extra data: if the dip is real and periodic, some of its other transits can be in there.

For each dip: (1) download the star's QLP light curves (raw aperture flux, SAP) of every sector that our 2-minute data do
not cover; (2) put them on our 10-minute grid; (3) list every box dip of the same duration at >= 5 sigma with its depth;
(4) run the repeat test (src/transit_hunter/repeats.py) on all sectors together.
Writes other_sectors.csv (one row per dip), other_dips.csv (the >= 5 sigma boxes) and one picture per star.

Limits: QLP apertures differ from ours, so in a crowded field the same dip can have another depth; the period search
assumes our depth. The repeat test's p-value only means something when TWO or more other dips line up: a single other dip
can be paired with any start time at some period, so random starts score as well. For one match, judge the dip itself
(other_dips.csv: depth, strength) and its pixels. Finding nothing is not a disproof: a long-period planet can easily miss all the sectors.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.config import DATA, LC_DIR, RAW_DIR, PipelineConfig
from transit_hunter.dataset import load_binned
from transit_hunter.download import save_npz_atomic
from transit_hunter.preprocess import detrend
from transit_hunter.repeats import box_depths, find_repeats

FFI_DIR = DATA / "processed" / "lc_qlp"
BIN_D = 10 / 1440


def to_grid(time, flux, exp_d: float, bin_d: float = BIN_D):
    """Even grid of bin_d: the mean of the images in each bin; an exposure longer than a bin fills every bin it covers
    (30-minute images fill three 10-minute bins). Empty bins are NaN; the median is 1."""
    time, flux = np.asarray(time, float), np.asarray(flux, float)
    ok = np.isfinite(time) & np.isfinite(flux)
    time, flux = time[ok], flux[ok]
    k = max(1, int(round(exp_d / bin_d)))
    shifts = (np.arange(k) - (k - 1) / 2) * bin_d
    t = (time[:, None] + shifts).ravel()
    f = np.repeat(flux, k)
    t0 = t.min()
    i = np.floor((t - t0) / bin_d + 1e-6).astype(int)
    n = np.bincount(i)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.bincount(i, weights=f) / n
    return t0 + (np.arange(len(n)) + 0.5) * bin_d, out / np.nanmedian(out)


def qlp_light_curves(tic: int, skip_sectors, out_dir: Path = FFI_DIR) -> dict:
    """{sector: npz path} of the star's QLP light curves in the sectors not in skip_sectors (cached)."""
    import lightkurve as lk
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sr = lk.search_lightcurve(f"TIC {int(tic)}", mission="TESS", author="QLP")
        names = [str(n) for n in sr.table["target_name"]] if len(sr) else []
        for i, name in enumerate(names):
            sector = int(sr.table["sequence_number"][i])
            if int(name) != int(tic) or sector in skip_sectors:     # the search also returns close neighbours
                continue
            p = Path(out_dir) / f"TIC{int(tic)}_S{sector:03d}_QLP.npz"
            if not p.exists():
                try:
                    lc = sr[i].download(download_dir=str(RAW_DIR), flux_column="sap_flux", quality_bitmask="hard")
                except Exception as e:
                    print(f"  S{sector}: {type(e).__name__}: {str(e)[:100]}")
                    continue
                t, f = np.asarray(lc.time.value, float), np.ma.filled(np.ma.asarray(lc.flux.value, float), np.nan)
                p.parent.mkdir(parents=True, exist_ok=True)
                save_npz_atomic(p, time=t, flux=f, exp_d=float(np.nanmedian(np.diff(t))), tic=int(tic), sector=sector)
            out[sector] = p
    return out


def strong_boxes(time, flux, dur_d: float, min_sigma: float = 5.0, detrend_points: int = 288) -> list[dict]:
    """Separate box dips (length dur_d) at >= min_sigma of the light curve's own box scatter, deepest first."""
    d, s = box_depths(time, detrend(np.asarray(flux, float), detrend_points), dur_d)
    out, d = [], d.copy()
    while s > 0 and np.isfinite(d).any() and len(out) < 10:
        i = int(np.nanargmax(d))
        if d[i] < min_sigma * s:
            break
        out.append(dict(t_mid=float(time[i]), depth=float(d[i]), sigma=float(d[i] / s)))
        d[np.abs(time - time[i]) < 1.5 * dur_d] = np.nan
    return out


def picture(path: Path, title: str, lcs: dict, mark: float, dur_d: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(lcs), 1, figsize=(12, 1.7 * len(lcs)), squeeze=False)
    for ax, ((sector, src), (t, f)) in zip(axes[:, 0], sorted(lcs.items())):
        r = detrend(np.asarray(f, float), 288)
        ax.plot(t, r * 1e3, ".", ms=2, color="0.3")
        for b in strong_boxes(t, f, dur_d):
            ax.axvspan(b["t_mid"] - dur_d / 2, b["t_mid"] + dur_d / 2, color="tab:orange", alpha=0.35, lw=0)
        if t[0] <= mark <= t[-1]:
            ax.axvline(mark, color="tab:blue", lw=0.8)
        ax.set_ylabel(f"S{sector} {src}\nppt", fontsize=7)
        lim = np.nanpercentile(np.abs(r), 99.7) * 1.3e3
        ax.set_ylim(-lim, lim)
        ax.tick_params(labelsize=7)
    axes[0, 0].set_title(title, fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--tics", required=True, help="comma-separated star numbers")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--random", type=int, default=200)
    args = ap.parse_args(argv)
    tics = [int(t) for t in args.tics.split(",")]
    ev = pd.read_csv(args.events)
    ev = ev[ev["tic"].isin(tics) & (ev["tier"] == "candidate")].sort_values("score", ascending=False).drop_duplicates("tic")
    cfg = PipelineConfig(max_nan_frac=0.25)
    rows, dips = [], []
    for r in ev.to_dict("records"):
        tic, dur = int(r["tic"]), r["duration_h"] / 24
        lcs = {(int(p.name.split("_S")[1][:3]), "2min"): load_binned(p, cfg)
               for p in sorted(LC_DIR.glob(f"TIC{tic}_S*_SPOC.npz"))}
        own = {s for s, _ in lcs}
        for s, p in qlp_light_curves(tic, own).items():
            with np.load(p) as z:
                lcs[(s, "QLP")] = to_grid(z["time"], z["flux"], float(z["exp_d"]))
        for (s, src), (t, f) in sorted(lcs.items()):
            dips += [dict(tic=tic, sector=s, source=src, **b) for b in strong_boxes(t, f, dur)]
        rep = find_repeats(list(lcs.values()), r["t_mid"], dur, r["depth"], n_random=args.random)
        rows.append(dict(tic=tic, t_mid=r["t_mid"], duration_h=r["duration_h"], depth=r["depth"], n_2min=len(own),
                         n_qlp=len(lcs) - len(own), **rep))
        picture(args.out_dir / f"TIC{tic}.png", f"TIC {tic}: 2-minute and QLP data, detrended; blue = our dip, orange "
                f"= box dips >= 5 sigma", lcs, r["t_mid"], dur)
        print(rows[-1], flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out_dir / "other_sectors.csv", index=False)
    pd.DataFrame(dips).to_csv(args.out_dir / "other_dips.csv", index=False)


if __name__ == "__main__":
    main()
