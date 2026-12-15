# AI-assisted (Claude): do the surviving dips come back in TESS's full-frame images? Daily task, 15 Dec 2026.
"""Usage:
    python scripts/23_other_sectors.py --events <candidates.csv> --tics 1,2,3 --out-dir <PRIVATE folder>

Our search used the 2-minute light curves of sectors 99-108. TESS also photographed the whole field every 30, 10 or 3
minutes, and MIT's Quick-Look Pipeline (QLP) made light curves from those images for most bright enough stars, back to
2018. Same star, years of extra data: if the dip is real and periodic, some of its other transits can be in there.

For each dip: (1) download the star's QLP light curves (raw aperture flux, SAP; TARS where QLP has none) of every sector that our 2-minute data do
not cover; (2) put them on our 10-minute grid; (3) list every box dip of the same duration at >= 5 sigma with its depth;
(4) run the repeat test (src/transit_hunter/repeats.py) on all sectors together.
Writes other_sectors.csv (one row per dip), other_dips.csv (the >= 5 sigma boxes) and one picture per star.

LOOK AT THE PICTURES: on 15 Dec they mattered more than the numbers. Two of the three best candidates turned out to be
stars that dim irregularly by 20-60% in other sectors (probably "dippers": young stars with a dust disc).

Limits: QLP apertures differ from ours, so in a crowded field the same dip can have another depth; the period search
assumes our depth. The repeat test's p-value only means something when TWO or more other dips line up: a single other dip
can be paired with any start time at some period, so random starts score as well. For one match, judge the dip itself
(other_dips.csv: depth, strength) and its pixels. Finding nothing is not a disproof: a long-period planet can easily miss all the sectors.
"""
import argparse
import urllib.request
from concurrent.futures import ProcessPoolExecutor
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
MAST_FILE = "https://mast.stsci.edu/api/v0.1/Download/file/?uri="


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


def read_ffi(fits_path: Path):
    """(time BTJD, flux, exposure in days) of a QLP (raw aperture flux) or TARS light curve; images with any quality
    flag dropped (TARS files have no flags)."""
    from astropy.io import fits
    with fits.open(fits_path, memmap=False) as h:
        d = h[1].data
        names = d.columns.names
        t, f = np.asarray(d["TIME"], float), np.asarray(d["SAP_FLUX" if "SAP_FLUX" in names else "FLUX"], float)
        q = np.asarray(d["QUALITY"]) if "QUALITY" in names else np.zeros(len(t), int)
    if np.nanmedian(t) > 2e6:      # full Julian dates
        t = t - 2457000
    ok = np.isfinite(t) & np.isfinite(f) & (q == 0)
    return t[ok], f[ok], float(np.nanmedian(np.diff(t)))


def ffi_light_curves(tic: int, skip_sectors, out_dir: Path = FFI_DIR) -> dict:
    """{sector: (source, npz path)} of the star's full-frame light curves in the sectors not in skip_sectors
    (cached): QLP, and TARS where QLP has none (faint or crowded stars). Addresses come
    from MAST's observation table (one quick query per star)."""
    from astroquery.mast import Observations
    obs = Observations.query_criteria(target_name=str(int(tic)), obs_collection="HLSP",
                                      provenance_name=["QLP", "TARS"],
                                      dataproduct_type="timeseries")
    out, tmp = {}, RAW_DIR / f"qlp_{int(tic)}.fits"
    for src, sector, uri in sorted((str(a), int(b), str(c)) for a, b, c in
                                   zip(obs["provenance_name"], obs["sequence_number"], obs["dataURL"])):   # QLP first
        if sector in skip_sectors or sector in out:
            continue
        p = Path(out_dir) / f"TIC{int(tic)}_S{sector:03d}_{src}.npz"
        if not p.exists():
            try:
                req = urllib.request.Request(MAST_FILE + str(uri), headers={"User-Agent": "python-urllib"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    tmp.write_bytes(r.read())
                t, f, e = read_ffi(tmp)
            except Exception as err:
                print(f"  S{sector}: {type(err).__name__}: {str(err)[:100]}", flush=True)
                continue
            finally:
                tmp.unlink(missing_ok=True)
            if len(t) < 100:
                print(f"  S{sector}: only {len(t)} good images", flush=True)
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            save_npz_atomic(p, time=t, flux=f, exp_d=e, tic=int(tic), sector=sector)
        out[sector] = (src, p)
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


def one_star(job):
    r, out_dir, n_random = job
    tic, dur = int(r["tic"]), r["duration_h"] / 24
    cfg = PipelineConfig(max_nan_frac=0.25)
    lcs = {(int(p.name.split("_S")[1][:3]), "2min"): load_binned(p, cfg)
           for p in sorted(LC_DIR.glob(f"TIC{tic}_S*_SPOC.npz"))}
    own = {s for s, _ in lcs}
    for s, (src, p) in ffi_light_curves(tic, own).items():
        with np.load(p) as z:
            lcs[(s, src)] = to_grid(z["time"], z["flux"], float(z["exp_d"]))
    dips = [dict(tic=tic, sector=s, source=src, **b) for (s, src), (t, f) in sorted(lcs.items())
            for b in strong_boxes(t, f, dur)]
    # The duration rules out short periods (vetting.min_period_from_duration); a quarter of that limit leaves room for
    # errors. Without it the search over ~5 years of data tries several 100,000 periods and takes over 10 minutes.
    p_min = max(1.0, r["min_period_d"] / 4) if np.isfinite(r["min_period_d"]) else 1.0
    rep = find_repeats(list(lcs.values()), r["t_mid"], dur, r["depth"], p_min=p_min, n_random=n_random)
    picture(out_dir / f"TIC{tic}.png", f"TIC {tic}: 2-minute and full-frame data, detrended; blue = our dip, orange "
            f"= box dips >= 5 sigma", lcs, r["t_mid"], dur)
    return dict(tic=tic, t_mid=r["t_mid"], duration_h=r["duration_h"], depth=r["depth"], n_2min=len(own),
                n_ffi=len(lcs) - len(own), p_min=p_min, **rep), dips


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--tics", required=True, help="comma-separated star numbers")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--random", type=int, default=100)
    args = ap.parse_args(argv)
    tics = [int(t) for t in args.tics.split(",")]
    ev = pd.read_csv(args.events)
    ev = ev[ev["tic"].isin(tics) & (ev["tier"] == "candidate")].sort_values("score", ascending=False).drop_duplicates("tic")
    jobs = [(r, args.out_dir, args.random) for r in ev.to_dict("records")]
    rows, dips = [], []
    with ProcessPoolExecutor(min(8, len(jobs))) as pool:
        for row, d in pool.map(one_star, jobs):
            rows.append(row)
            dips += d
            print(row, flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out_dir / "other_sectors.csv", index=False)
    pd.DataFrame(dips).to_csv(args.out_dir / "other_dips.csv", index=False)


if __name__ == "__main__":
    main()
