# AI-assisted (Claude): the pixel test for a dip in a sector without 2-minute data (TESScut). Daily task, 15 Dec 2026.
"""Usage:
    python scripts/24_cutout_dip.py --tic <n> --sector <n> --t-mid <BTJD> --dur-h <hours> --depth <relative>
                                    --ref-sector <sector with a pixel file> --out-dir <PRIVATE folder> [--size 11]

scripts/23_other_sectors.py finds dips in other sectors, where TESS only kept the full-frame images (one per 30, 10 or 3.3
minutes). MAST's TESScut service cuts a small stamp around a star out of every image of a sector: the same kind of movie
as a 2-minute target pixel file. With it the tests we already have run on such a dip too:
  - centroid test + picture (centroid.py, vetting_sheet.py): is the missing light on our star?
  - which Gaia stars fit the place (source_star.py; uses the cached Gaia list of the star)

Differences from a 2-minute file: the sky background is still in the images, so the median of the faintest fifth of the
pixels is taken off each image; and our star's place comes from the star's 2-minute file of --ref-sector (so its
proper motion is right to within a year or so).
Writes cutout_<tic>_S<sector>_<t>.png and prints the verdicts. Cutouts are cached in data/processed/tpf_cutout.
"""
import argparse
import io
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.centroid import CentroidThresholds, centroid_test, tpf_path
from transit_hunter.config import DATA, RESULTS_DIR
from transit_hunter.download import save_npz_atomic
from transit_hunter.source_star import load_wcs, measure_dip, rank_sources, star_min_period, verdict
from transit_hunter.vetting_sheet import event_sheet

CUT_DIR = DATA / "processed" / "tpf_cutout"
TESSCUT = "https://mast.stsci.edu/tesscut/api/v0.1/astrocut"


def subtract_background(flux):
    """Take the median of the faintest fifth of the pixels (faint on average over the sector) off every image."""
    flux = np.asarray(flux, dtype=np.float32)
    mean = np.nanmedian(flux, axis=0)
    faint = mean <= np.nanpercentile(mean, 20)
    return flux - np.nanmedian(flux[:, faint], axis=1)[:, None, None]


def read_cutout(fits_bytes: bytes) -> dict:
    """time, background-subtracted flux (n, ny, nx) and the header text of the sky map, good images only."""
    from astropy.io import fits
    with fits.open(io.BytesIO(fits_bytes), memmap=False) as h:
        d = h[1].data
        t, f, q = np.asarray(d["TIME"], float), np.asarray(d["FLUX"], np.float32), np.asarray(d["QUALITY"])
        hdr = h[2].header.tostring(sep="\n", endcard=False, padding=False)
    ok = np.isfinite(t) & (q == 0) & np.isfinite(f).all(axis=(1, 2)) & (np.abs(f).sum(axis=(1, 2)) > 0)
    return dict(time=t[ok], flux=subtract_background(f[ok]), header=hdr)


def fetch_cutout(tic: int, ra: float, dec: float, sector: int, size: int, out_dir: Path = CUT_DIR) -> list[tuple]:
    """[(npz path, header path)] of the star's stamps in this sector (normally one; cached)."""
    stem = f"TIC{int(tic)}_S{int(sector):03d}_{size}px"
    have = sorted(Path(out_dir).glob(stem + "_*.npz"))
    if not have:
        q = urllib.parse.urlencode(dict(ra=f"{ra:.6f}", dec=f"{dec:.6f}", y=size, x=size, units="px", sector=int(sector)))
        req = urllib.request.Request(f"{TESSCUT}?{q}", headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(req, timeout=600) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(n for n in z.namelist() if n.endswith(".fits")):
            d = read_cutout(z.read(name))
            p = Path(out_dir) / f"{stem}_{i}.npz"
            p.with_suffix(".hdr").write_text(d["header"], encoding="ascii")
            save_npz_atomic(p, time=d["time"], flux=d["flux"])
            have.append(p)
    return [(p, p.with_suffix(".hdr")) for p in have]


def main(argv=None):
    ap = argparse.ArgumentParser()
    for a, t in (("--tic", int), ("--sector", int), ("--t-mid", float), ("--dur-h", float), ("--depth", float),
                 ("--ref-sector", int), ("--out-dir", Path)):
        ap.add_argument(a, type=t, required=True)
    ap.add_argument("--size", type=int, default=11)
    a = ap.parse_args(argv)
    w = load_wcs(DATA / "processed" / "tpf_wcs" / f"TIC{a.tic}_S{a.ref_sector:03d}.hdr")
    with np.load(tpf_path(a.tic, a.ref_sector, DATA / "processed" / "tpf")) as z:
        ra, dec = (float(v) for v in w.all_pix2world(*z["target_xy"], 0))
    t0, t1 = a.t_mid - a.dur_h / 48, a.t_mid + a.dur_h / 48
    gaia = pd.read_csv(RESULTS_DIR / "candidates" / "gaia_neighbours.csv")
    gaia = gaia[gaia["tic"] == a.tic]
    from transit_hunter.targets import load_targets
    tmag = float(load_targets().drop_duplicates("tic").set_index("tic")["tmag"][a.tic])
    for p, hdr in fetch_cutout(a.tic, ra, dec, a.sector, a.size):
        wc = load_wcs(hdr)
        xy = np.array([float(v) for v in wc.all_world2pix(ra, dec, 0)])
        with np.load(p) as z:
            t, f = z["time"], z["flux"]
        r = centroid_test(t, f, t0, t1, xy)
        print(f"{p.name}: {len(t)} images, every {np.median(np.diff(t)) * 1440:.1f} min")
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
        yy, xx = np.mgrid[:f.shape[1], :f.shape[2]]
        aper = (np.abs(xx - round(xy[0])) <= 1) & (np.abs(yy - round(xy[1])) <= 1)
        note = f"{r['cen_status']}, spot {r['cen_snr']:.1f} sigma, {r['cen_offset_pix']:.2f} +- {r['cen_sigma_pix']:.2f} px from the star"
        png = a.out_dir / f"cutout_{a.tic}_S{a.sector:03d}_{a.t_mid:.2f}.png"
        ok = event_sheet(t, f, aper, xy, t0, t1, png, f"TIC {a.tic} S{a.sector} full-frame cutout, {a.t_mid:.2f}", note)
        print(png if ok else "no usable images around the dip")
        # the limit for naming stars is lower than the centroid test's own (as in scripts/22_source_star.py)
        m = measure_dip(t, f, t0, t1, xy, wc, ra, dec)
        if m is None:
            print(f"missing light too faint to place (limit {CentroidThresholds().min_snr:g} / 3.5 sigma)")
            continue
        rk = rank_sources(gaia, (m["east"], m["north"], m["sigma"]), a.depth, tmag, ra, dec,
                          2000 + (a.t_mid + 2457000 - 2451545) / 365.25)
        rk["p_min_d"] = star_min_period(a.dur_h / 24, rk["radius"], rk["logg"])
        print(verdict(rk))
        print(rk[(rk["src_z"] <= 4) | rk["is_target"]].round(2).to_string())


if __name__ == "__main__":
    main()
