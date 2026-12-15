# AI-assisted (Claude): which Gaia star made each dip? Daily task, 15 Dec 2026.
"""Usage:
    python scripts/22_source_star.py --events <table.csv> --out-dir <PRIVATE folder> [--tier candidate] [--single]
                                     [--known-report <YYYY-MM-DD>]
        table.csv: tic, sector, t_start, t_end and a depth (blend_depth or local_depth), e.g. candidates.csv.
        -> source_stars.csv (one row per group of dips: where the light went missing and src_* verdict) and
           source_lists.csv (the Gaia stars within 4 error bars of that place). Method: src/transit_hunter/source_star.py.
    Dips of one star are combined when their depths agree within a factor 1.5; --single keeps every dip on its own.
    --known-report: also writes results/source_star_known_<date>.md (counts only): run it on known planets.

Needs the pixel files in data/processed/tpf (17_centroid_check.py downloads them). Fetches the sky map of each stamp
(60 kB from MAST) and Gaia DR3 stars (ESA archive); both are cached.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.centroid import PIXEL_ARCSEC, CentroidThresholds, sector_tp_urls, tpf_path
from transit_hunter.config import CATALOG_DIR, DATA, RESULTS_DIR
from transit_hunter.source_star import (combine_positions, fetch_gaia, fetch_wcs_header, load_wcs, measure_dip,
                                        rank_sources, star_min_period, verdict)

TPF_DIR, WCS_DIR = DATA / "processed" / "tpf", DATA / "processed" / "tpf_wcs"
GAIA_CACHE = RESULTS_DIR / "candidates" / "gaia_neighbours.csv"


def groups_of(depths, factor: float = 1.5) -> list[int]:
    """Group number per dip of one star: sorted by depth, a new group starts when the next depth is more than `factor`
    times the first of the group (an eclipsing binary's two eclipses must not be averaged)."""
    d = np.asarray(depths, float)
    out, g, first = np.zeros(len(d), int), 0, None
    for i in np.argsort(d):
        if first is None or d[i] > factor * first:
            g, first = g + (first is not None), d[i]
        out[i] = g
    return out.tolist()


def wcs_headers(pairs) -> dict:
    urls = {}
    for s in sorted({s for _, s in pairs}):
        urls.update(sector_tp_urls(s, CATALOG_DIR / "spoc_targets"))

    def one(p):
        return p, (fetch_wcs_header(urls[p], WCS_DIR / f"TIC{p[0]}_S{p[1]:03d}.hdr") if p in urls else None)
    with ThreadPoolExecutor(4) as ex:
        return dict(ex.map(one, sorted(pairs)))


def run(events: pd.DataFrame, target_tmag: dict, single: bool = False):
    ev = events.copy()
    ev["_depth"] = ev["blend_depth"] if "blend_depth" in ev else ev["local_depth"]
    ev = ev[np.isfinite(ev["_depth"]) & (ev["_depth"] > 0)]
    pairs = {(int(t), int(s)) for t, s in zip(ev["tic"], ev["sector"]) if tpf_path(t, s, TPF_DIR).exists()}
    hdr = wcs_headers(pairs)
    dips, pos = [], {}
    for (tic, sector), g in ev.groupby(["tic", "sector"]):
        h = hdr.get((int(tic), int(sector)))
        if h is None:
            continue
        w = load_wcs(h)
        with np.load(tpf_path(tic, sector, TPF_DIR)) as z:
            t, f, xy = z["time"], z["flux"], z["target_xy"]
        if not np.isfinite(xy).all():
            continue
        ra, dec = (float(v) for v in w.all_pix2world(xy[0], xy[1], 0))   # our star at the date of the sector
        pos.setdefault(int(tic), (ra, dec))
        for r in g.to_dict("records"):
            m = measure_dip(t, f, r["t_start"], r["t_end"], xy, w, *pos[int(tic)])
            dips.append(dict(tic=int(tic), sector=int(sector), t_start=r["t_start"], depth=r["_depth"],
                             dur_d=r["t_end"] - r["t_start"],
                             year=2000 + (r["t_start"] + 2457000 - 2451545) / 365.25, **(m or {})))
    if not dips:
        return pd.DataFrame(), pd.DataFrame()
    dips = pd.DataFrame(dips)
    if "east" not in dips:
        dips = dips.assign(east=np.nan, north=np.nan, sigma=np.nan, snr=np.nan)
    gaia = fetch_gaia(pos, GAIA_CACHE)
    floor = CentroidThresholds().sys_floor_pix * PIXEL_ARCSEC
    rows, lists = [], []
    for tic, g in dips.groupby("tic"):
        key = range(len(g)) if single else groups_of(g["depth"])
        for k, d in g.groupby(np.asarray(list(key))):
            base = dict(tic=tic, group_no=int(k), sectors=",".join(map(str, sorted(set(d["sector"])))), n_dips=len(d),
                        t_starts=";".join(f"{v:.5f}" for v in d["t_start"]),
                        n_measured=int(d["east"].notna().sum()), depth=float(d["depth"].median()))
            m, stars = d.dropna(subset=["east"]), gaia[gaia["tic"] == tic]
            if not len(m) or not len(stars):
                rows.append(dict(base, src_status="weak" if not len(m) else "no_gaia"))
                continue
            place = combine_positions(m["east"], m["north"], m["sigma"], floor)
            rk = rank_sources(stars, place, base["depth"], target_tmag.get(tic, np.nan), *pos[tic],
                              float(m["year"].mean()))
            rk["p_min_d"] = star_min_period(float(d["dur_d"].median()), rk["radius"], rk["logg"])
            near_eb = rk[rk["eb_period"].notna()]
            rows.append(dict(base, spot_snr_max=float(m["snr"].max()), offset_arcsec=float(np.hypot(*place[:2])),
                             sigma_arcsec=place[2], gaia_eb_near=int(len(near_eb)),
                             gaia_eb_dist=float(near_eb["target_dist"].min()) if len(near_eb) else np.nan,
                             gaia_eb_period=float(near_eb.sort_values("target_dist")["eb_period"].iloc[0])
                             if len(near_eb) else np.nan, **verdict(rk)))
            lists.append(rk[(rk["src_z"] <= 4) | rk["is_target"]].assign(tic=tic, group_no=int(k)))
    return pd.DataFrame(rows), pd.concat(lists, ignore_index=True) if lists else pd.DataFrame()


def known_report(res: pd.DataFrame, date: str) -> str:
    m = res[~res["src_status"].isin(["weak", "no_gaia", "no_target"])]
    n = m["src_status"].value_counts()
    ok = n.get("target_only", 0) + n.get("target_or_other", 0)
    lines = [f"# Which star made the dip? Check on confirmed planets - {date}", "",
             "AI-assisted (Claude), daily task. Script: `scripts/22_source_star.py --known-report`; method:",
             "`src/transit_hunter/source_star.py`. Confirmed planets: the right answer is always 'our star'.", "",
             f"Dips (one by one) that could be placed: {len(m)} of {len(res)}, on {m['tic'].nunique()} stars.", "",
             "| verdict | dips | share |", "|---|---|---|"]
    names = dict(target_only="only our star fits", target_or_other="our star fits, so does another star",
                 other="our star does not fit, another star does (wrong)", none="no star fits (wrong)")
    lines += [f"| {v} | {n.get(k, 0)} | {n.get(k, 0) / max(len(m), 1):.1%} |" for k, v in names.items()]
    lines += ["", f"Our star is accepted in {ok} of {len(m)} dips ({ok / max(len(m), 1):.1%}). Median error bar "
              f"{m['sigma_arcsec'].median():.1f} arcsec (a TESS pixel is 21).", "",
              "'Fits' = within 3 error bars of the missing light AND bright enough to make the dip."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--tier")
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--known-report", metavar="DATE")
    args = ap.parse_args(argv)
    ev = pd.read_csv(args.events)
    if args.tier:
        ev = ev[ev["tier"] == args.tier]
    if args.known_report:
        ev = ev[(ev["group"] == "planet") & (ev["local_snr"] >= 5)]
    from transit_hunter.targets import load_targets
    tmag = load_targets().drop_duplicates("tic").set_index("tic")["tmag"].to_dict()
    res, lists = run(ev, tmag, args.single or bool(args.known_report))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out_dir / "source_stars.csv", index=False)
    lists.to_csv(args.out_dir / "source_lists.csv", index=False)
    print(res["src_status"].value_counts().to_string())
    if args.known_report:
        md = RESULTS_DIR / f"source_star_known_{args.known_report}.md"
        md.write_text(known_report(res, args.known_report), encoding="utf-8")
        print(md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
