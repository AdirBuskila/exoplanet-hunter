# AI-assisted (Claude): fetch a TESS sector that was published after the project's star list was made. 16 Dec 2026.
"""Usage:
    python scripts/34_new_sector.py --sector 109
    python scripts/34_new_sector.py --merge 98 97 96 --name older      several fetched sectors as one search

Same star choice, download and dip screen as scripts 04-06, but everything goes to folders of its own, because the main list
(data/catalogs/mdwarf_targets.csv) and the fold table define what the models were trained on and must not change:
    data/catalogs_s109/       mdwarf_targets.csv (this sector only) + copies of crossfit_folds.csv and exofop_toi.csv
    data/processed/lc_s109/   the light curves
A star that is in the fold table is later searched only by the models that never trained on it; a new star by all 15.
Search:  python scripts/20_search_local.py --catalog-dir data/catalogs_s109 --lc-dir data/processed/lc_s109 --models ... --out ...
--merge writes data/catalogs_<name>/ and data/processed/lc_<name>/ (hard links, no extra disk space) from sectors that are complete.
Safe to stop and start again.
"""
import argparse
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from transit_hunter.catalog import load_toi_table
from transit_hunter.config import CATALOG_DIR, LC_DIR
from transit_hunter.dataset import FOLD_CSV_NAME
from transit_hunter.download import download_lc_url, is_valid_npz, lc_path, sector_lc_urls
from transit_hunter.targets import (COLUMNS, DEEP_DIP_SNR, SPOC_LIST_DIR, add_flags, fetch_ctoi_tics, fetch_eb_tics,
                                    fetch_known_planet_tics, fetch_sector_targets, fetch_tic_params, max_dip_snr, select_mdwarfs)


def sector_dirs(sector: int) -> tuple[Path, Path]:
    return CATALOG_DIR.with_name(f"catalogs_s{sector:03d}"), LC_DIR.with_name(f"lc_s{sector:03d}")


def known_lists(folder: Path = CATALOG_DIR) -> tuple[set, set, set]:
    """Stars with a community candidate, a known planet or an eclipsing binary. The newest dated copy we have is enough here (the
    candidate table asks ExoFOP again later) and keeps ten sectors from failing when a server is down (16 Dec: ExoFOP 503)."""
    def newest(pattern, column, fetch, name):
        files = sorted(folder.glob(pattern))
        if not files:
            files = [folder / name]
            pd.DataFrame({column: sorted(fetch())}).to_csv(files[0], index=False)
        return set(pd.to_numeric(pd.read_csv(files[-1], low_memory=False)[column], errors="coerce").dropna().astype("int64"))
    day = pd.Timestamp.now().strftime("%Y-%m-%d")
    return (newest("exofop_ctoi_*.csv", "TIC ID", fetch_ctoi_tics, "exofop_ctoi_0_stars_only.csv"),
            newest("planet_tics_*.csv", "tic", fetch_known_planet_tics, f"planet_tics_{day}.csv"),
            newest("eb_tics_*.csv", "tic", fetch_eb_tics, f"eb_tics_{day}.csv"))


def build_targets(sector: int, cat: Path) -> pd.DataFrame:
    """The sector's M dwarfs with the known-object flags. Star values already looked up for the main list are used again."""
    pairs = fetch_sector_targets([sector])
    cache = cat / "tic_params.csv"
    if cache.exists():
        params = pd.read_csv(cache)
    else:
        old = pd.read_csv(CATALOG_DIR / "tic_params_S099-S108.csv")
        old = old[old["tic"].isin(set(pairs["tic"]))]
        todo = sorted(set(pairs["tic"]) - set(old["tic"]))
        print(f"{pairs['tic'].nunique()} stars with 2-minute data, {len(old)} already looked up, asking the TIC for {len(todo)}", flush=True)
        params = pd.concat([old, fetch_tic_params(todo)], ignore_index=True)
        params.to_csv(cache, index=False)
    out = pairs.merge(select_mdwarfs(params), on="tic", how="inner")
    return add_flags(out, set(load_toi_table()["tic"]), *known_lists())


def merge(sectors, name: str, dirs=sector_dirs) -> pd.DataFrame:
    """One star list and one light-curve folder for several fetched sectors. A star with a deep dip or a known object in one
    sector keeps that flag on its own row only, as in the main list (the search report joins the flags per star)."""
    found = [dirs(s) for s in sectors]
    for s, (cat, _) in zip(sectors, found):
        if not (cat / "complete.txt").exists():
            raise SystemExit(f"sector {s} is not complete yet: run --sector {s} first")
    cat_out, lc_out = found[0][0].with_name(f"catalogs_{name}"), found[0][1].with_name(f"lc_{name}")
    cat_out.mkdir(parents=True, exist_ok=True)
    lc_out.mkdir(parents=True, exist_ok=True)
    t = pd.concat([pd.read_csv(cat / "mdwarf_targets.csv") for cat, _ in found], ignore_index=True).sort_values(["tic", "sector"])
    t.to_csv(cat_out / "mdwarf_targets.csv", index=False)
    for f in (FOLD_CSV_NAME, "exofop_toi.csv"):
        shutil.copy2(found[0][0] / f, cat_out / f)
    for _, lcs in found:
        for p in lcs.glob("TIC*_SPOC.npz"):
            if not (lc_out / p.name).exists():
                os.link(p, lc_out / p.name)
    return t


def main(argv=None):
    ap = argparse.ArgumentParser()
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--sector", type=int)
    what.add_argument("--merge", type=int, nargs="+", metavar="SECTOR")
    ap.add_argument("--name", help="folder name for --merge")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    if a.merge:
        if not a.name:
            ap.error("--merge needs --name")
        t = merge(a.merge, a.name)
        print(f"{t['tic'].nunique()} stars, {len(t)} (star, sector) rows in data/catalogs_{a.name} and data/processed/lc_{a.name}")
        return
    cat, lcs = sector_dirs(a.sector)
    cat.mkdir(parents=True, exist_ok=True)
    lcs.mkdir(parents=True, exist_ok=True)
    main_list = pd.read_csv(CATALOG_DIR / "mdwarf_targets.csv")
    if a.sector in set(main_list["sector"]):
        raise SystemExit(f"sector {a.sector} is already in the main list")
    for name in (FOLD_CSV_NAME, "exofop_toi.csv"):
        shutil.copy2(CATALOG_DIR / name, cat / name)
    path = cat / "mdwarf_targets.csv"
    t = pd.read_csv(path) if path.exists() else build_targets(a.sector, cat)
    t[COLUMNS].to_csv(path, index=False)
    print(f"{len(t)} M dwarfs in sector {a.sector}; {int(t['tic'].isin(set(main_list['tic'])).sum())} of them are in the main list", flush=True)

    urls = sector_lc_urls(a.sector, SPOC_LIST_DIR)
    todo = [int(x) for x in t["tic"] if not is_valid_npz(lc_path(int(x), a.sector, out_dir=lcs))]
    jobs = [(x, urls[(x, a.sector)]) for x in todo if (x, a.sector) in urls]
    print(f"{len(jobs)} light curves to download, {len(todo) - len(jobs)} have no file at MAST", flush=True)
    with ThreadPoolExecutor(a.threads) as pool:
        for i, ok in enumerate(pool.map(lambda j: download_lc_url(j[1], j[0], out_dir=lcs), jobs), 1):
            if ok is None:
                print("  one download failed (run again)", flush=True)
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)

    have = {int(x): lc_path(int(x), a.sector, out_dir=lcs) for x in t["tic"]}
    have = {k: p for k, p in have.items() if is_valid_npz(p)}
    with ThreadPoolExecutor(4) as pool:
        snr = dict(zip(have, pool.map(max_dip_snr, have.values())))
    t["has_deep_dip"] = [snr.get(int(x), 0.0) > DEEP_DIP_SNR for x in t["tic"]]
    t[COLUMNS].to_csv(path, index=False)
    print(f"{len(have)} light curves in {lcs}; {int(t['has_deep_dip'].sum())} with a deep dip (SNR > {DEEP_DIP_SNR:g})")
    missing = len(jobs) - sum(is_valid_npz(lc_path(x, a.sector, out_dir=lcs)) for x, _ in jobs)
    if missing == 0:   # written last: --merge only takes complete sectors
        (cat / "complete.txt").write_text(f"{len(have)} light curves\n")
    else:
        print(f"{missing} light curves are still missing: run again")


if __name__ == "__main__":
    main()
