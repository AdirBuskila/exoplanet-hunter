# AI-assisted (Claude): has anybody else already seen our dips? Pipeline lists and papers, compared on this PC. Daily task, 24 Dec 2026.
"""Usage (from the repository root):
    python scripts/62_literature_check.py --fetch            # download NASA's detection lists that are missing (~2 min the first time)
    python scripts/62_literature_check.py --date 2026-12-24  # compare (~1 min), writes the private results/candidates/literature_<date>.csv

Two sources, both downloaded whole, so no star number ever leaves this PC:
1. TCE lists ("threshold crossing events"): every repeating signal that NASA's official pipeline (SPOC) found in the 2-minute data, one file per
   search of one or many sectors (data/raw/tce_tables). SPOC only looks for repeating dips.
2. Papers: arXiv source packages put by hand in data/raw/papers/<arXiv id>.src, and tables from journals or Zenodo (.csv, .txt, .dat, .tsv).
   Papers often print only the first rows of a long table, so "not named" in a paper is weak evidence.
3. Lists that give only sky positions (HOSTS, 24 Dec): the host stars of the T16 planet hunt, from the data.zip of Zenodo record 24291076, saved as
   data/raw/papers/zenodo24291076_t16_hosts.csv. Our stars' positions come from the mission's own target lists (data/catalogs/spoc_targets).

Our stars: every dip judged "keep" or "unclear" by eye. The printed summary has counts only and is safe to commit.
"""
import argparse
import io
import re
import sys
import tarfile
import gzip
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
TCE_DIR = ROOT / "data" / "raw" / "tce_tables"
PAPER_DIR = ROOT / "data" / "raw" / "papers"
PAGE = "https://archive.stsci.edu/tess/bulk_downloads/bulk_downloads_tce.html"
TCE_COLUMNS = ["ticid", "sectors", "tce_period", "tce_time0bt", "tce_duration", "tce_depth", "tce_max_mult_ev", "tce_num_transits"]
TEXT = (".tex", ".txt", ".csv", ".dat", ".tsv", ".mrt", ".bbl", ".md", ".ecsv", ".tbl")
HOSTS = PAPER_DIR / "zenodo24291076_t16_hosts.csv"
NUMBER = re.compile(r"(?<![\d.])0*([1-9]\d{4,10})(?![\d])")


def our_stars(folder: Path) -> pd.DataFrame:
    """The dips called keep or unclear in the newest list by eye of each search (copies named *_before_* are old versions)."""
    rows = []
    for p in sorted(Path(folder).glob("search_*/by_eye_*.csv")):
        if "before" in p.name:
            continue
        t = pd.read_csv(p)
        t["verdict"] = t["verdict"].astype(str).str.strip().str.lower()
        t = t[t["verdict"].str.startswith(("keep", "unclear"))]
        rows.append(t.assign(search=p.parent.name)[["tic", "sector", "verdict", "search"]])
    if not rows:
        return pd.DataFrame(columns=["tic", "sector", "verdict", "search"])
    return pd.concat(rows, ignore_index=True).astype({"tic": "int64"})


def read_tces(folder: Path, tics=None) -> tuple[pd.DataFrame, int]:
    """All TCE files in one table (only these stars, if given) and the number of files read. A file without the expected columns is an error."""
    keep = None if tics is None else set(int(t) for t in tics)

    def one(p):
        t = pd.read_csv(p, comment="#", usecols=lambda c: c in TCE_COLUMNS, low_memory=False)
        missing = {"ticid", "tce_period", "tce_time0bt"} - set(t.columns)
        if missing:
            raise ValueError(f"{p.name}: no column {sorted(missing)}")
        return t if keep is None else t[t["ticid"].isin(keep)]

    files = sorted(Path(folder).glob("*tcestats.csv"))
    with ThreadPoolExecutor(8) as pool:
        parts = list(pool.map(one, files))
    return (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=TCE_COLUMNS)), len(files)


def package_text(p: Path) -> str:
    """The readable text of a paper: arXiv source (.src: tar.gz, or one gzipped file) or a plain table. Nothing is unpacked to disk."""
    raw = Path(p).read_bytes()
    if raw.startswith(b"%PDF"):
        raise ValueError("a PDF: turn it into text first (pdftotext -layout <id>.src <id>.txt)")
    if p.suffix != ".src":
        return raw.decode("utf-8", "replace")
    try:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tar:
            return "\n".join(tar.extractfile(m).read().decode("utf-8", "replace") for m in tar.getmembers() if m.isfile() and m.name.lower().endswith(TEXT))
    except tarfile.ReadError:
        return gzip.decompress(raw).decode("utf-8", "replace")


def named_stars(text: str, tics) -> set[int]:
    return {int(n) for n in NUMBER.findall(text)} & {int(t) for t in tics}


def positions(folder: Path) -> pd.DataFrame:
    """tic, ra, dec (degrees) of every star in the mission's 2-minute target lists."""
    t = pd.concat([pd.read_csv(p, comment="#", usecols=["TICID", "RA", "Dec"]) for p in sorted(Path(folder).glob("all_targets_S*.csv"))])
    return t.drop_duplicates("TICID").rename(columns={"TICID": "tic", "RA": "ra", "Dec": "dec"}).reset_index(drop=True)


def nearest_arcsec(stars: pd.DataFrame, others: pd.DataFrame) -> np.ndarray:
    """Distance on the sky from each star to the nearest of the others."""
    def xyz(t):
        ra, dec = np.radians(t["ra"].to_numpy(float)), np.radians(t["dec"].to_numpy(float))
        return np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    chord, _ = cKDTree(xyz(others)).query(xyz(stars))
    return np.degrees(2 * np.arcsin(chord / 2)) * 3600


def fetch(folder: Path) -> int:
    import requests
    folder.mkdir(parents=True, exist_ok=True)
    page = requests.get(PAGE, timeout=60)
    page.raise_for_status()
    links = sorted(set(re.findall(r'href="([^"]*tcestats\.csv)"', page.text)))

    def one(link):
        out = folder / link.rsplit("/", 1)[1]
        if out.exists():
            return 0
        r = requests.get("https://archive.stsci.edu" + link, timeout=100)
        r.raise_for_status()
        tmp = out.with_suffix(".part")
        tmp.write_bytes(r.content)
        tmp.replace(out)
        return 1

    with ThreadPoolExecutor(8) as pool:
        return sum(pool.map(one, links))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--date")
    ap.add_argument("--private", type=Path, default=ROOT / "results" / "candidates")
    a = ap.parse_args(argv)
    if a.fetch:
        print(f"{fetch(TCE_DIR)} new TCE files")
    if not a.date:
        return 0
    stars = our_stars(a.private)
    tces, n_files = read_tces(TCE_DIR, stars["tic"])
    print(f"{len(stars)} dips on {stars['tic'].nunique()} stars; {n_files} TCE files: {tces['ticid'].nunique()} of our stars have a TCE")
    rows = [dict(tic=int(r.ticid), source=f"TCE {r.sectors}", period=r.tce_period, t0_btjd=r.tce_time0bt,
                 hours=getattr(r, "tce_duration", None), ppm=getattr(r, "tce_depth", None)) for r in tces.itertuples()]
    for p in sorted(PAPER_DIR.glob("*")):
        if p.suffix not in (".src", *TEXT) or p == HOSTS:
            continue
        try:
            text = package_text(p)
        except ValueError as e:
            print(f"{p.name}: NOT READ, {e}")
            continue
        hits = named_stars(text, stars["tic"])
        print(f"{p.name}: {len(set(NUMBER.findall(text)))} long numbers in the text, {len(hits)} of our stars")
        rows += [dict(tic=t, source=p.name) for t in hits]
    if HOSTS.exists():
        where, hosts = positions(ROOT / "data" / "catalogs" / "spoc_targets"), pd.read_csv(HOSTS, usecols=["ra", "dec"])
        where["arcsec"] = nearest_arcsec(where, hosts)
        ours = where[where["tic"].isin(stars["tic"])]
        print(f"{HOSTS.name}: {len(hosts)} positions; within 5 arcsec: {(where['arcsec'] < 5).sum()} of {len(where)} target stars, "
              f"{(ours['arcsec'] < 5).sum()} of our {len(ours)} stars (nearest: {ours['arcsec'].min():.0f} arcsec)")
        rows += [dict(tic=int(t), source=HOSTS.name) for t in ours.loc[ours["arcsec"] < 5, "tic"]]
    out = a.private / f"literature_{a.date}.csv"
    pd.DataFrame(rows, columns=["tic", "source", "period", "t0_btjd", "hours", "ppm"]).merge(
        stars.groupby("tic", as_index=False).agg(verdict=("verdict", "first"), search=("search", "first")), on="tic").to_csv(out, index=False)
    print(f"written: {out.name} (private)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
