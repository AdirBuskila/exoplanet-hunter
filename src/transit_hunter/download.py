# AI-assisted (Claude): TESS light-curve download via lightkurve, stored as compact .npz files.
"""Download TESS light curves from MAST and store one small .npz per (star, sector).

File name: TIC<id>_S<sector>_<author>.npz with arrays time (BTJD days), flux (normalized),
flux_err, plus scalars tic, sector, exptime. The original FITS file is deleted afterwards
unless keep_raw=True (disk space: FITS ~2 MB vs npz ~0.3 MB per sector).
"""
from pathlib import Path
from typing import Collection
import os
import re
import shutil
import time
import urllib.request
import warnings

import numpy as np

from .config import LC_DIR, RAW_DIR


def lc_path(tic: int, sector: int, author: str = "SPOC", out_dir: Path = LC_DIR) -> Path:
    return out_dir / f"TIC{int(tic)}_S{int(sector):03d}_{author}.npz"


# AI-assisted (Claude), 16 Dec 2026
def star_light_curves(tic: int, main: Path = LC_DIR) -> dict[int, Path]:
    """sector -> 2-minute light curve of one star, from the main folder and from the folders of single sectors next to it
    (lc_s089, lc_s109, ...; scripts/34_new_sector.py). Merged folders like lc_older hold the same files and are not read."""
    out = {}
    for d in (*sorted(main.parent.glob(f"{main.name}_s[0-9][0-9][0-9]")), main):      # the main folder wins
        for p in d.glob(f"TIC{int(tic)}_S*_SPOC.npz"):
            out[int(p.name.split("_S")[1][:3])] = p
    return dict(sorted(out.items()))


def is_valid_npz(path: Path) -> bool:
    """True only if the file opens and holds `time` and `flux` (a half-written file is not valid)."""
    try:
        with np.load(path) as z:
            return "time" in z.files and "flux" in z.files and z["time"].size > 0
    except Exception:
        return False


def save_npz_atomic(path: Path, **arrays) -> None:
    """Write to a temporary file first, then rename, so an interrupted write never leaves a broken .npz."""
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def save_lightcurve(lc, tic: int, author: str = "SPOC", out_dir: Path = LC_DIR) -> Path | None:
    """Convert a lightkurve LightCurve to our .npz (flux divided by its median). None if < 100 good points."""
    sector = int(lc.sector)
    time = np.asarray(lc.time.value, dtype=np.float64)
    flux = np.ma.filled(np.ma.asarray(lc.flux.value, dtype=np.float64), np.nan)
    ferr = np.ma.filled(np.ma.asarray(lc.flux_err.value, dtype=np.float64), np.nan)
    ok = np.isfinite(time) & np.isfinite(flux)
    if ok.sum() < 100:
        return None
    med = np.nanmedian(flux[ok])
    out = lc_path(tic, sector, author, out_dir)
    save_npz_atomic(out, time=time[ok], flux=(flux[ok] / med).astype(np.float32),
                    flux_err=(ferr[ok] / med).astype(np.float32),
                    tic=int(tic), sector=sector, exptime=float(np.nanmedian(np.diff(time[ok])) * 86400.0))
    return out


# --- Fast path: MAST bulk-download scripts list the exact URL of every SPOC light curve of a sector ---
CURL_SCRIPT_URL = "https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{sector}_lc.sh"
_LC_NAME_RE = re.compile(r"(https://\S+?(tess\d+-s(\d{4})-(\d{16})-\d{4}-s_lc\.fits))")


def parse_curl_script(text: str) -> dict[tuple[int, int], str]:
    """{(tic, sector): url} from a MAST tesscurl_sector_N_lc.sh script."""
    out = {}
    for m in _LC_NAME_RE.finditer(text):
        out[(int(m.group(4)), int(m.group(3)))] = m.group(1)
    return out


# AI-assisted (Claude), 28 Dec 2026: tries again when the archive answers "503 Service Unavailable" (it stopped the notebook on Colab)
def sector_lc_urls(sector: int, cache_dir: Path, tries: int = 8) -> dict[tuple[int, int], str]:
    """All SPOC 2-min light-curve URLs of one sector (script cached in cache_dir). Waits 5, 10, 15, ... seconds between tries."""
    from .targets import _get

    cache = Path(cache_dir) / f"tesscurl_sector_{int(sector)}_lc.sh"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(_get(CURL_SCRIPT_URL.format(sector=int(sector)), timeout=120, tries=tries))
    return parse_curl_script(cache.read_text())


def download_lc_url(url: str, tic: int, out_dir: Path = LC_DIR, keep_raw: bool = False,
                    tries: int = 3) -> Path | None:
    """Download one SPOC light-curve FITS by URL, convert it to .npz, delete the FITS. None on failure."""
    import lightkurve as lk

    fits = RAW_DIR / url.rsplit("/", 1)[-1]
    tmp = fits.with_name(fits.name + ".part")
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
                shutil.copyfileobj(r, fh)
            os.replace(tmp, fits)
            break
        except Exception:
            if k == tries - 1:
                tmp.unlink(missing_ok=True)
                return None
            time.sleep(5 * (k + 1))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lc = lk.read(str(fits), quality_bitmask="default")
        return save_lightcurve(lc, tic, "SPOC", out_dir)
    except Exception:
        return None
    finally:
        if not keep_raw:
            try:
                fits.unlink(missing_ok=True)
            except OSError:   # Windows: file still open (memory-mapped); left for a later cleanup
                pass


def download_star(tic: int, author: str = "SPOC", exptime: int | None = 120, max_sectors: int | None = None,
                  out_dir: Path = LC_DIR, keep_raw: bool = False, verbose: bool = True,
                  sectors: Collection[int] | None = None) -> list[Path]:
    """Download every available sector of one star. Returns the .npz paths (existing ones are skipped).

    author="SPOC", exptime=120  -> the 2-minute "postage stamp" light curves (about 20k stars per sector)
    author="QLP",  exptime=None -> MIT Quick-Look Pipeline light curves from the full-frame images
    sectors: if given, only these sectors are downloaded.
    """
    import lightkurve as lk  # imported here so the rest of the package works without it

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sr = lk.search_lightcurve(f"TIC {int(tic)}", mission="TESS", author=author, exptime=exptime)
    if len(sr) == 0:
        if verbose:
            print(f"TIC {tic}: no {author} light curves")
        return []

    if sectors is not None:
        wanted = {int(s) for s in sectors}
        keep = [i for i in range(len(sr)) if int(sr.table["sequence_number"][i]) in wanted]
        sr = sr[keep]
        if len(sr) == 0:
            return []

    saved = []
    n = len(sr) if max_sectors is None else min(len(sr), max_sectors)
    for i in range(n):
        try:
            sector = int(sr.table["sequence_number"][i])
        except Exception:
            sector = None
        if sector is not None and is_valid_npz(lc_path(tic, sector, author, out_dir)):
            saved.append(lc_path(tic, sector, author, out_dir))
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                lc = sr[i].download(download_dir=str(RAW_DIR), quality_bitmask="default")
        except Exception as e:  # network errors, corrupt files: skip this sector, keep going
            if verbose:
                print(f"TIC {tic} row {i}: download failed ({type(e).__name__}: {e})")
            continue
        out = save_lightcurve(lc, tic, author, out_dir)
        if out is None:
            continue
        saved.append(out)
        if not keep_raw and getattr(lc, "filename", None):
            try:
                Path(lc.filename).unlink()
            except OSError:
                pass
    if verbose:
        print(f"TIC {tic}: {len(saved)} sector(s)")
    return saved


def load_npz(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
