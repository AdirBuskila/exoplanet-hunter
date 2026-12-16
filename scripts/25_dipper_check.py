# AI-assisted (Claude): the dipper check on candidates and on confirmed planets. Daily task, 15 Dec 2026.
"""Usage:
    python scripts/25_dipper_check.py --events <candidates.csv> --out-dir <PRIVATE folder> [--tiers candidate,...]
    python scripts/25_dipper_check.py --tics-file <csv with a tic column> --out-dir <PRIVATE folder>

For every star: our 2-minute light curves plus the full-frame ones (QLP, TARS) of all other sectors
(scripts/23_other_sectors.py downloads and caches them), then src/transit_hunter/dippers.py on each sector.
Writes dipper_sectors.csv (a row per star and sector) and dipper_stars.csv (a row per star).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.config import PipelineConfig
from transit_hunter.dataset import load_binned
from transit_hunter.dippers import is_dipper, sector_stats
from transit_hunter.download import star_light_curves


def _other_sectors():
    import importlib.util
    p = Path(__file__).resolve().parent / "23_other_sectors.py"
    spec = importlib.util.spec_from_file_location(p.stem, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def star_rows(tic: int, ffi) -> list[dict]:
    cfg, rows = PipelineConfig(max_nan_frac=0.25), []
    own = star_light_curves(tic)      # 16 Dec: also sectors 89-98 and 109, where we have them
    for s, p in own.items():
        rows.append(dict(tic=tic, sector=s, source="2min", **sector_stats(*load_binned(p, cfg))))
    try:
        more = ffi.ffi_light_curves(tic, set(own))
    except Exception as e:
        print(f"TIC {tic}: full-frame list failed ({type(e).__name__})", flush=True)
        more = {}
    for s, (src, p) in more.items():
        with np.load(p) as z:
            rows.append(dict(tic=tic, sector=s, source=src, **sector_stats(z["time"], z["flux"])))
    return rows


def run(tics) -> pd.DataFrame:
    """One row per star and sector (sector_stats) for these stars."""
    ffi = _other_sectors()
    with ThreadPoolExecutor(4) as ex:
        return pd.DataFrame([r for rows in ex.map(lambda t: star_rows(int(t), ffi), tics) for r in rows])


def star_summary(sectors: pd.DataFrame) -> pd.DataFrame:
    """One row per star: sectors judged, how many look like a dipper, and the worst fading."""
    s = sectors.assign(dipper=[is_dipper(r) for r in sectors.to_dict("records")])
    g = s.groupby("tic")
    return pd.DataFrame(dict(n_sectors=g["amp"].count(), n_dipper=g["dipper"].sum(), max_amp=g["amp"].max(),
                             max_asym=g["asym"].max())).reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--events", type=Path)
    src.add_argument("--tics-file", type=Path)
    ap.add_argument("--tiers", default="candidate,candidate_on_known_star")
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    df = pd.read_csv(a.events or a.tics_file)
    if a.events:
        df = df[df["tier"].isin(a.tiers.split(","))]
    tics = sorted(df["tic"].astype(int).unique())
    sec = run(tics)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    sec.to_csv(a.out_dir / "dipper_sectors.csv", index=False)
    stars = star_summary(sec)
    stars.to_csv(a.out_dir / "dipper_stars.csv", index=False)
    print(f"{len(stars)} stars, {int((stars['n_dipper'] > 0).sum())} with a dipper sector")


if __name__ == "__main__":
    main()
