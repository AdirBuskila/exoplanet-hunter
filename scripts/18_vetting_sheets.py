# AI-assisted (Claude): vetting sheets (pixel-data pictures) for a table of dips, daily task 14 Dec 2026.
"""Usage:
    python scripts/18_vetting_sheets.py --events <table.csv> --out-dir <folder> [--status off_target] [--n 50]
        table.csv: a table with tic, sector, t_start, t_end (and, if present, the cen_* columns of
        17_centroid_check.py / 15_candidate_table.py --centroid). --status keeps only rows with that cen_status.
        -> one PNG per dip (src/transit_hunter/vetting_sheet.py explains the panels) + index.csv.
        PRIVATE when the table holds candidates: write under results/candidates/.

Uses the pixel files already in data/processed/tpf (17_centroid_check.py downloads them); rows without one are
skipped and counted.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.centroid import tpf_path
from transit_hunter.config import DATA
from transit_hunter.vetting_sheet import event_sheet

TPF_DIR = DATA / "processed" / "tpf"


def _f(r, k, fmt):
    v = r.get(k, np.nan)
    try:
        return format(float(v), fmt) if np.isfinite(float(v)) else "-"
    except (TypeError, ValueError):
        return "-"


def sheets(events: pd.DataFrame, out_dir: Path, tpf_dir: Path = TPF_DIR) -> pd.DataFrame:
    rows = []
    for k, r in enumerate(events.to_dict("records"), 1):
        p = tpf_path(r["tic"], r["sector"], tpf_dir)
        name = f"{k:03d}_TIC{int(r['tic'])}_S{int(r['sector'])}_{float(r['t_start']):.2f}.png"
        ok = False
        if p.exists():
            with np.load(p) as z:
                title = (f"TIC {int(r['tic'])}  S{int(r['sector'])}  t = {float(r['t_start']):.3f}-"
                         f"{float(r['t_end']):.3f}  depth {_f(r, 'local_depth', '.4f')}  "
                         f"local SNR {_f(r, 'local_snr', '.1f')}  score {_f(r, 'score', '.3f')}")
                note = (f"centroid: {r.get('cen_status', '-')}  spot SNR {_f(r, 'cen_snr', '.1f')}  offset "
                        f"{_f(r, 'cen_offset_pix', '.2f')} pix = {_f(r, 'cen_offset_sigma', '.1f')} sigma  "
                        f"tier {r.get('tier', '-')}  flags {r.get('flags', '-')}")
                ok = event_sheet(z["time"], z["flux"], z["aperture"], z["target_xy"], float(r["t_start"]),
                                 float(r["t_end"]), out_dir / name, title, note)
        rows.append({"sheet": name if ok else "", "tic": int(r["tic"]), "sector": int(r["sector"]),
                     "t_start": r["t_start"], "status": "ok" if ok else ("no_tpf" if not p.exists() else "no_flank")})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--status", help="keep only rows with this cen_status")
    ap.add_argument("--n", type=int, default=50)
    args = ap.parse_args(argv)
    ev = pd.read_csv(args.events)
    if args.status:
        ev = ev[ev["cen_status"] == args.status]
    if "score" in ev:
        ev = ev.sort_values("score", ascending=False)
    idx = sheets(ev.head(args.n), args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    idx.to_csv(args.out_dir / "index.csv", index=False)
    print(idx["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
