# AI-assisted (Claude): is a second, slower planet hidden around stars with known planets? 23 Dec 2026.
"""Usage:
    for i in 0 1 2 3; do python scripts/61_known_hosts_again.py --date <d> --part $i/4 & done; wait      side by side, 4 CPU threads each
    python scripts/61_known_hosts_again.py --date <d>      seconds: joins the parts, writes the new events of each block and results/known_hosts_again_<d>.md
    then per block that has new events:  python scripts/15_candidate_table.py --events <folder>/events.csv --pool <old folder>/events.csv --min-score <cut> ... --centroid

Script 60 showed that a second dip in the same 7-day window lowers the score of the first (61% -> 39% above the cut). So a slow planet next to a
known fast one was easy to miss in all searches. Here every searched light curve of a star with a known planet or planet candidate (ExoFOP) is
searched again after ALL catalogued transits of that star were taken out (script 60's take_out).
Rules, written in docs/AUTO_DECISIONS.md (23 Dec 17:30) before this search:
  - same networks, same event rules, each block keeps its own score cut;
  - an event is NEW only if it is above the cut, did not overlap an event above the cut in the first search, and does not touch a replaced
    stretch or the time within one transit length of it;
  - then the usual automatic checks and the look by eye. The result is reported whatever it is.
Noise check: the same light curves upside down (transits taken out first), with the same rules. Those new events are noise by construction.
"""
import argparse
import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.catalog import load_toi_table
from transit_hunter.config import DATA, RESULTS_DIR, ROOT
from transit_hunter.dataset import FOLD_CSV_NAME, load_binned, read_folds
from transit_hunter.search import (add_flags, allowed_members, covered_mask, flag_duos, invert, load_members, members_pipeline, search_many,
                                   star_flags, window_starts)

PRIV = RESULTS_DIR / "candidates"
PLANETS = ("CP", "KP", "PC", "APC")
MARGIN_D = 0.02                                                             # take_out's own margin


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name[3:-3], Path(__file__).with_name(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def touches(t_start, t_end, transits, margin_d: float = MARGIN_D) -> np.ndarray:
    """Events that overlap a replaced stretch or the time within one transit length of it. transits: (mid-time, length)."""
    a, b = np.atleast_1d(np.asarray(t_start, float)), np.atleast_1d(np.asarray(t_end, float))
    hit = np.zeros(len(a), bool)
    for t, d in transits:
        half = 1.5 * d + margin_d
        hit |= (a <= t + half) & (b >= t - half)
    return hit


def new_events(ev: pd.DataFrame, before: pd.DataFrame, transits, cut: float) -> pd.DataFrame:
    """The events of one light curve that count as new (rules at the top). before: its events in the first search."""
    ev = ev[ev["score"] >= cut]
    old = before[before["score"] >= cut]
    seen = np.zeros(len(ev), bool)
    for o in old.itertuples():
        seen |= ((ev["t_start"] <= o.t_end) & (ev["t_end"] >= o.t_start)).to_numpy()
    return ev[~seen & ~touches(ev["t_start"], ev["t_end"], transits)]


def targets_csv(name: str, lc_dir: Path) -> Path:
    """Star list of a block: data/processed/lc_<x> -> data/catalogs_<x>/mdwarf_targets.csv."""
    return DATA / lc_dir.name.replace("lc", "catalogs", 1) / "mdwarf_targets.csv"


def run(i: int, n: int, folder: Path, log=print) -> None:
    import torch
    torch.set_num_threads(max(1, 16 // n))
    s59, s60, known = (_script(x) for x in ("59_same_star_copies.py", "60_second_dip_in_window.py", "49_known_planet_yield.py"))
    device = torch.device("cpu")
    members = load_members(DATA / "processed" / "models_cf_inv", device)
    cfg, folds, toi = members_pipeline(members), read_folds(DATA / "catalogs" / FOLD_CSV_NAME), load_toi_table()
    pts = round(cfg.detrend_window_days / cfg.cadence_days)
    hosts = set(toi.loc[toi["disposition"].isin(PLANETS), "tic"])
    for name, (search, lc_dir, cut) in known.SEARCHES.items():
        done = folder / f"lcs_{name}_{i}of{n}.csv"                          # written last: a stopped part continues with the next block
        if done.exists():
            continue
        lcs = pd.read_csv(PRIV / search / "injections_recovered.csv", usecols=["lc_id", "tic", "sector", "group"])
        lcs = lcs[lcs["tic"].isin(hosts)].iloc[i::n]
        flags = star_flags(pd.read_csv(targets_csv(name, lc_dir)))
        before = {k: pd.read_csv(PRIV / search / f"{f}.csv") for k, f in (("real", "events"), ("inverted", "inverted_events"))}
        info, found = [], {"real": [], "inverted": []}
        for r in lcs.itertuples():
            time, flux = load_binned(lc_dir / f"TIC{r.tic}_S{r.sector:03d}_SPOC.npz", cfg)
            times = s59.catalogued_transits(toi, r.tic, time)
            starts = window_starts(flux, cfg)
            ok = covered_mask(len(flux), starts, cfg) & np.isfinite(flux)
            free = ok & ~touches(time, time, times)
            inside = np.zeros(len(time), bool)
            for t, d in times:
                inside |= np.abs(time - t) <= d / 2 + MARGIN_D
            taken = int((inside & ok).sum())
            info.append(dict(lc_id=r.lc_id, tic=r.tic, sector=r.sector, transits=len(times), steps_taken=taken, days=ok.sum() * cfg.cadence_days,
                             days_free=free.sum() * cfg.cadence_days))
            if not taken:
                continue                                                    # nothing to take out: the first search stands
            clean = s60.take_out(time, flux, times, pts, np.random.default_rng([62, int(r.lc_id)]))
            items, mem = [(time, clean), (time, invert(clean))], allowed_members(int(r.tic), folds, members)
            for (kind, old), (t, x), res in zip(before.items(), items, search_many(items, mem, device, cfg)):
                ev = s59.events_of(t, x, res, cfg)
                ev = new_events(ev, old[(old["tic"] == r.tic) & (old["sector"] == r.sector)], times, cut)
                if len(ev):
                    star = flags.loc[r.tic] if r.tic in flags.index else {}
                    found[kind].append(add_flags(ev, r.tic, r.sector, t, x, star, toi[toi["tic"] == r.tic], len(mem), cfg).assign(
                        lc_id=r.lc_id, group=r.group))
        for kind, parts in found.items():
            if parts:
                pd.concat(parts, ignore_index=True).to_csv(folder / f"{kind}_{name}_{i}of{n}.csv", index=False)
        pd.DataFrame(info).to_csv(done, index=False)
        log(f"{name}: {len(info)} light curves, new events real {sum(map(len, found['real']))}, upside down {sum(map(len, found['inverted']))}")


def join(folder: Path, kind: str, name: str) -> pd.DataFrame:
    files = [f for f in sorted(folder.glob(f"{kind}_{name}_*of*.csv")) if re.search(r"_\d+of\d+\.csv$", f.name)]
    return pd.concat(map(pd.read_csv, files), ignore_index=True) if files else pd.DataFrame()


def report(rows: pd.DataFrame, date: str) -> str:
    L = [f"# Stars with known planets, searched again without their known dips - {date}", "",
         "AI-assisted (Claude), daily task. Script: `scripts/61_known_hosts_again.py` (rules at its top). Counts only.", "",
         "| sectors | score cut | light curves | with dips to take out | days searched | days left after taking out | new events | new events upside down (noise) |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows.itertuples():
        L.append(f"| {r.name} | {r.cut:.2f} | {r.lcs} | {r.changed} | {r.days:,.0f} | {r.free:,.0f} | {r.real} | {r.inverted} |")
    s = rows.drop(columns=["name", "cut"]).sum()
    L.append(f"| **all** | | {s.lcs:.0f} | {s.changed:.0f} | {s.days:,.0f} | {s.free:,.0f} | {s.real:.0f} | {s.inverted:.0f} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True)
    ap.add_argument("--part", help="i/n: every n-th light curve, starting with the i-th; without it the finished parts are joined")
    a = ap.parse_args(argv)
    folder = PRIV / f"known_hosts_parts_{a.date}"                           # private: star numbers
    if a.part:
        folder.mkdir(parents=True, exist_ok=True)
        i, n = map(int, a.part.split("/"))
        run(i, n, folder, log=lambda m: print(m, flush=True))
        return
    known, rows = _script("49_known_planet_yield.py"), []
    for name, (search, lc_dir, cut) in known.SEARCHES.items():
        lcs, real, inv = (join(folder, k, name) for k in ("lcs", "real", "inverted"))
        changed = lcs[lcs["steps_taken"] > 0]
        rows.append(dict(name=name, cut=cut, lcs=len(lcs), changed=len(changed), days=changed["days"].sum(), free=changed["days_free"].sum(),
                         real=len(real), inverted=len(inv)))
        if len(real):
            out = PRIV / f"search_{a.date}_hosts_{name}"
            out.mkdir(exist_ok=True)
            flag_duos(real).to_csv(out / "events.csv", index=False)
            if len(inv):
                inv.to_csv(out / "inverted_events.csv", index=False)
            print(f"python scripts/15_candidate_table.py --events {out.relative_to(ROOT).as_posix()}/events.csv --pool results/candidates/{search}/events.csv "
                  f"--min-score {cut} --date {a.date} --lc-dir {lc_dir.relative_to(ROOT).as_posix()} "
                  f"--targets {targets_csv(name, lc_dir).relative_to(ROOT).as_posix()} --centroid")
    text = report(pd.DataFrame(rows), a.date)
    (ROOT / "results" / f"known_hosts_again_{a.date}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
