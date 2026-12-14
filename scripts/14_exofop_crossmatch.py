# AI-assisted (Claude): cross-match search events with today's ExoFOP TOI and CTOI tables, 14 Dec 2026.
"""Usage:
    python scripts/14_exofop_crossmatch.py --events results/candidates/search_<date>/events.csv --date <YYYY-MM-DD>
        [--min-score 0.9]
        -> <same folder>/exofop_crossmatch.csv (PRIVATE: per-event table)
           results/exofop_crossmatch_<date>.md (committed: counts only, no star names)

Downloads the two public tables once per date into data/catalogs/exofop_{toi,ctoi}_<date>.csv.
See src/transit_hunter/exofop.py for the matching rule.
"""
import argparse
from pathlib import Path

import pandas as pd

from transit_hunter.catalog import TOI_CSV
from transit_hunter.config import RESULTS_DIR
from transit_hunter.exofop import STATUSES, crossmatch, fetch_tables, load_ephemerides, new_since


def report(x: pd.DataFrame, toi: pd.DataFrame, ctoi: pd.DataFrame, old_toi: pd.DataFrame, n_stars: int,
           our_tics, date: str, min_score: float) -> str:
    our = set(int(t) for t in our_tics)
    new_toi = new_since(old_toi, toi, our)
    lines = [f"# ExoFOP cross-match - {date}", "",
             "AI-assisted (Claude), daily task. Script: `scripts/14_exofop_crossmatch.py`; rule in",
             "`src/transit_hunter/exofop.py`.", "",
             f"Tables downloaded {date}: {len(toi)} TOIs (TESS team) and {len(ctoi)} CTOIs (community candidates).",
             f"On our {n_stars} searched stars: {toi[toi['tic'].isin(our)]['tic'].nunique()} stars with a TOI, "
             f"{ctoi[ctoi['tic'].isin(our)]['tic'].nunique()} stars with a CTOI. New TOIs on our stars since the "
             f"table used for training (22 Nov): {len(new_toi)} on {new_toi['tic'].nunique()} stars.", "",
             f"Events of the search with score >= {min_score:g}: {len(x)} on {x['tic'].nunique()} stars.", "",
             "| ExoFOP status of the event | events | stars | meaning |", "|---|---|---|---|"]
    meaning = {"toi_transit": "falls on a predicted transit of a TOI", "ctoi_transit": "falls on a predicted "
               "transit of a community candidate", "toi_similar": "not at a predicted time, but same depth and duration "
               "(factor 2) as the star's TOI: stale ephemeris", "ctoi_similar": "same, for a community candidate",
               "star_has_toi": "the star has a TOI; this dip is at another time and looks different",
               "star_has_ctoi": "the star has a CTOI; this dip is at another time and looks different", "not_on_exofop": "star has no TOI or CTOI"}
    for s in STATUSES:
        b = x[x["xm_status"] == s]
        lines.append(f"| {s} | {len(b)} | {b['tic'].nunique()} | {meaning[s]} |")
    if "known_toi" in x.columns:
        old = x["known_toi"].astype(bool)
        now = x["xm_status"].isin(["toi_transit", "toi_similar"])
        lines += ["", f"Check against the search's own flag (`known_toi`, 22 Nov table, fixed timing window): "
                  f"{int((old & now).sum())} events agree, {int((old & ~now).sum())} were flagged then but not now, "
                  f"{int((~old & now).sum())} only now (a timing window that grows with the orbit count, and the 'similar' "
                  "rule for drifted ephemerides)."]
    cols = [c for c in ("is_eb", "deep_dip", "known_object") if c in x.columns]
    if cols:
        free = x[(x["xm_status"] == "not_on_exofop") & ~x[cols].astype(bool).any(axis=1)]
        lines += ["", f"Not on ExoFOP and not flagged as eclipsing binary, deep-dip star or known planet: "
                  f"{len(free)} events on {free['tic'].nunique()} stars. These still have to pass the vetting checks;"
                  " this number is NOT a count of candidates."]
    lines += ["", "How to read this: 'not on ExoFOP' is a statement about the two lists on this date only. A dip on a",
              "star that already has a TOI is kept only if it neither falls on that TOI's transits nor looks like them",
              "(it could be a second, longer-period planet); it is listed separately.", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--min-score", type=float, default=0.9)
    ap.add_argument("--date", default=pd.Timestamp.now().strftime("%Y-%m-%d"))
    ap.add_argument("--force", action="store_true", help="download the tables again")
    args = ap.parse_args()
    toi_path, ctoi_path = fetch_tables(args.date, force=args.force)
    toi, ctoi = load_ephemerides(toi_path, "toi"), load_ephemerides(ctoi_path, "ctoi")
    old_toi = load_ephemerides(TOI_CSV, "toi")
    ev = pd.read_csv(args.events)
    stars = pd.read_csv(args.events.parent / "stars.csv") if (args.events.parent / "stars.csv").exists() else ev
    x = crossmatch(ev[ev["score"] >= args.min_score], toi, ctoi)
    out = args.events.parent / "exofop_crossmatch.csv"
    x.to_csv(out, index=False)
    md = RESULTS_DIR / f"exofop_crossmatch_{args.date}.md"
    md.write_text(report(x, toi, ctoi, old_toi, stars["tic"].nunique(), stars["tic"].unique(), args.date,
                         args.min_score), encoding="utf-8")
    print(f"{len(x)} events -> {out} (private)\n{md}")
    print(x["xm_status"].value_counts().to_string())


if __name__ == "__main__":
    main()
