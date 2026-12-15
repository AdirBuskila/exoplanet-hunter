# AI-assisted (Claude): known variable stars (VSX) among our stars. Daily task, 16 Dec 2026.
"""Usage:
    python scripts/32_vsx_check.py --known <vetting_known_<d>.csv> --date <d>     control on planets and eclipsing binaries
    python scripts/32_vsx_check.py --events <candidates.csv>                       adds the check to a candidate table

--known: how many stars with confirmed planets would be rejected (should be 0), and how many known eclipsing binaries
         VSX knows. Writes results/vsx_known_<d>.md (counts only).
--events: asks VSX for every star of the table, writes the new columns, flags and tiers back (the old table is kept next
         to it as candidates_before_vsx.csv). Private folder; prints counts only.
The answers are cached in results/candidates/vsx.csv (private).
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd

from transit_hunter import vsx
from transit_hunter.candidates import add_tiers, add_vsx, star_table
from transit_hunter.config import ROOT

RESULTS = ROOT / "results"
CACHE = RESULTS / "candidates" / "vsx.csv"


def control_table(groups: pd.DataFrame, verdicts: pd.DataFrame) -> pd.DataFrame:
    """One row per group of stars: how many were asked and what VSX says about the star itself."""
    m = groups.merge(verdicts, on="tic", how="inner")
    g = m.groupby("group", sort=False)
    return pd.DataFrame(dict(stars=g.size(),
                             eclipsing=g["vsx_own_kind"].agg(lambda k: int((k == "eclipsing").sum())),
                             young=g["vsx_own_kind"].agg(lambda k: int((k == "young").sum())),
                             other_variable=g["vsx_own_kind"].agg(lambda k: int((k == "other").sum())),
                             not_listed=g["vsx_own_kind"].agg(lambda k: int((k == "none").sum())),
                             eb_within_3_pixels=g["vsx_eb_near_arcsec"].agg(lambda d: int(d.notna().sum()))))


def main(argv=None):
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--known", type=Path)
    src.add_argument("--events", type=Path)
    ap.add_argument("--date")
    a = ap.parse_args(argv)
    if a.known:
        if not a.date:
            ap.error("--known needs --date")
        groups = pd.read_csv(a.known)[["tic", "group"]].drop_duplicates()
        table = control_table(groups, vsx.star_verdicts(vsx.lookup(groups["tic"], CACHE)))
        missing = groups["tic"].nunique() - pd.read_csv(CACHE)["tic"].isin(groups["tic"]).pipe(
            lambda m: pd.read_csv(CACHE).loc[m, "tic"].nunique())
        head = "| group | " + " | ".join(table.columns) + " |\n|" + "---|" * (len(table.columns) + 1)
        rows = "\n".join(f"| {i} | " + " | ".join(str(v) for v in r) + " |" for i, r in zip(table.index, table.values))
        md = RESULTS / f"vsx_known_{a.date}.md"
        md.write_text(f"""# Known variable stars (VSX) on known objects - {a.date}

AI-assisted (Claude), daily task. Script: `scripts/32_vsx_check.py --known`. VSX = the AAVSO list of known variable stars.
"eclipsing" on the star itself rejects a dip (flag `vsx_eclipsing`); the rest is information. Stars that could not be asked: {missing}.

{head}
{rows}
""", encoding="utf-8")
        print(md.read_text(encoding="utf-8"))
        return
    old = pd.read_csv(a.events, keep_default_na=True)
    verdicts = vsx.star_verdicts(vsx.lookup(old["tic"], CACHE))
    table = add_tiers(add_vsx(old, verdicts))
    backup = a.events.with_name("candidates_before_vsx.csv")
    if not backup.exists():
        shutil.copy2(a.events, backup)
    table.to_csv(a.events, index=False)
    star_table(table).to_csv(a.events.with_name("candidate_stars.csv"), index=False)
    print(f"{old['tic'].nunique()} stars, {len(verdicts)} answered")
    print(pd.crosstab(old["tier"], table["tier"]))
    print(table.drop_duplicates("tic").groupby("tier")["vsx_own_kind"].value_counts())


if __name__ == "__main__":
    main()
