# AI-assisted (Claude): join all vetting results into one candidate table with a tier per event, 14 Dec 2026.
"""One row per search event, one verdict ("tier") per row.

The checks live in three places: the light-curve checks (vetting.py: is the dip still there after a local
detrend, is it too big / too long / V-shaped, ...), the nearby-star check (neighbours.py) and the ExoFOP
cross-match (exofop.py). This module only COMBINES their columns. The tiers, tested in this order (the first
that applies wins):

  known                    the dip is a catalogued object: it falls on a predicted transit of a TOI / CTOI, or
                           looks like the star's TOI / CTOI (drifted ephemeris), or the search flagged it as a
                           known TOI transit
  eclipsing_binary         the star is in the TESS eclipsing-binary catalogue
  failed_vetting           at least one light-curve check raised a flag (listed in `flags`)
  candidate_on_known_star  passed every check, but the star already has a TOI / CTOI / known planet and this dip
                           is neither on its transits nor similar to them (maybe a second, longer-period planet)
  candidate                passed every check, nothing catalogued on the star

"candidate" here means "survived the automatic checks", not "planet": the centroid test (pixel data) and a
look by eye come after. `cautions` lists things that do not reject an event but a person should know:
  near_gap        the dip is next to a data gap or the end of the light curve (edges of gaps make fake dips)
  blend_possible  a catalogued star within 3 TESS pixels is bright enough to have made the dip (the normal case
                  for shallow dips; needs the centroid test)
  blend_unknown   no neighbour list for the star
  deep_dip_star   the star has a dip with SNR > 15 somewhere (these stars were kept out of training)
"""
from __future__ import annotations

import pandas as pd

from transit_hunter.exofop import KNOWN_STATUSES

TIERS = ["known", "eclipsing_binary", "failed_vetting", "candidate_on_known_star", "candidate"]
CANDIDATE_TIERS = TIERS[3:]
CAUTIONS = ["near_gap", "blend_possible", "blend_unknown", "deep_dip_star"]


def _true(row, col: str) -> bool:
    v = row.get(col, False)
    return bool(v) if pd.notna(v) else False


def tier_of(row) -> str:
    """The tier of one event (a dict or Series with the columns of the three checks; missing ones count as
    'nothing found', except `flags`, which must be there: an event that was never vetted is not a candidate)."""
    if row.get("xm_status", "") in KNOWN_STATUSES or _true(row, "known_toi"):
        return "known"
    if _true(row, "is_eb"):
        return "eclipsing_binary"
    flags = row.get("flags", None)
    if flags is None or (not isinstance(flags, str) and pd.isna(flags)):
        flags = "" if "passed" in row and _true(row, "passed") else "not_vetted"
    if flags != "":
        return "failed_vetting"
    if row.get("xm_status", "") in ("star_has_toi", "star_has_ctoi") or _true(row, "known_object"):
        return "candidate_on_known_star"
    return "candidate"


def cautions_of(row) -> list[str]:
    out = []
    if _true(row, "near_gap"):
        out.append("near_gap")
    n = row.get("nb_n_possible", float("nan"))
    if pd.isna(n):
        out.append("blend_unknown")
    elif n > 0:
        out.append("blend_possible")
    if _true(row, "deep_dip"):
        out.append("deep_dip_star")
    return out


def add_tiers(events: pd.DataFrame) -> pd.DataFrame:
    """events + `tier` and `cautions` (';'-joined), sorted: candidates first, then by score."""
    out = events.copy()
    rows = out.to_dict("records")
    out["tier"] = [tier_of(r) for r in rows]
    out["cautions"] = [";".join(cautions_of(r)) for r in rows]
    out["_rank"] = out["tier"].map({t: -i for i, t in enumerate(TIERS)})
    by = ["_rank"] + (["score"] if "score" in out else [])
    return out.sort_values(by, ascending=[True] + [False] * (len(by) - 1), kind="stable") \
              .drop(columns="_rank").reset_index(drop=True)


def star_table(table: pd.DataFrame) -> pd.DataFrame:
    """One row per star: its best tier (candidate beats known ...), event counts and the best score."""
    rank = {t: i for i, t in enumerate(TIERS)}
    rows = []
    for tic, g in table.groupby("tic"):
        best = max(g["tier"], key=rank.get)
        c = g[g["tier"].isin(CANDIDATE_TIERS)]
        rows.append(dict(tic=tic, best_tier=best, n_events=len(g), n_candidate_events=len(c),
                         sectors=",".join(str(s) for s in sorted(set(g["sector"]))) if "sector" in g else "",
                         max_score=g["score"].max() if "score" in g else float("nan"),
                         max_candidate_score=c["score"].max() if len(c) and "score" in c else float("nan")))
    return pd.DataFrame(rows).sort_values(["max_candidate_score", "max_score"], ascending=False,
                                          na_position="last").reset_index(drop=True)


def summary(table: pd.DataFrame) -> pd.DataFrame:
    """Counts only (safe to publish): events and stars per tier."""
    rows = [dict(tier=t, events=int((table["tier"] == t).sum()),
                 stars=int(table.loc[table["tier"] == t, "tic"].nunique())) for t in TIERS]
    return pd.DataFrame(rows)
