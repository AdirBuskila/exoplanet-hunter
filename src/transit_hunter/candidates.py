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
  centroid_unmeasured  the centroid test (centroid.py) was run but the dip is too faint in the pixel images, or
                  there are no pixel data: nothing says the dip is on our star
  centroid_other_source  the dip is on our star, but something stronger changed elsewhere in the pixel stamp at
                  the same time (often an instrument effect: look at the event before trusting it)
  uneven_sky      the empty pixels changed as strongly as the star during the dip: stray light, often after a data gap (background.py)

The centroid test (AI-assisted, Claude, 14 Dec) is the one check on pixel data. It is run only on events that
passed everything else (each needs a 45 MB download). `add_centroid` writes its verdict into the table: a dip whose
missing light sits on another star gets the flag `centroid_off_target` and so falls to `failed_vetting`.

The background step (AI-assisted, Claude, 16 Dec; background.py, scripts/36_background_check.py) uses the same pixel data.
`add_background`: at least half of the dip is also missing in the empty pixels around the star (a passing asteroid, or another
jump of the sky background) -> flag `background_jump` (0 of 1,191 confirmed-planet dips).

The source-star step (AI-assisted, Claude, 15 Dec; source_star.py) then names the Gaia stars that fit the place of the
missing light. `add_source`: our star does not fit but another one does -> flag `source_other_star` (0 of 315
confirmed-planet dips); cautions `source_ambiguous` (our star fits and so does another) and `gaia_eb_possible` (one of
the stars that fit is in Gaia's eclipsing-binary catalogue).

The dipper step (AI-assisted, Claude, 15 Dec; dippers.py, scripts/25_dipper_check.py) looks at the star in every other TESS
sector. `add_dipper`: a star that fades irregularly by more than 5% in any sector gets the flag `dipper_star`.

The variable-star step (AI-assisted, Claude, 16 Dec; vsx.py, scripts/32_vsx_check.py) looks the star up in VSX, the list of
known variable stars. `add_vsx`: our star is listed as an eclipsing binary -> flag `vsx_eclipsing`; cautions `vsx_young`
(listed as a young or dusty star) and `vsx_eb_nearby` (a listed eclipsing binary within 3 TESS pixels).
"""
from __future__ import annotations

import pandas as pd

from transit_hunter.background import BACKGROUND_FLAG
from transit_hunter.exofop import KNOWN_STATUSES
from transit_hunter.vsx import VSX_FLAG

TIERS = ["known", "eclipsing_binary", "failed_vetting", "candidate_on_known_star", "candidate"]
CANDIDATE_TIERS = TIERS[3:]
CAUTIONS = ["near_gap", "blend_possible", "blend_unknown", "deep_dip_star", "centroid_unmeasured",
            "centroid_other_source", "source_ambiguous", "gaia_eb_possible", "vsx_young", "vsx_eb_nearby",
            "uneven_sky"]
CENTROID_FLAG = "centroid_off_target"
SOURCE_FLAG = "source_other_star"
DIPPER_FLAG = "dipper_star"
# AI-assisted (Claude), 16 Dec: the flags of the checks that only real (not flipped) events get
PIXEL_FLAGS = {CENTROID_FLAG, SOURCE_FLAG, DIPPER_FLAG, BACKGROUND_FLAG}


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
    if row.get("cen_status", None) in ("weak", "no_data"):
        out.append("centroid_unmeasured")
    if pd.notna(row.get("cen_other_spot_pix", float("nan"))):
        out.append("centroid_other_source")
    if row.get("sky_status", None) == "uneven":
        out.append("uneven_sky")
    if row.get("src_status", None) == "target_or_other":
        out.append("source_ambiguous")
    if _true(row, "src_eb_possible"):
        out.append("gaia_eb_possible")
    if row.get("vsx_own_kind", None) == "young":
        out.append("vsx_young")
    if pd.notna(row.get("vsx_eb_near_arcsec", float("nan"))):
        out.append("vsx_eb_nearby")
    return out


def add_source(events: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    """events + the src_* columns of `source` (source_star table: one row per group of dips, `t_starts` = the start
    times it covers, ';'-joined), and the flag `source_other_star`. Call add_tiers afterwards."""
    cols = [c for c in source.columns if c.startswith("src_")]
    out = events.drop(columns=[c for c in cols if c in events.columns]).copy()
    by_dip = {(int(r["tic"]), round(float(t), 3)): r for r in source.to_dict("records")
              for t in str(r["t_starts"]).split(";")}
    got = [by_dip.get((int(tic), round(float(t), 3)), {}) for tic, t in zip(out["tic"], out["t_start"])]
    for c in cols:
        out[c] = [g.get(c) for g in got]
    bad = out["src_status"] == "other"
    flags = out["flags"].fillna("") if "flags" in out else pd.Series("", index=out.index)
    out["flags"] = [f"{f};{SOURCE_FLAG}".strip(";") if b and SOURCE_FLAG not in f.split(";") else f
                    for f, b in zip(flags, bad)]
    if "passed" in out:
        out["passed"] = out["passed"].astype(bool) & ~bad
    return out


def add_vsx(events: pd.DataFrame, stars: pd.DataFrame) -> pd.DataFrame:
    """AI-assisted (Claude), 16 Dec: events + the VSX columns of vsx.star_verdicts (by tic) and the flag `vsx_eclipsing`
    on every event of a star that VSX lists as an eclipsing binary. Call add_tiers afterwards."""
    s = stars.drop_duplicates("tic").set_index("tic")
    out = events.drop(columns=[c for c in s.columns if c in events.columns]).join(s, on="tic")
    bad = out["vsx_own_kind"] == "eclipsing"
    flags = out["flags"].fillna("") if "flags" in out else pd.Series("", index=out.index)
    out["flags"] = [f"{f};{VSX_FLAG}".strip(";") if b and VSX_FLAG not in f.split(";") else f for f, b in zip(flags, bad)]
    if "passed" in out:
        out["passed"] = out["passed"].astype(bool) & ~bad
    return out


def add_dipper(events: pd.DataFrame, stars: pd.DataFrame) -> pd.DataFrame:
    """AI-assisted (Claude), 15 Dec: events + dip_n_sectors (sectors judged), dip_n_dipper (sectors that look like a
    dipper) and dip_max_amp (worst fading) from scripts/25_dipper_check.py, and the flag `dipper_star` on every event of a star with at least
    one such sector. Stars that were not looked at stay empty. Call add_tiers afterwards."""
    names = dict(n_sectors="dip_n_sectors", n_dipper="dip_n_dipper", max_amp="dip_max_amp")
    s = stars.drop_duplicates("tic").set_index("tic")[list(names)].rename(columns=names)
    out = events.drop(columns=[c for c in s.columns if c in events.columns]).join(s, on="tic")
    bad = out["dip_n_dipper"].fillna(0) > 0
    flags = out["flags"].fillna("") if "flags" in out else pd.Series("", index=out.index)
    out["flags"] = [f"{f};{DIPPER_FLAG}".strip(";") if b and DIPPER_FLAG not in f.split(";") else f
                    for f, b in zip(flags, bad)]
    if "passed" in out:
        out["passed"] = out["passed"].astype(bool) & ~bad
    return out


def add_centroid(events: pd.DataFrame, centroid: pd.DataFrame) -> pd.DataFrame:
    """events + the cen_* columns of `centroid` (same index; rows that were not tested stay empty), and the flag
    `centroid_off_target` appended to `flags` where the verdict is off_target. Call add_tiers afterwards."""
    cols = [c for c in centroid.columns if c.startswith("cen_")]
    out = events.drop(columns=[c for c in cols if c in events.columns]).join(centroid[cols])
    off = out["cen_status"] == "off_target"
    flags = out["flags"].fillna("") if "flags" in out else pd.Series("", index=out.index)
    out["flags"] = [f"{f};{CENTROID_FLAG}".strip(";") if o and CENTROID_FLAG not in f.split(";") else f
                    for f, o in zip(flags, off)]
    if "passed" in out:
        out["passed"] = out["passed"].astype(bool) & ~off
    return out


def add_background(events: pd.DataFrame, background: pd.DataFrame) -> pd.DataFrame:
    """AI-assisted (Claude), 16 Dec: events + the bkg_* and sky_* columns of `background` (same index; rows that were not tested stay
    empty), and the flag `background_jump` where the sky, not the star, made the dip. Call add_tiers afterwards."""
    cols = [c for c in background.columns if c.startswith(("bkg_", "sky_"))]
    out = events.drop(columns=[c for c in cols if c in events.columns]).join(background[cols])
    bad = out["bkg_status"] == "background"
    flags = out["flags"].fillna("") if "flags" in out else pd.Series("", index=out.index)
    out["flags"] = [f"{f};{BACKGROUND_FLAG}".strip(";") if b and BACKGROUND_FLAG not in f.split(";") else f
                    for f, b in zip(flags, bad)]
    if "passed" in out:
        out["passed"] = out["passed"].astype(bool) & ~bad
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
