# AI-assisted (Claude): one command from search events to the vetted candidate table, 14 Dec 2026.
"""Usage:
    python scripts/15_candidate_table.py --events results/candidates/search_<date>/events.csv --min-score 0.9
        [--date <YYYY-MM-DD>] [--max-nan-frac 0.25]
        -> <same folder>/vetted.csv        (PRIVATE: every event above the cut with all check columns)
           <same folder>/candidates.csv    (PRIVATE: the same rows + tier and cautions, candidates first)
           <same folder>/candidate_stars.csv (PRIVATE: one row per star)
           <same folder>/vetted_flipped.csv (PRIVATE: the flipped-run events above the cut, vetted)
           results/candidates_<search folder>_<date>.md (committed: counts only, no star names)

It runs, on the events with score >= --min-score:
  1. the light-curve checks        (scripts/11_vet_events.py, src/transit_hunter/vetting.py), and since 15 Dec
     "do many stars of the sector dip at this moment?" (src/transit_hunter/bursts.py; flag many_stars_at_once)
  2. the nearby-star (blend) check (scripts/13_neighbour_check.py, src/transit_hunter/neighbours.py; MAST, cached)
  3. the ExoFOP TOI + CTOI match   (scripts/14_exofop_crossmatch.py, src/transit_hunter/exofop.py; downloaded
                                    once per --date)
and gives each event a tier (src/transit_hunter/candidates.py). With --centroid, the events that pass all of
that also get the centroid test on pixel data (scripts/17_centroid_check.py, src/transit_hunter/centroid.py): a
dip whose missing light sits on another star fails; one too faint to locate gets a caution.

Noise after vetting: the search also ran on every light curve flipped upside down (no real transits there, the
same noise). Their events above the cut go through the same light-curve checks, on the flipped light curve. The
ones that pass are what pure noise leaves in a candidate list; compare per group of stars (clean = no known
object and no deep dip) with the number of real candidates.
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.bursts import add_burst_flag
from transit_hunter.candidates import (CANDIDATE_TIERS, CAUTIONS, PIXEL_FLAGS, add_background, add_centroid, add_dipper,
                                        add_source, add_tiers, add_vsx, star_table, summary)
from transit_hunter.config import LC_DIR, RESULTS_DIR, PipelineConfig
from transit_hunter.exofop import add_nearby_flag, crossmatch, fetch_tables, load_ephemerides
from transit_hunter.neighbours import fetch_neighbours
from transit_hunter.targets import TARGETS_CSV, load_targets
from transit_hunter.vsx import lookup, star_verdicts

HERE = Path(__file__).resolve().parent
STRONG_SNR = 15.0   # the deep-dip screen's limit (targets.DEEP_DIP_SNR), applied to bumps too


def _script(name: str):
    spec = importlib.util.spec_from_file_location(Path(name).stem, HERE / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _md(df: pd.DataFrame) -> list[str]:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    return lines + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]


def _only_pixel_flags(flags) -> bool:
    """True when the event failed only checks that the flipped events never get (AI-assisted (Claude), 16 Dec: also when it
    failed two of them; before, such an event was left out of the comparison with the flipped ones)."""
    return isinstance(flags, str) and flags != "" and set(flags.split(";")) <= PIXEL_FLAGS


def noise_table(table: pd.DataFrame, flipped: pd.DataFrame) -> pd.DataFrame:
    """Per star group: real events, real candidates, flipped events and flipped events that pass the checks."""
    rows = []
    groups = ["clean", "all15", "all"]
    if "bump_snr" in table and "bump_snr" in flipped:   # --symmetry: clean light curves with no strong bump either
        groups.insert(1, "clean, no strong bump")
    for g in groups:
        r = table if g == "all" else table[table["group"] == g.split(",")[0]]
        f = flipped if g == "all" else flipped[flipped["group"] == g.split(",")[0]]
        if "," in g:
            r, f = r[r["bump_snr"] < STRONG_SNR], f[f["bump_snr"] < STRONG_SNR]
        n_pass = int(f["passed"].sum())
        n_cand = int(r["tier"].isin(CANDIDATE_TIERS).sum())
        # AI-assisted (Claude), 15 Dec: flipped events get no pixel test, so compare them with the real events BEFORE it
        n_before = n_cand + int(((r["tier"] == "failed_vetting") & r["flags"].map(_only_pixel_flags)).sum())
        rows.append({"stars": g, "real events": len(r), "real passing before the pixel test": n_before,
                     "real candidates": n_cand, "flipped events": len(f),
                     "flipped passing the checks": n_pass,
                     "pass rate": f"{n_pass / len(f):.1%}" if len(f) else "-",
                     "noise / real": f"{n_pass / n_before:.2f}" if n_before else "-"})
    return pd.DataFrame(rows)


def report(table: pd.DataFrame, date: str, min_score: float, search: str, n_lc: int | None = None,
           n_flipped: int | None = None, flipped: pd.DataFrame | None = None) -> str:
    """Counts only: this file is committed to the public repo, so no star numbers and no per-event rows."""
    lines = [f"# Candidate table of {search} - {date}", "",
             "AI-assisted (Claude), daily task. Script: `scripts/15_candidate_table.py`; tiers in",
             "`src/transit_hunter/candidates.py`. The per-event table is private (git-ignored).", "",
             f"Events with score >= {min_score:g}: {len(table)} on {table['tic'].nunique()} stars.", ""]
    lines += _md(summary(table))
    lines += ["", "Tiers are tested top to bottom and the first that applies wins. 'candidate' means the dip passed",
              "the automatic checks, NOT that it is a planet: a look by eye and follow-up come next.", ""]
    if "cen_status" in table:
        n = table["cen_status"].value_counts()
        lines += ["Centroid test (pixel data; run on the events that passed every other check): "
                  + ", ".join(f"{k.replace('_', ' ')} {int(v)}" for k, v in n.items()) + ".", ""]
    if "bkg_status" in table:
        n = table["bkg_status"].value_counts()
        lines += ["Background test (`background.py`; same events; 'background' = a passing asteroid or another jump of the sky "
                  "made the dip): " + ", ".join(f"{k.replace('_', ' ')} {int(v)}" for k, v in n.items()) + ".", ""]
    if "src_status" in table:
        n = table["src_status"].value_counts()
        lines += ["Which Gaia star fits the missing light (`source_star.py`; events that passed the centroid test): "
                  + ", ".join(f"{k.replace('_', ' ')} {int(v)}" for k, v in n.items()) + ".", ""]
    failed = table[table["tier"] == "failed_vetting"]
    if len(failed):
        counts = failed["flags"].fillna("not_vetted").str.split(";").explode().value_counts()
        lines += ["Why events failed (an event can have several flags):", ""]
        lines += _md(pd.DataFrame({"flag": counts.index, "events": counts.to_numpy()})) + [""]
    cand = table[table["tier"].isin(CANDIDATE_TIERS)]
    if len(cand):
        c = cand["cautions"].fillna("")
        rows = [dict(caution=k, events=int(c.str.split(";").apply(lambda x, k=k: k in x).sum())) for k in CAUTIONS]
        rows.append(dict(caution="(none)", events=int((c == "").sum())))
        lines += [f"Cautions on the {len(cand)} candidate events (information, not a rejection):", ""]
        lines += _md(pd.DataFrame(rows)) + [""]
        if "duo" in cand:
            lines += [f"Candidate events that are part of a pair on the same star ('duo'): "
                      f"{int(cand['duo'].astype(bool).sum())}; single: {int((~cand['duo'].astype(bool)).sum())}.", ""]
        if "local_snr" in cand:
            q = cand["local_snr"].quantile([0.1, 0.5, 0.9])
            lines += [f"Local SNR of the candidate events: median {q[0.5]:.1f} (10%-90%: {q[0.1]:.1f}-{q[0.9]:.1f}).", ""]
    if n_lc and n_flipped is not None:
        lines += [f"Noise yardstick: the flipped (upside-down) light curves give {n_flipped} events at this cut = "
                  f"{n_flipped / n_lc:.3f} per light curve ({n_lc} light curves), BEFORE any vetting. The candidate "
                  f"events are {len(cand) / n_lc:.3f} per light curve after vetting.", ""]
    if flipped is not None and len(flipped) and "group" in table and "group" in flipped:
        lines += ["## Noise after vetting", "",
                  "The flipped events went through the same light-curve checks (on the flipped light curve). They",
                  "cannot be planets, so the ones that pass show how much noise the checks let through. 'clean' =",
                  "stars with no known object and no deep dip; 'all15' = the other stars.", ""]
        if "bump_snr" in table and "bump_snr" in flipped:
            lines += ["'clean, no strong bump' = clean light curves whose strongest upward bump is also below box SNR",
                      f"{STRONG_SNR:g} (`scripts/16_dip_bump_symmetry.py`). Clean stars were picked for having no strong DIP,",
                      "so only this row compares like with like: flipped, a strong bump is a strong dip that the real",
                      "clean light curves cannot contain.", ""]
        lines += _md(noise_table(table, flipped))
        lines += ["", "'noise / real' compares both before the pixel test (the flipped events have no pixel test). Near or above 1:",
                  "the events of that group that pass are no more numerous",
                  "than what noise alone gives at this cut: the group as a whole is not a detection, and single",
                  "events need more evidence (a stricter cut, the centroid test, a second transit).", ""]
        counts = flipped.loc[~flipped["passed"], "flags"].fillna("").str.split(";").explode().value_counts()
        lines += ["Flags on the flipped events that failed:", ""]
        lines += _md(pd.DataFrame({"flag": counts.index, "events": counts.to_numpy()})) + [""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--min-score", type=float, default=0.9)
    ap.add_argument("--date", default=pd.Timestamp.now().strftime("%Y-%m-%d"))
    ap.add_argument("--lc-dir", type=Path, default=LC_DIR)
    ap.add_argument("--targets", type=Path, default=TARGETS_CSV, help="star list; data/catalogs_s109/mdwarf_targets.csv "
                    "for a sector of its own (16 Dec)")
    ap.add_argument("--max-nan-frac", type=float, default=0.25)   # the cross-fit models' search setting
    ap.add_argument("--no-flipped", action="store_true", help="skip vetting the flipped-run events")
    ap.add_argument("--centroid", action="store_true", help="run the centroid test (pixel data, ~45 MB download "
                    "per star and sector) on the events that pass every other check")
    ap.add_argument("--centroid-min-snr", type=float, default=5.0)
    ap.add_argument("--symmetry", type=Path, help="per-light-curve table of scripts/16_dip_bump_symmetry.py "
                    "(adds the 'clean, no strong bump' row to the noise table)")
    ap.add_argument("--pool", type=Path, help="AI-assisted (Claude), 23 Dec: all events of the whole search, for the test 'many stars at "
                    "once', when --events holds only a few stars (script 61); inverted_events.csv beside it serves the flipped events")
    args = ap.parse_args(argv)
    folder = args.events.parent
    vet, nbs = _script("11_vet_events.py"), _script("13_neighbour_check.py")

    ev = all_ev = pd.read_csv(args.events)
    ev = ev[ev["score"] >= args.min_score].reset_index(drop=True)
    print(f"{len(ev)} events with score >= {args.min_score:g}; light-curve checks ...", flush=True)
    out = vet.vet_events(ev, vet.star_table(load_targets(args.targets)), PipelineConfig(max_nan_frac=args.max_nan_frac),
                         args.lc_dir)
    out = add_burst_flag(out, pd.read_csv(args.pool) if args.pool else all_ev)   # AI-assisted (Claude), 15 Dec: many stars dipping at once = spacecraft
    out.to_csv(folder / "vetted.csv", index=False)

    print("nearby stars ...", flush=True)
    # the depth after the local detrend where it exists (what the checks trust), else the search's own depth
    out["blend_depth"] = np.where(np.isfinite(out["local_depth"]) & (out["local_depth"] > 0), out["local_depth"],
                                  out["depth"])
    near = fetch_neighbours(out["tic"].unique(), nbs.CACHE)
    out = nbs.add_settings(out, near, "blend_depth")

    print("ExoFOP ...", flush=True)
    toi_path, ctoi_path = fetch_tables(args.date)
    tables = [load_ephemerides(toi_path, "toi"), load_ephemerides(ctoi_path, "ctoi")]
    out = crossmatch(out, *tables)
    out = add_nearby_flag(out, near, tables)   # AI-assisted (Claude), 15 Dec: a known planet next door (blend)

    print("known variable stars (VSX) ...", flush=True)   # AI-assisted (Claude), 16 Dec
    out = add_vsx(out, star_verdicts(lookup(out["tic"].unique(), _script("32_vsx_check.py").CACHE)))

    table = add_tiers(out)
    if args.centroid and table["tier"].isin(CANDIDATE_TIERS).any():   # AI-assisted (Claude), 14 Dec: pixel test on what passed the rest
        cen = _script("17_centroid_check.py")
        tiers = add_tiers(out.assign(_row=out.index))
        rows = tiers.loc[tiers["tier"].isin(CANDIDATE_TIERS), "_row"].to_numpy()
        print(f"centroid test on {len(rows)} candidate events (pixel files from MAST) ...", flush=True)
        sub = out.loc[rows]
        res = cen.centroid_table(sub, cen.fetch_tpfs(zip(sub["tic"], sub["sector"])), args.centroid_min_snr)
        out = add_centroid(out, res)
        # AI-assisted (Claude), 16 Dec: did the sky background jump (an asteroid in the stamp) instead of the star dimming?
        out = add_background(out, _script("36_background_check.py").background_table(sub))
        table = add_tiers(out)
        # AI-assisted (Claude), 15 Dec: name the Gaia stars that fit the place of the missing light
        src = _script("22_source_star.py")
        tmag = load_targets(args.targets).drop_duplicates("tic").set_index("tic")["tmag"].to_dict()
        found, lists = src.run(table[table["tier"].isin(CANDIDATE_TIERS)], tmag)
        if len(found):
            (folder / "source").mkdir(exist_ok=True)
            found.to_csv(folder / "source" / "source_stars.csv", index=False)
            lists.to_csv(folder / "source" / "source_lists.csv", index=False)
            out = add_source(out, found)
            table = add_tiers(out)
        # AI-assisted (Claude), 15 Dec: does the star fade irregularly in other sectors (a dusty young star)?
        dip = _script("25_dipper_check.py")
        tics = table.loc[table["tier"].isin(CANDIDATE_TIERS), "tic"].unique()
        if len(tics):
            sectors = dip.run(tics)
            (folder / "dipper").mkdir(exist_ok=True)
            sectors.to_csv(folder / "dipper" / "dipper_sectors.csv", index=False)
            table = add_tiers(add_dipper(out, dip.star_summary(sectors)))
    table.to_csv(folder / "candidates.csv", index=False)
    star_table(table).to_csv(folder / "candidate_stars.csv", index=False)
    n_lc = n_flip = flipped = None
    if (folder / "inverted_events.csv").exists():
        inv = all_inv = pd.read_csv(folder / "inverted_events.csv")
        if args.pool:
            all_inv = pd.read_csv(args.pool.with_name("inverted_events.csv"))
        inv = inv[inv["score"] >= args.min_score].reset_index(drop=True)
        n_flip = len(inv)
        if not args.no_flipped:
            print(f"light-curve checks on {n_flip} flipped events ...", flush=True)
            flipped = vet.vet_events(inv, vet.star_table(load_targets(args.targets)),
                                     PipelineConfig(max_nan_frac=args.max_nan_frac), args.lc_dir, flipped=True)
            if "t_mid" in flipped:
                flipped = add_burst_flag(flipped, all_inv)   # 15 Dec: against the flipped run's own events
            flipped.to_csv(folder / "vetted_flipped.csv", index=False)
            if args.symmetry:
                sym = pd.read_csv(args.symmetry)[["tic", "sector", "dip_snr", "bump_snr"]]
                sym = sym.rename(columns={"dip_snr": "lc_dip_snr"})
                table, flipped = table.merge(sym, on=["tic", "sector"], how="left"), flipped.merge(
                    sym, on=["tic", "sector"], how="left")
                table.to_csv(folder / "candidates.csv", index=False)
        n_lc = int(pd.read_csv(args.events)["lc_id"].nunique()) if "lc_id" in ev else None
        if (folder / "stars.csv").exists():   # every searched light curve, also those with no event
            s = pd.read_csv(folder / "stars.csv")
            n_lc = int(s["sectors"].astype(str).str.split(r"[;, ]+").str.len().sum())
    md = RESULTS_DIR / f"candidates_{folder.name}_{args.date}.md"
    md.write_text(report(table, args.date, args.min_score, folder.name, n_lc, n_flip, flipped), encoding="utf-8")
    print(md.read_text(encoding="utf-8"))
    print(f"private tables in {folder}: vetted.csv, candidates.csv, candidate_stars.csv")


if __name__ == "__main__":
    main()
