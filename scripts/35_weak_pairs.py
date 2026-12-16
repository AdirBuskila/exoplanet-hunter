# AI-assisted (Claude): pairs of matching dips below the score cut, real against flipped light curves. Daily task, 16 Dec 2026.
"""Usage (one --search per finished search; dips of different searches can pair up):
    python scripts/35_weak_pairs.py --search results/candidates/search_2026-12-15 data/processed/lc data/catalogs/mdwarf_targets.csv
        [--search <folder> <light curves> <star list>] --cut 0.96 --out <PRIVATE csv> --md results/weak_pairs_<date>.md

For the real and the flipped run: events with score >= 0.7 on clean stars (no known object, no eclipsing binary, no deep dip),
pairs that match (src/transit_hunter/pairs.py), then the light-curve checks (script 11) and the spacecraft-burst check on both dips.
The rule, fixed beforehand: the pairs are worth a closer look only if the real stars that pass are at least twice as many as the flipped ones.
"""
import argparse
import importlib.util
from pathlib import Path

import pandas as pd

from transit_hunter.bursts import add_burst_flag
from transit_hunter.config import PipelineConfig
from transit_hunter.pairs import DEPTH_RATIO, DUR_FRAC, MIN_SCORE, matching_pairs, passing_pairs, star_counts
from transit_hunter.search import star_flags
from transit_hunter.targets import load_targets


def _script(name):
    p = Path(__file__).resolve().parent / name
    spec = importlib.util.spec_from_file_location(p.stem, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clean_stars(target_files) -> set:
    """Stars with no flag in any of the star lists."""
    f = star_flags(pd.concat([load_targets(t) for t in target_files], ignore_index=True))
    return set(f.index[~f.any(axis=1)])


def worth_a_look(real: int, flipped: int) -> bool:
    return real > 0 and real >= 2 * flipped


def one_side(searches, clean, flipped: bool, min_score: float, vet) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(all matching pairs, the pairs whose two dips pass the checks), with both dips' numbers."""
    name, parts = "inverted_events.csv" if flipped else "events.csv", []
    for k, (folder, lc_dir, _) in enumerate(searches):
        ev = pd.read_csv(Path(folder) / name, low_memory=False)
        parts.append(ev[(ev["score"] >= min_score) & ev["tic"].isin(clean)].assign(search=k))
    events = pd.concat(parts, ignore_index=True)
    pairs = matching_pairs(events)
    need = events.loc[sorted(set(pairs["a"]) | set(pairs["b"]))]
    passed, info = {}, {}
    for k, (folder, lc_dir, targets) in enumerate(searches):
        sub = need[need["search"] == k]
        if sub.empty:
            continue
        out = vet.vet_events(sub, vet.star_table(load_targets(Path(targets))), PipelineConfig(max_nan_frac=0.25), Path(lc_dir),
                             duo=False, flipped=flipped)
        out = add_burst_flag(out, pd.read_csv(Path(folder) / name, low_memory=False))
        passed.update(zip(sub.index, out["passed"]))
        info.update(zip(sub.index, out["flags"].fillna("")))
    for side in "ab":
        for c in ("sector", "t_mid", "duration_h", "depth", "score"):
            pairs[f"{c}_{side}"] = events.loc[pairs[side], c].to_numpy()
        pairs[f"flags_{side}"] = [info[i] for i in pairs[side]]
    pairs["max_score"] = pairs[["score_a", "score_b"]].max(axis=1)
    return pairs, passing_pairs(pairs, pd.Series(passed, dtype=bool))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", nargs=3, action="append", required=True, metavar=("FOLDER", "LC_DIR", "TARGETS"))
    ap.add_argument("--min-score", type=float, default=MIN_SCORE)
    ap.add_argument("--cut", type=float, default=0.96)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--md", type=Path, required=True)
    a = ap.parse_args(argv)
    clean, vet = clean_stars([Path(s[2]) for s in a.search]), _script("11_vet_events.py")
    rows, n = [], {}
    for name, flipped in (("real", False), ("flipped", True)):
        pairs, ok = one_side(a.search, clean, flipped, a.min_score, vet)
        m, p = star_counts(pairs, a.cut), star_counts(ok, a.cut)
        n[name] = p["new"]
        rows.append(f"| {name} | {m['stars']} | {p['stars']} | {p['new']} |")
        ok.to_csv(a.out.with_name(a.out.stem + ("_flipped" if flipped else "") + a.out.suffix), index=False)
    verdict = ("worth a closer look" if worth_a_look(n["real"], n["flipped"]) else
               "NOT worth it: noise alone makes about as many")
    text = f"""# Two weaker dips that match - {a.out.stem}

AI-assisted (Claude), daily task. Script: `scripts/35_weak_pairs.py`. Counts only; star numbers stay private.

A planet that crossed twice leaves two matching dips. Do such pairs help below the score cut of {a.cut:g}? Searches used: {len(a.search)}.
Both dips: score >= {a.min_score:g}, depths within a factor {DEPTH_RATIO:g}, lengths within {DUR_FRAC:.0%}; clean stars only ({len(clean):,}).

| light curves | stars with a matching pair | both dips pass the checks | of these, no dip above the cut |
|---|---|---|---|
""" + "\n".join(rows) + f"""

Flipped light curves hold no planets, so their row is what noise makes. Rule fixed beforehand: worth a look if the real stars in the last column
are at least twice the flipped ones. Verdict: **{verdict}** ({n['real']} against {n['flipped']}).
"""
    a.md.write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
