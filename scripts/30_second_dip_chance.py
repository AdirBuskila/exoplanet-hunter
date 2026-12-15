# AI-assisted (Claude): the measured chance that a dip gets a matching partner in another sector. Daily task, 15 Dec 2026.
"""Usage:
    python scripts/30_second_dip_chance.py --events <candidates.csv> --tic <star> --stars 200 --out-dir <PRIVATE folder>
                                           --date <YYYY-MM-DD>

The candidate: its dip (duration, box depth, box scatter) and the matching dips in all its other sectors.
The control: random clean M dwarfs of the same brightness (+- 0.75 mag) and no known planet, binary or deep dip. Each gets an
imaginary first dip in one of its 2-minute sectors, with the candidate's duration and the same strength (depth / box scatter);
all its other sectors (2-minute and full-frame) are searched with the same rule (src/transit_hunter/second_dip.py).
Any match there is chance (or, rarely, an unknown planet, which makes the result careful). Also done upside down.
Writes second_dip_control.csv, second_dip_candidate.csv (private) and results/second_dip_chance_<date>.md (counts only).
"""
import argparse
import importlib.util
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.config import LC_DIR, RESULTS_DIR, PipelineConfig
from transit_hunter.dataset import load_binned
from transit_hunter.search import invert
from transit_hunter.second_dip import box_scatter, chance_by_star, chance_in, matching_dips
from transit_hunter.targets import load_targets

CFG = PipelineConfig(max_nan_frac=0.25)
FLAGS = ["is_toi", "is_ctoi", "is_known_planet", "is_eb", "has_deep_dip"]


def _other_sectors():
    p = Path(__file__).resolve().parent / "23_other_sectors.py"
    spec = importlib.util.spec_from_file_location(p.stem, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def star_light_curves(tic: int, ffi) -> dict:
    """{(sector, source): (time, flux)}: our 2-minute light curves and the full-frame ones of the other sectors."""
    lcs = {(int(p.name.split("_S")[1][:3]), "2min"): load_binned(p, CFG) for p in sorted(LC_DIR.glob(f"TIC{tic}_S*_SPOC.npz"))}
    for s, (src, p) in ffi.ffi_light_curves(tic, {s for s, _ in lcs}).items():
        with np.load(p) as z:
            lcs[(s, src)] = ffi.to_grid(z["time"], z["flux"], float(z["exp_d"]))
    return lcs


def sector_rows(tic: int, lcs: dict, ref, dur_d: float, strength: float, min_sigma: float) -> list[dict]:
    """One row per other sector and direction (dips / upside down): number of matches and the strongest one."""
    s_ref = box_scatter(*lcs[ref], dur_d)
    rows = []
    for key, (t, f) in lcs.items():
        if key == ref or not np.isfinite(f).any():
            continue
        for side, g in (("dips", f), ("flipped", invert(f))):
            m = matching_dips(t, g, dur_d, strength * s_ref, s_ref, min_sigma=min_sigma)
            rows.append(dict(tic=tic, sector=key[0], source=key[1], side=side, n_match=len(m),
                             best_sigma=m[0]["sigma"] if m else np.nan, t_mid=m[0]["t_mid"] if m else np.nan,
                             depth=m[0]["depth"] if m else np.nan))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--tic", type=int, required=True)
    ap.add_argument("--stars", type=int, default=200)
    ap.add_argument("--min-sigma", type=float, default=5.0)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--date", required=True)
    a = ap.parse_args(argv)
    ffi = _other_sectors()
    ev = pd.read_csv(a.events)
    e = ev[(ev["tic"] == a.tic) & (ev["tier"] == "candidate")].sort_values("score", ascending=False).iloc[0]
    dur = e["duration_h"] / 24
    lcs = star_light_curves(a.tic, ffi)
    ref = (int(e["sector"]), "2min")
    s_ref = box_scatter(*lcs[ref], dur)
    strength = float(e["depth"] / s_ref)
    cand = pd.DataFrame(sector_rows(a.tic, lcs, ref, dur, strength, a.min_sigma))
    print(f"first dip: {e['depth']:.5f} = {strength:.1f} box sigma\n{cand.to_string()}", flush=True)

    tg = load_targets()
    tmag = float(tg.loc[tg["tic"] == a.tic, "tmag"].iloc[0])
    pool = tg[((tg["tmag"] - tmag).abs() < 0.75) & ~tg[FLAGS].any(axis=1) & (tg["tic"] != a.tic)]
    tics = np.random.default_rng(0).permutation(np.sort(pool["tic"].unique()))[:a.stars]

    def one(tic):
        try:
            d = star_light_curves(int(tic), ffi)
            own = [k for k in d if k[1] == "2min" and np.isfinite(d[k][1]).any()]
            k = own[int(np.random.default_rng(int(tic)).integers(len(own)))]
            return sector_rows(int(tic), d, k, dur, strength, a.min_sigma)
        except Exception as err:
            print(f"TIC {tic}: {type(err).__name__}: {str(err)[:80]}", flush=True)
            return None
    # ffi_light_curves writes one temporary file per star, so stars can run side by side
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, tics))
    ctrl = pd.DataFrame([r for x in res if x for r in x])
    a.out_dir.mkdir(parents=True, exist_ok=True)
    ctrl.to_csv(a.out_dir / "second_dip_control.csv", index=False)
    cand.to_csv(a.out_dir / "second_dip_candidate.csv", index=False)

    n_other = int((cand["side"] == "dips").sum())
    best = float(cand.loc[cand["side"] == "dips", "best_sigma"].max())
    lines = [f"# How often does noise give a dip a matching partner in another sector? ({a.date})", "",
             "AI-assisted (Claude), written by `scripts/30_second_dip_chance.py`. Rule for \"matching\": `src/transit_hunter/second_dip.py`",
             f"(same length, box dip >= {a.min_sigma:g} sigma, same depth within 2 errors, not next to a gap).", "",
             f"Control: {sum(x is not None for x in res)} of {a.stars} random clean M dwarfs of similar brightness could be read "
             f"({sum(bool(x) for x in res)} have other sectors); each got an imaginary first dip of the candidate's length and strength.", "",
             f"| Control | Other sectors | Sectors with a match | Stars with a match | Chance in {n_other} sectors | "
             f"Chance, match >= {best:.1f} sigma |", "|---|---|---|---|---|---|"]
    for side, name in (("dips", "as observed"), ("flipped", "upside down")):
        c = ctrl[ctrl["side"] == side]
        m, strong = c["n_match"] > 0, c["best_sigma"] >= best
        lines.append(f"| {name} | {len(c)} | {int(m.sum())} ({m.mean():.1%}) | {c.loc[m, 'tic'].nunique()} of {c['tic'].nunique()} | "
                     f"{chance_in(int(m.sum()), len(c), n_other):.1%} | {chance_in(int(strong.sum()), len(c), n_other):.1%} |")
    obs = ctrl[ctrl["side"] == "dips"]
    (n_s, any_m), (_, any_strong) = chance_by_star(obs, n_other), chance_by_star(obs, n_other, best)
    lines += ["", f"Counted per star (as observed; {n_s} stars with at least {n_other} other sectors, {n_other} drawn at random): {any_m:.0%} of "
              f"stars have a match, {any_strong:.0%} one of at least {best:.1f} sigma. Lower than the table, because matches pile up on "
              "a few restless stars."]
    n_c = int((cand.loc[cand["side"] == "dips", "n_match"] > 0).sum())
    lines += ["", f"The candidate: a match in {n_c} of its {n_other} other sectors, strongest {best:.1f} sigma."]
    out = RESULTS_DIR / f"second_dip_chance_{a.date}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
