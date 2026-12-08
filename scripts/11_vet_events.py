# AI-assisted (Claude): run the first vetting checks (src/transit_hunter/vetting.py) on search events, and
# measure on real light curves how often those checks wrongly reject a real planet (8 Dec 2026).
"""Usage:
    python scripts/11_vet_events.py --events results/candidates/search_<date>/events.csv [--min-score 0.5]
        -> results/candidates/search_<date>/vetted.csv (PRIVATE: candidate TIC numbers, git-ignored)
    python scripts/11_vet_events.py --injection-test 500 --date <YYYY-MM-DD>
        -> results/vetting_injection_<date>.md (committed: aggregate numbers only)

Injection test: fake planets (batman, the star's own TIC radius and density, the same ranges as training)
are put into real CLEAN light curves (no known object, no deep dip), at a random searched time. Each one is
vetted with its true start and end, as if the search had found it exactly. Every flag raised on these is a
real planet that the checks would have thrown away, so the flag rates are the price of each check.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.config import LC_DIR, RESULTS_DIR, PipelineConfig
from transit_hunter.dataset import load_binned, tic_of
from transit_hunter.download import lc_path
from transit_hunter.inject import star_density
from transit_hunter.search import inject_full, window_starts
from transit_hunter.targets import clean_paths, load_targets
from transit_hunter.vetting import VetThresholds, duo_depth_flags, flags_for, vet_event

SNR_BINS = (7, 10, 15, 25, 50, np.inf)
FLAGS = ("vanishes_local_detrend", "too_big_for_planet", "too_long_for_star", "v_shaped", "flux_step",
         "asymmetric", "not_vettable")


def star_table(targets: pd.DataFrame) -> pd.DataFrame:
    return targets.groupby("tic")[["radius", "mass"]].first()


def vet_events(events: pd.DataFrame, stars: pd.DataFrame, cfg: PipelineConfig, lc_dir: Path = LC_DIR,
               th: VetThresholds = VetThresholds()) -> pd.DataFrame:
    """Vet every event (needs tic, sector, t_start, t_end). Adds the vetting numbers, `flags` (';'-joined),
    `duo_depth_sigma` and `passed` (no flag at all)."""
    rows, cache = [], {}
    for e in events.itertuples():
        key = (int(e.tic), int(e.sector))
        if key not in cache:
            p = lc_path(*key, out_dir=lc_dir)
            cache.clear()
            cache[key] = load_binned(p, cfg) if p.exists() else None
        r_star = m_star = np.nan
        if int(e.tic) in stars.index:
            r_star, m_star = stars.loc[int(e.tic), ["radius", "mass"]]
        if cache[key] is None:
            row = dict(vet_error="light curve file missing")
        else:
            row = vet_event(*cache[key], e.t_start, e.t_end, r_star, m_star)
        rows.append(row)
    out = pd.concat([events.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    for c in ("local_depth", "local_depth_err", "local_snr"):
        if c not in out:
            out[c] = np.nan
    # duo depths: only between events that are still real dips after the local detrend (a noise event of the
    # same star must not make a real one look inconsistent)
    real = out["local_snr"].to_numpy(float) >= th.min_local_snr
    out["duo_depth_sigma"] = np.nan
    if real.any():
        out.loc[real, "duo_depth_sigma"] = duo_depth_flags(out[real])
    flags = []
    for r, s in zip(rows, out["duo_depth_sigma"]):
        f = flags_for({**dict(local_depth=np.nan, local_snr=np.nan, fit_depth=np.nan, fit_ok=False,
                              radius_earth=np.nan, min_period_d=np.nan, fit_shape=np.nan, step=np.nan,
                              step_sigma=np.nan, asym=np.nan, asym_sigma=np.nan), **r}, th)
        if np.isfinite(s) and s > th.depth_mismatch_sigma:
            f.append("depth_mismatch")
        flags.append(";".join(f))
    out["flags"] = flags
    out["passed"] = out["flags"] == ""
    return out


def injection_test(n: int, seed: int, cfg: PipelineConfig, lc_dir: Path = LC_DIR, min_snr: float = 7.0):
    """Inject one fake planet into each of n random clean light curves and vet it. Returns a DataFrame."""
    targets = load_targets()
    stars = star_table(targets)
    paths = clean_paths(sorted(Path(lc_dir).glob("TIC*_S*_SPOC.npz")), targets)
    rng = np.random.default_rng(seed)
    rows = []
    for k in rng.permutation(len(paths)):
        if len(rows) >= n:
            break
        p = paths[k]
        tic = tic_of(p)
        time, flux = load_binned(p, cfg)
        starts = window_starts(flux, cfg)
        if len(starts) == 0:
            continue
        r_star, m_star = stars.loc[tic, ["radius", "mass"]] if tic in stars.index else (np.nan, np.nan)
        rho = star_density(m_star, r_star)
        star = (float(r_star), rho) if np.isfinite(rho) else None
        try:
            new, info = inject_full(time, flux, starts, star, np.random.default_rng([seed, int(k)]), cfg)
        except ValueError:
            continue
        if info["snr"] < min_snr:   # only "findable" transits: the search would not report the rest
            continue
        t1, t2 = info["t0"] - info["duration"] / 2, info["t0"] + info["duration"] / 2
        if star is None:   # vet with the star the planet was injected around
            r_star, m_star = np.nan, np.nan
        row = vet_event(time, new, t1, t2, r_star, m_star)
        rows.append(dict(tic=tic, file=p.name, snr=info["snr"], rp_earth=info["rp_earth"], b=info["b"],
                         duration_h=info["duration"] * 24, depth=info["depth"], **row,
                         flags=";".join(flags_for(row))))
    return pd.DataFrame(rows)


def injection_report(df: pd.DataFrame, date: str, seed: int) -> str:
    n = len(df)
    lines = [f"# Vetting checks on injected planets - {date}", "",
             "AI-assisted (Claude), daily task. Script: `scripts/11_vet_events.py --injection-test`.", "",
             f"Fake planets put into {n} real clean M-dwarf light curves (one each, seed {seed}; star's own TIC",
             "radius and density; Rp 0.8-12 Earth radii, P 20-400 d, b 0-0.9; only SNR >= 7). Each is vetted with its",
             "true start and end. **Every flag here is a real planet the checks would wrongly reject.**", "",
             f"- Passed every check: **{(df['flags'] == '').mean():.1%}** ({(df['flags'] == '').sum()} of {n})", "",
             "| Flag | Share of planets flagged |", "|---|---|"]
    for f in FLAGS:
        lines.append(f"| `{f}` | {df['flags'].str.contains(f, regex=False).mean():.1%} |")
    lines += ["", "| SNR | n | passed |", "|---|---|---|"]
    for lo, hi in zip(SNR_BINS[:-1], SNR_BINS[1:]):
        b = df[(df["snr"] >= lo) & (df["snr"] < hi)]
        lines.append(f"| {lo:g}-{hi:g} | {len(b)} | {(b['flags'] == '').mean():.1%} |" if len(b) else
                     f"| {lo:g}-{hi:g} | 0 | - |")
    med = df[["local_snr", "radius_earth", "rp_earth", "min_period_d", "fit_shape", "beta"]].median()
    lines += ["", f"Medians: local-detrend SNR {med['local_snr']:.1f}, implied radius {med['radius_earth']:.2f} R_earth "
              f"(true {med['rp_earth']:.2f}), minimum period {med["min_period_d"]:.0f} d, trapezoid shape {med["fit_shape"]:.2f}, red-noise factor beta {med["beta"]:.2f}.",
              "", f"Thresholds: `{VetThresholds()}`.", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=Path)
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--injection-test", type=int, default=0)
    ap.add_argument("--date", default="")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--lc-dir", type=Path, default=LC_DIR)
    ap.add_argument("--max-nan-frac", type=float, default=0.25)   # the cross-fit models' search setting
    args = ap.parse_args(argv)
    cfg = PipelineConfig(max_nan_frac=args.max_nan_frac)
    if args.events:
        ev = pd.read_csv(args.events)
        ev = ev[ev["score"] >= args.min_score] if "score" in ev else ev
        out = vet_events(ev, star_table(load_targets()), cfg, args.lc_dir)
        dest = args.events.with_name("vetted.csv")
        out.to_csv(dest, index=False)
        print(f"{len(out)} events vetted, {int(out['passed'].sum())} passed -> {dest}")
        print(out["flags"].str.split(";").explode().replace("", "(none)").value_counts().to_string())
    if args.injection_test:
        if not args.date:
            sys.exit("--injection-test needs --date")
        df = injection_test(args.injection_test, args.seed, cfg, args.lc_dir)
        priv = RESULTS_DIR / "candidates" / f"vetting_injection_{args.date}.csv"   # TIC numbers: keep private
        priv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(priv, index=False)
        md = RESULTS_DIR / f"vetting_injection_{args.date}.md"
        md.write_text(injection_report(df, args.date, args.seed), encoding="utf-8")
        print(md.read_text(encoding="utf-8"))
    if not (args.events or args.injection_test):
        ap.error("give --events and/or --injection-test")


if __name__ == "__main__":
    main()
