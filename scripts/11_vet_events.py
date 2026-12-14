# AI-assisted (Claude): run the first vetting checks (src/transit_hunter/vetting.py) on search events, and
# measure on real light curves how often those checks wrongly reject a real planet (8 Dec 2026).
"""Usage:
    python scripts/11_vet_events.py --events results/candidates/search_<date>/events.csv [--min-score 0.5]
        -> results/candidates/search_<date>/vetted.csv (PRIVATE: candidate TIC numbers, git-ignored)
    python scripts/11_vet_events.py --injection-test 500 --date <YYYY-MM-DD>
        -> results/vetting_injection_<date>.md (committed: aggregate numbers only)
    python scripts/11_vet_events.py --known-objects --date <YYYY-MM-DD>
        -> results/vetting_known_<date>.md (committed: aggregate numbers only; per-event table private)

Injection test: fake planets (batman, the star's own TIC radius and density, the same ranges as training)
are put into real CLEAN light curves (no known object, no deep dip), at a random searched time. Each one is
vetted with its true start and end, as if the search had found it exactly. Every flag raised on these is a
real planet that the checks would have thrown away, so the flag rates are the price of each check.

Known objects (AI-assisted (Claude), 9 Dec): the same checks on REAL signals in our own light curves.
  planet: confirmed/known planets (ExoFOP TOI disposition CP or KP), every transit predicted by the TOI ephemeris
          -> should pass (a real-data version of the injection test)
  false_positive: TOIs that TFOPWG ruled false positives / false alarms (FP, FA), at their ephemeris times
  eb:     stars in the TESS eclipsing-binary catalogue (Prsa et al. 2022 / Villanova), their deepest box dip per
          light curve if it is at least 7 sigma -> should be flagged (positive control: what each check catches)
  candidate: still-open TOIs (PC, APC), for information only (no ground truth)
TOI ephemerides from 2019-2024 can be off by tens of minutes in sectors 99-108, so each predicted transit is
re-centred on the deepest box of the TOI's duration within +-1 duration of the prediction.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.baseline import box_search, default_durations
from transit_hunter.catalog import load_toi_table
from transit_hunter.config import LC_DIR, RESULTS_DIR, PipelineConfig
from transit_hunter.dataset import load_binned, tic_of
from transit_hunter.download import lc_path
from transit_hunter.inject import star_density
from transit_hunter.preprocess import detrend, normalize
from transit_hunter.search import inject_full, invert, window_starts
from transit_hunter.targets import clean_paths, load_targets
from transit_hunter.vetting import VetThresholds, duo_aliases, duo_depth_flags, flags_for, vet_event

SNR_BINS = (7, 10, 15, 25, 50, np.inf)
FLAGS = ("vanishes_local_detrend", "too_big_for_planet", "too_long_for_star", "v_shaped", "flux_step",
         "asymmetric", "secondary_dip", "duo_no_period", "not_vettable")   # secondary_dip: AI-assisted (Claude), 13 Dec
KNOWN_GROUPS = {"planet": ("CP", "KP"), "false_positive": ("FP", "FA"), "candidate": ("PC", "APC")}


def star_table(targets: pd.DataFrame) -> pd.DataFrame:
    return targets.groupby("tic")[["radius", "mass"]].first()


def vet_events(events: pd.DataFrame, stars: pd.DataFrame, cfg: PipelineConfig, lc_dir: Path = LC_DIR,
               th: VetThresholds = VetThresholds(), duo: bool = True, flipped: bool = False) -> pd.DataFrame:
    """Vet every event (needs tic, sector, t_start, t_end). Adds the vetting numbers, `flags` (';'-joined),
    `duo_depth_sigma` and `passed` (no flag at all). duo=False skips the depth comparison between events of
    the same star (AI-assisted (Claude), 9 Dec: the known-planet control compares transit pairs itself).
    flipped=True (AI-assisted (Claude), 14 Dec): the events come from the search's upside-down run, so every
    light curve is flipped the same way (search.invert, after cleaning) before it is checked. Events of flipped
    light curves contain no real transits: how many of them pass is the noise level AFTER vetting."""
    rows, cache = [], {}
    for e in events.itertuples():
        key = (int(e.tic), int(e.sector))
        if key not in cache:
            p = lc_path(*key, out_dir=lc_dir)
            cache.clear()
            cache[key] = load_binned(p, cfg) if p.exists() else None
            if flipped and cache[key] is not None:
                cache[key] = (cache[key][0], invert(cache[key][1]))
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
    if duo and real.any():
        out.loc[real, "duo_depth_sigma"] = duo_depth_flags(red_noise_errors(out[real]))
    for c in DUO_COLS:   # AI-assisted (Claude), 13 Dec: periods the two dips of a duo still allow
        out[c] = np.nan
    if duo and real.any():
        out.loc[real, list(DUO_COLS)] = duo_alias_table(out[real], cfg, lc_dir, flipped)
    flags = []
    for r, s, nt, na in zip(rows, out["duo_depth_sigma"], out["duo_n_tested"], out["duo_n_allowed"]):
        f = flags_for({**dict(local_depth=np.nan, local_snr=np.nan, fit_depth=np.nan, fit_ok=False,
                              radius_earth=np.nan, min_period_d=np.nan, fit_shape=np.nan, step=np.nan,
                              step_sigma=np.nan, asym=np.nan, asym_sigma=np.nan, sec_snr=np.nan,
                              sec_vs_event_sigma=np.nan), **r}, th)
        if np.isfinite(s) and s > th.depth_mismatch_sigma:
            f.append("depth_mismatch")
        if np.isfinite(nt) and nt > 0 and na == 0:
            f.append("duo_no_period")
        flags.append(";".join(f))
    out["flags"] = flags
    out["passed"] = out["flags"] == ""
    return out


DUO_COLS = ("duo_gap_d", "duo_n_tested", "duo_n_allowed", "duo_p_min_d", "duo_p_max_d")


def star_segments(tic: int, cfg: PipelineConfig, lc_dir: Path = LC_DIR, flipped: bool = False) -> list:
    """AI-assisted (Claude), 13 Dec: every binned light curve (sector) we have of one star, as (time, flux).
    flipped (14 Dec): upside down, as in the search's false-alarm run."""
    segs = [load_binned(p, cfg) for p in sorted(Path(lc_dir).glob(f"TIC{int(tic)}_S*_SPOC.npz"))]
    return [(t, invert(f)) for t, f in segs] if flipped else segs


def duo_alias_table(events: pd.DataFrame, cfg: PipelineConfig, lc_dir: Path = LC_DIR,
                    flipped: bool = False) -> pd.DataFrame:
    """AI-assisted (Claude), 13 Dec: for each event of a star with 2+ real events, pair it with its nearest
    other event in time and ask which periods P = gap / n the star's whole data still allow
    (vetting.duo_aliases). Returns DUO_COLS aligned with events (NaN for single-event stars)."""
    out = pd.DataFrame(np.nan, index=events.index, columns=list(DUO_COLS))
    for tic, g in events.groupby("tic"):
        if len(g) < 2:
            continue
        segs = star_segments(int(tic), cfg, lc_dir, flipped)
        mid = 0.5 * (g["t_start"] + g["t_end"]).to_numpy(float)
        for i, idx in enumerate(g.index):
            gaps = np.abs(mid - mid[i])
            gaps[i] = np.inf
            j = int(np.argmin(gaps))
            a, b = sorted((i, j), key=lambda k: mid[k])
            ra, rb = g.iloc[a], g.iloc[b]
            dur = 0.5 * ((ra.t_end - ra.t_start) + (rb.t_end - rb.t_start))
            if mid[b] - mid[a] < 2 * dur:   # the same dip found twice, not a duo
                continue
            beta = float(np.nanmax([ra.get("beta", 1.0), rb.get("beta", 1.0), 1.0]))
            res = duo_aliases(segs, mid[a], mid[b], dur, 0.5 * (ra.local_depth + rb.local_depth),
                              0.5 * beta * float(np.hypot(ra.local_depth_err, rb.local_depth_err)), beta)
            out.loc[idx] = [res["gap_d"], res["n_tested"], res["n_allowed"], res["p_min_allowed"], res["p_max_allowed"]]
    return out


def red_noise_errors(events: pd.DataFrame) -> pd.DataFrame:
    """AI-assisted (Claude), 9 Dec: depth errors times the red-noise factor beta (>= 1) of each event, as the
    step and asymmetry checks already do (8 Dec). On consecutive transit pairs of known planets this lowers wrong
    duo-depth flags only a little (2.3% -> 2.0% of 392 pairs; median beta there 1.08), but it is the consistent
    choice for M dwarfs with stronger red noise."""
    b = events["beta"].astype(float).fillna(1.0).clip(lower=1.0) if "beta" in events else 1.0
    return events.assign(local_depth_err=events["local_depth_err"] * b)


def transit_pairs(planets: pd.DataFrame, th: VetThresholds = VetThresholds()) -> pd.DataFrame:
    """AI-assisted (Claude), 9 Dec: duo test on real planets. Consecutive transits of the same TOI (both still
    real dips after the local detrend) are compared as if they were a duo found by the search: depth difference
    in sigma, with red-noise errors. Returns one row per pair (toi, sigma, mismatch)."""
    from transit_hunter.vetting import depth_consistency
    ok = planets[planets["local_snr"].astype(float) >= th.min_local_snr]
    ok = red_noise_errors(ok)
    rows = []
    for toi, g in ok.sort_values("t_start").groupby("toi"):
        d, e = g["local_depth"].to_numpy(float), g["local_depth_err"].to_numpy(float)
        for i in range(len(g) - 1):
            s = depth_consistency(d[i], e[i], d[i + 1], e[i + 1])
            rows.append(dict(toi=toi, sigma=s, mismatch=bool(np.isfinite(s) and s > th.depth_mismatch_sigma)))
    return pd.DataFrame(rows, columns=["toi", "sigma", "mismatch"])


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


def detrended_sigma(time, flux, cfg: PipelineConfig) -> np.ndarray:
    """AI-assisted (Claude), 9 Dec: the binned flux detrended and in units of its noise, as the dip screen uses
    it (gaps stay NaN)."""
    win = round(cfg.detrend_window_days / cfg.cadence_days)
    x, _ = normalize(detrend(flux, win))
    return x


def recentre(time, x, t_pred: float, dur: float) -> float:
    """AI-assisted (Claude), 9 Dec: centre of the deepest box of length `dur` within +-dur of t_pred (old TOI
    ephemerides drift by tens of minutes by sectors 99-108). Returns t_pred if there is no data there."""
    cad = float(np.median(np.diff(time)))
    d = max(int(round(dur / cad)), 1)
    sel = np.flatnonzero(np.abs(time - t_pred) <= 1.5 * dur)
    if sel.size <= d:
        return t_pred
    xs = np.nan_to_num(x[sel], nan=0.0)
    csum = np.concatenate(([0.0], np.cumsum(xs)))
    box = csum[d:] - csum[:-d]
    centres = time[sel[0]] + (np.arange(box.size) + (d - 1) / 2) * cad
    ok = np.abs(centres - t_pred) <= dur
    if not ok.any():
        return t_pred
    j = int(np.argmin(np.where(ok, box, np.inf)))
    return float(centres[j])


def toi_events(toi: pd.DataFrame, lcs: pd.DataFrame, cfg: PipelineConfig, lc_dir: Path = LC_DIR,
               min_cover: float = 0.5) -> pd.DataFrame:
    """AI-assisted (Claude), 9 Dec: one event per predicted transit of each TOI (epoch + n * period, or only
    the epoch for single-transit TOIs) that falls in one of our light curves (lcs: tic, sector) with at least
    `min_cover` of the in-transit steps present. Columns: tic, sector, toi, disposition, t_pred, t_start, t_end,
    shift_min (re-centring shift in minutes)."""
    rows = []
    by_tic = {t: g for t, g in toi.groupby("tic")}
    for lc in lcs.itertuples():
        if int(lc.tic) not in by_tic:
            continue
        p = lc_path(int(lc.tic), int(lc.sector), out_dir=lc_dir)
        if not p.exists():
            continue
        time, flux = load_binned(p, cfg)
        if time.size < 2:
            continue
        x = detrended_sigma(time, flux, cfg)
        for r in by_tic[int(lc.tic)].itertuples():
            dur = r.duration_days
            if not (np.isfinite(r.epoch_btjd) and np.isfinite(dur) and dur > 0):
                continue
            if np.isfinite(r.period) and r.period > 0:
                n0 = np.ceil((time[0] - r.epoch_btjd) / r.period)
                n1 = np.floor((time[-1] - r.epoch_btjd) / r.period)
                preds = r.epoch_btjd + np.arange(n0, n1 + 1) * r.period
            else:
                preds = np.array([r.epoch_btjd])
            for t in preds:
                inside = np.abs(time - t) <= dur / 2
                if not inside.any() or np.isfinite(flux[inside]).mean() < min_cover:
                    continue
                tc = recentre(time, x, float(t), dur)
                rows.append(dict(tic=int(lc.tic), sector=int(lc.sector), toi=r.toi, disposition=r.disposition,
                                 t_pred=float(t), t_start=tc - dur / 2, t_end=tc + dur / 2,
                                 shift_min=(tc - t) * 1440, toi_depth_ppm=r.depth_ppm))
    return pd.DataFrame(rows, columns=["tic", "sector", "toi", "disposition", "t_pred", "t_start", "t_end",
                                       "shift_min", "toi_depth_ppm"])


def eb_events(lcs: pd.DataFrame, cfg: PipelineConfig, lc_dir: Path = LC_DIR, min_snr: float = 7.0) -> pd.DataFrame:
    """AI-assisted (Claude), 9 Dec: the deepest box dip of each light curve (lcs: tic, sector), as the dip screen
    finds it, if it is at least min_snr sigma. Columns: tic, sector, box_snr, t_start, t_end."""
    durs = default_durations(cfg.cadence_days)
    rows = []
    for lc in lcs.itertuples():
        p = lc_path(int(lc.tic), int(lc.sector), out_dir=lc_dir)
        if not p.exists():
            continue
        time, flux = load_binned(p, cfg)
        if np.isfinite(flux).sum() < 2 * int(durs.max()):
            continue
        x = detrended_sigma(time, flux, cfg)
        snr, c, d = box_search(np.nan_to_num(x, nan=0.0), durs)
        if not (np.isfinite(snr) and snr >= min_snr):
            continue
        i0 = c - d // 2
        cad = float(np.median(np.diff(time)))
        rows.append(dict(tic=int(lc.tic), sector=int(lc.sector), box_snr=float(snr),
                         t_start=float(time[i0]), t_end=float(time[i0] + d * cad)))
    return pd.DataFrame(rows, columns=["tic", "sector", "box_snr", "t_start", "t_end"])


def known_objects_test(cfg: PipelineConfig, lc_dir: Path = LC_DIR, targets: pd.DataFrame | None = None,
                       toi: pd.DataFrame | None = None) -> pd.DataFrame:
    """AI-assisted (Claude), 9 Dec: vet real signals of known objects in our sample (groups in the module
    docstring). Returns the vetted events with a `group` column."""
    targets = load_targets() if targets is None else targets
    toi = load_toi_table() if toi is None else toi
    lcs = targets[["tic", "sector"]].drop_duplicates()
    toi = toi[toi["tic"].isin(set(lcs["tic"]))]
    stars = star_table(targets)
    parts = []
    for group, disp in KNOWN_GROUPS.items():
        ev = toi_events(toi[toi["disposition"].isin(disp)], lcs, cfg, lc_dir)
        if len(ev):   # duo depths are tested per planet in transit_pairs, not across a star's planets
            parts.append(vet_events(ev, stars, cfg, lc_dir, duo=False).assign(group=group))
    planet_tics = set(toi.loc[toi["disposition"].isin(KNOWN_GROUPS["planet"]), "tic"])
    eb_lcs = lcs[lcs["tic"].isin(set(targets.loc[targets["is_eb"].astype(bool), "tic"]) - planet_tics)]
    ev = eb_events(eb_lcs, cfg, lc_dir)
    if len(ev):
        parts.append(vet_events(ev, stars, cfg, lc_dir).assign(group="eb"))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def alias_control(planets: pd.DataFrame, toi: pd.DataFrame, cfg: PipelineConfig, lc_dir: Path = LC_DIR,
                  th: VetThresholds = VetThresholds()) -> pd.DataFrame:
    """AI-assisted (Claude), 13 Dec: the duo period test on REAL planets. Consecutive transits of one known
    planet (both local SNR >= 5) are treated as a duo; the true period (TOI table) must survive. Returns one row
    per pair: toi, gap_d, n_true (gap / true period), true_kept, n_tested, n_allowed."""
    per = toi.drop_duplicates("toi").set_index("toi")["period"]
    ok = planets[planets["local_snr"].astype(float) >= th.min_local_snr]
    rows, segs = [], {}
    for toi_id, g in ok.groupby("toi"):
        if toi_id not in per.index or not np.isfinite(per[toi_id]) or len(g) < 2:
            continue
        g = g.assign(mid=0.5 * (g["t_start"] + g["t_end"])).sort_values("mid")
        tic = int(g["tic"].iloc[0])
        if tic not in segs:
            segs = {tic: star_segments(tic, cfg, lc_dir)}
        for (_, a), (_, b) in zip(g.iloc[:-1].iterrows(), g.iloc[1:].iterrows()):
            dur = 0.5 * ((a.t_end - a.t_start) + (b.t_end - b.t_start))
            gap = b.mid - a.mid
            if gap < 2 * dur:
                continue
            n_true = max(1, int(round(gap / per[toi_id])))
            beta = float(np.nanmax([a.get("beta", 1.0), b.get("beta", 1.0), 1.0]))
            res = duo_aliases(segs[tic], a.mid, b.mid, dur, 0.5 * (a.local_depth + b.local_depth),
                              0.5 * beta * float(np.hypot(a.local_depth_err, b.local_depth_err)), beta,
                              min_period=min(1.0, 0.9 * gap / n_true))
            kept = any(np.isclose(pp, gap / n_true, rtol=1e-6) for pp in res["periods"])
            rows.append(dict(toi=toi_id, gap_d=gap, n_true=n_true, true_kept=kept, n_tested=res["n_tested"],
                             n_allowed=res["n_allowed"]))
    return pd.DataFrame(rows, columns=["toi", "gap_d", "n_true", "true_kept", "n_tested", "n_allowed"])


def known_objects_report(df: pd.DataFrame, date: str, aliases: pd.DataFrame | None = None) -> str:
    """AI-assisted (Claude), 9 Dec: aggregate table per group (no TIC numbers: the repo is public)."""
    flags = FLAGS + ("depth_mismatch",)
    order = [g for g in ("planet", "eb", "false_positive", "candidate") if g in set(df["group"])]
    lines = [f"# Vetting checks on known objects - {date}", "",
             "AI-assisted (Claude), daily task. Script: `scripts/11_vet_events.py --known-objects`.", "",
             "Real signals in our own sector 99-108 M-dwarf light curves. `planet` = transits of confirmed/known",
             "planets (TOI disposition CP/KP) at their ephemeris times: **every flag is a real planet wrongly",
             "rejected**. `eb` = the deepest dip (>= 7 sigma) of each light curve of a catalogued eclipsing binary:",
             "**every pass is an eclipse the checks missed**. `false_positive` = TOIs ruled FP/FA by TFOPWG.",
             "`candidate` = open TOIs (PC/APC), no ground truth.", "",
             "| Group | events | stars | passed | " + " | ".join(f"`{f}`" for f in flags) + " |",
             "|---|---|---|---|" + "---|" * len(flags)]
    for g in order:
        b = df[df["group"] == g]
        cells = [f"{b['flags'].str.contains(f, regex=False).mean():.0%}" for f in flags]
        lines.append(f"| {g} | {len(b)} | {b['tic'].nunique()} | {b['passed'].mean():.0%} | " + " | ".join(cells) + " |")
    pl = df[df["group"] == "planet"]
    if len(pl):
        snr_bins = (0, 5, 7, 10, 15, 25, np.inf)
        lines += ["", "Planet transits by local-detrend SNR (how deep the dip is compared with the noise around it):", "",
                  "| local SNR | n | passed |", "|---|---|---|"]
        for lo, hi in zip(snr_bins[:-1], snr_bins[1:]):
            b = pl[(pl["local_snr"] >= lo) & (pl["local_snr"] < hi)]
            lines.append(f"| {lo:g}-{hi:g} | {len(b)} | {b['passed'].mean():.0%} |" if len(b) else f"| {lo:g}-{hi:g} | 0 | - |")
        lines += ["", f"Median re-centring shift of the planet transits: {pl['shift_min'].abs().median():.0f} min "
                  f"(90th percentile {pl['shift_min'].abs().quantile(0.9):.0f} min)."]
        pairs = transit_pairs(pl)
        if len(pairs):
            lines += ["", f"Duo depth check on pairs of consecutive transits of the same planet (both local SNR >= 5, "
                      f"red-noise errors): {pairs['mismatch'].sum()} of {len(pairs)} pairs "
                      f"({pairs['mismatch'].mean():.1%}) wrongly called inconsistent; median {pairs['sigma'].median():.1f} sigma."]
    if aliases is not None and len(aliases):   # AI-assisted (Claude), 13 Dec
        lines += ["", f"Duo period test on the same pairs of consecutive transits ({len(aliases)} pairs, "
                  f"{aliases['toi'].nunique()} planets, all our sectors of each star): the true period was wrongly "
                  f"ruled out for {(~aliases['true_kept']).sum()} ({(~aliases['true_kept']).mean():.1%}); median "
                  f"{aliases['n_allowed'].median():.0f} of {aliases['n_tested'].median():.0f} periods P = gap/n "
                  f"(P >= 1 d) survive; {(aliases['n_allowed'] == 0).mean():.1%} of pairs keep none (`duo_no_period`)."]
    eb = df[df["group"] == "eb"]
    if len(eb) and "duo_n_tested" in eb:
        d = eb[eb["duo_n_tested"] > 0]
        lines += ["", f"Eclipsing binaries with 2+ real dips (deepest per sector, treated as a duo): {len(d)} dips; "
                  f"`duo_no_period` on {d['flags'].str.contains('duo_no_period', regex=False).mean():.0%} of them."
                  if len(d) else "", ]
    lines += ["", f"Thresholds: `{VetThresholds()}`.", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=Path)
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--injection-test", type=int, default=0)
    ap.add_argument("--known-objects", action="store_true")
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
    if args.known_objects:   # AI-assisted (Claude), 9 Dec
        if not args.date:
            sys.exit("--known-objects needs --date")
        df = known_objects_test(cfg, args.lc_dir)
        toi = load_toi_table()   # AI-assisted (Claude), 13 Dec: duo period test on real planet pairs
        aliases = alias_control(df[df["group"] == "planet"], toi, cfg, args.lc_dir)
        priv = RESULTS_DIR / "candidates" / f"vetting_known_{args.date}.csv"   # TIC numbers: keep private
        priv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(priv, index=False)
        md = RESULTS_DIR / f"vetting_known_{args.date}.md"
        md.write_text(known_objects_report(df, args.date, aliases), encoding="utf-8")
        print(md.read_text(encoding="utf-8"))
    if not (args.events or args.injection_test or args.known_objects):
        ap.error("give --events, --injection-test and/or --known-objects")


if __name__ == "__main__":
    main()
