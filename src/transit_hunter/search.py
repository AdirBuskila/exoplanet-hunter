# AI-assisted (Claude): whole-sector search: windows, stitching, inversion, injection, scoring and events.
"""Slide the trained detector over whole light curves and turn its scores into events.

Design: docs/superpowers/specs/2026-12-05-sector-search-design.md (cross-fitting chosen by Adir).
  - Windows: the same 1024-point windows (+1 day of detrending context each side) as training, every
    256 points, plus one window ending at the last point so the end of the sector is searched too.
    Windows with more than 5% missing points are skipped (as in training).
  - Stitching: the per-step transit probability of a time step is the weighted mean over the windows that
    cover it; the outer 64 steps of a window count half (less context there).
  - False alarms: the same search on light curves flipped upside down (after cleaning: Adir's choice).
  - Completeness: the same search on light curves with one injected batman transit each.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import torch

from .config import PipelineConfig
from .inject import inject, sample_transit_params_for_star, true_depth
from .preprocess import detrend, normalize, robust_sigma


def _detrend_points(cfg: PipelineConfig) -> int:
    return round(cfg.detrend_window_days / cfg.cadence_days)


def window_starts(flux: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Start indices of the search windows' contexts (cfg.context points each, stride cfg.stride), plus one
    context ending at the last point. Contexts with more than max_nan_frac missing points are dropped."""
    n = len(flux)
    if n < cfg.context:
        return np.zeros(0, dtype=np.int64)
    starts = list(range(0, n - cfg.context + 1, cfg.stride))
    if starts[-1] != n - cfg.context:
        starts.append(n - cfg.context)
    nan_cum = np.concatenate(([0], np.cumsum(~np.isfinite(flux))))
    keep = [s for s in starts if nan_cum[s + cfg.context] - nan_cum[s] <= cfg.max_nan_frac * cfg.context]
    return np.asarray(keep, dtype=np.int64)


def render_window(flux: np.ndarray, start: int, cfg: PipelineConfig) -> tuple[np.ndarray, float]:
    """Model input for one window, exactly as InjectionDataset makes it without a transit: detrend the
    whole context, keep the central cfg.window points, scale to unit noise. Returns (x [2, window], sigma)."""
    f = np.asarray(flux[start:start + cfg.context], dtype=np.float64)
    rel = detrend(f, _detrend_points(cfg))[cfg.pad:cfg.pad + cfg.window]
    x, sigma = normalize(rel)
    return np.stack([x, np.isfinite(rel)]).astype(np.float32), float(sigma)


def _edge_weights(cfg: PipelineConfig, edge: int) -> np.ndarray:
    w = np.ones(cfg.window)
    w[:edge] = w[-edge:] = 0.5
    return w


def stitch(n: int, starts, seg_prob: np.ndarray, cfg: PipelineConfig, edge: int = 64):
    """Per-step probability over the whole light curve: weighted mean of the windows covering each step
    (outer `edge` steps of a window weigh 0.5). Returns (prob [n], NaN where uncovered; coverage weight [n])."""
    acc, cov = np.zeros(n), np.zeros(n)
    w = _edge_weights(cfg, edge)
    for s, p in zip(starts, seg_prob):
        a = int(s) + cfg.pad
        acc[a:a + cfg.window] += w * p
        cov[a:a + cfg.window] += w
    with np.errstate(invalid="ignore", divide="ignore"):
        prob = np.where(cov > 0, acc / cov, np.nan)
    return prob, cov


def covered_mask(n: int, starts, cfg: PipelineConfig) -> np.ndarray:
    m = np.zeros(n, bool)
    for s in starts:
        m[int(s) + cfg.pad:int(s) + cfg.pad + cfg.window] = True
    return m


def searched_fraction(flux: np.ndarray, starts, cfg: PipelineConfig) -> float:
    """Fraction of the real (finite) points that at least one window searches."""
    finite = np.isfinite(flux)
    if not finite.any():
        return 0.0
    return float((covered_mask(len(flux), starts, cfg) & finite).sum() / finite.sum())


def invert(flux: np.ndarray) -> np.ndarray:
    """Flip a light curve upside down around its median: dips become bumps, noise stays."""
    return 2.0 * np.nanmedian(flux) - flux


def inject_full(time, flux, starts, star: tuple[float, float] | None, rng: np.random.Generator,
                cfg: PipelineConfig) -> tuple[np.ndarray, dict]:
    """Inject one batman transit whose mid-time is a random real, searched time step.
    star = (radius Rsun, density solar) from the TIC, or None -> cfg.fallback_* M-dwarf ranges (as training).
    Returns (new flux, info dict: t0, duration (d), depth, rp_earth, rp, b, snr, fallback)."""
    ok = np.where(covered_mask(len(flux), starts, cfg) & np.isfinite(flux))[0]
    if ok.size == 0:
        raise ValueError("no searched data to inject into")
    t0 = float(time[rng.choice(ok)])
    fallback = star is None
    if fallback:
        lu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))
        star = (lu(*cfg.fallback_rstar_range), lu(*cfg.fallback_rho_range))
    p, rp_earth = sample_transit_params_for_star(rng, t0, t0, star[0], star[1], cfg.rp_earth_range,
                                                 cfg.period_range, cfg.b_max, cfg.max_rp_rs)
    new, in_transit = inject(time, flux, p, exp_time_days=cfg.cadence_days)
    depth = true_depth(time, p, cfg.cadence_days)
    sigma = robust_sigma(detrend(np.asarray(flux, float), _detrend_points(cfg)))
    n_in = int((in_transit & np.isfinite(flux)).sum())
    snr = depth / sigma * np.sqrt(n_in) if np.isfinite(sigma) and sigma > 0 else 0.0
    return new, dict(t0=t0, duration=p.duration, depth=depth, rp_earth=rp_earth, rp=p.rp, b=p.b,
                     snr=float(snr), fallback=fallback)


# ---------------------------------------------------------------- scoring with the cross-fitted models
_FOLD_RE = re.compile(r"cf_(?:\w+_)?f(\d+)_s\d+")   # cf_f0_s1, and cf_inv_f0_s1 (15 Dec)


@dataclass
class Member:
    """One trained model of the ensemble. fold = the fold it did NOT train on (-1: not cross-fitted)."""
    name: str
    fold: int
    temperature: float
    model: torch.nn.Module
    pipeline: dict = field(default_factory=dict)   # PipelineConfig overrides it was trained with
    fold_sha: str | None = None   # hash of the fold table it trained with (config.json fold_sha256)


def load_members(models_dir, device) -> list[Member]:
    """Every run folder in models_dir holding model.pt + config.json + metrics.json, sorted by name.
    The fold comes from config.json (crossfit_fold) and must agree with the run name cf_[variant_]f{k}_s{seed}."""
    from .model import build_model
    members = []
    for d in sorted(p for p in Path(models_dir).iterdir() if (p / "model.pt").exists()):
        conf = json.loads((d / "config.json").read_text())
        temp = float(json.loads((d / "metrics.json").read_text())["temperature"])
        fold = int(conf.get("crossfit_fold", -1))
        m = _FOLD_RE.fullmatch(d.name)
        if m and int(m.group(1)) != fold:
            raise ValueError(f"{d.name}: name says fold {m.group(1)} but config.json says crossfit_fold={fold}")
        ck = torch.load(d / "model.pt", map_location=device)
        net = build_model(ck["model"], **ck["model_kw"])
        net.load_state_dict(ck["state_dict"])
        members.append(Member(d.name, fold, temp, net.to(device).eval(), dict(conf.get("pipeline", {})),
                              conf.get("fold_sha256")))
    if not members:
        raise FileNotFoundError(f"no models in {models_dir}")
    return members


def members_pipeline(members: list[Member]) -> PipelineConfig:
    """The window settings the models were trained with (Adir, 5 Dec: cross-fit models use max_nan_frac
    0.25). The search must use the same; models trained with different settings are refused."""
    first = members[0].pipeline
    odd = [m.name for m in members if m.pipeline != first]
    if odd:
        raise ValueError(f"models trained with different pipeline settings: {odd} vs {members[0].name}")
    return replace(PipelineConfig(), **first)


def allowed_members(tic: int, folds: dict[int, int], members: list[Member]) -> list[Member]:
    """The models allowed to score this star. A clean star (in the fold table) of fold k: only the models
    that held out fold k (they never trained on it). Any other star: all models. Refuses an empty list and
    refuses to hand out a model that trained on the star (the leakage guard)."""
    k = folds.get(int(tic))
    chosen = members if k is None else [m for m in members if m.fold == k]
    if not chosen:
        raise RuntimeError(f"no model for TIC {tic} (fold {k}): did that fold's training fail?")
    if k is not None and any(m.fold != k for m in chosen):
        raise RuntimeError(f"leakage: TIC {tic} of fold {k} would be scored by a model that trained on it")
    return chosen


@torch.no_grad()
def score_windows(xs: np.ndarray, members: list[Member], device, batch: int = 512, sigmas=None) -> dict:
    """Ensemble scores of a stack of windows [n, 2, window]. Window probability per model is
    sigmoid(logit / T) with that model's temperature; per-step probability is sigmoid(seg).
    sigmas [n]: noise of each window, needed only for the physics head's Rp/Rs of models with depth_in_noise.
    Returns prob_mean, prob_std [n]; seg_mean [n, window]; phys dict (rp, b, dur, t0 means) or None."""
    probs, segs, phys = [], [], []
    amp = device.type == "cuda"
    for m in members:
        wants_noise = getattr(getattr(m.model, "cfg", None), "depth_in_noise", False)
        p_m, s_m, ph_m = [], [], {k: [] for k in ("rp", "b", "dur", "t0")}
        for i in range(0, len(xs), batch):
            x = torch.from_numpy(np.ascontiguousarray(xs[i:i + batch])).to(device)
            s = None if sigmas is None or not wants_noise else torch.as_tensor(np.asarray(sigmas[i:i + batch], np.float32)).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                out = m.model(x) if s is None else m.model(x, s)
            p_m.append(torch.sigmoid(out["window"].float() / m.temperature).cpu().numpy())
            s_m.append(torch.sigmoid(out["seg"].float()).cpu().numpy())
            if out.get("phys") is not None:
                for k in ph_m:
                    ph_m[k].append(out["phys"][k].float().cpu().numpy())
        probs.append(np.concatenate(p_m))
        segs.append(np.concatenate(s_m))
        if ph_m["rp"]:
            phys.append({k: np.concatenate(v) for k, v in ph_m.items()})
    probs = np.stack(probs)
    return dict(prob_mean=probs.mean(0), prob_std=probs.std(0), seg_mean=np.mean(segs, axis=0),
                phys={k: np.mean([p[k] for p in phys], axis=0) for k in phys[0]} if phys else None)


def search_light_curve(time, flux, members: list[Member], device, cfg: PipelineConfig) -> dict:
    """Search one (binned) light curve with the given models. Returns starts, t_start (time of the first
    point the model sees in each window), prob_mean, prob_std, phys (dict of arrays, NaN if no head),
    step_prob (float16, NaN where unsearched), searched_frac, n_models."""
    return search_many([(time, flux)], members, device, cfg)[0]


def search_many(items, members: list[Member], device, cfg: PipelineConfig) -> list[dict]:
    """search_light_curve for many light curves that share the same models: all their windows go through
    the models in large batches (much faster on a GPU than one light curve at a time)."""
    from concurrent.futures import ThreadPoolExecutor
    starts = [window_starts(f, cfg) for _, f in items]
    jobs = [(f, s) for (_, f), st in zip(items, starts) for s in st]
    xs = sigmas = None
    if jobs:
        with ThreadPoolExecutor(8) as pool:
            made = list(pool.map(lambda j: render_window(j[0], j[1], cfg), jobs))
        xs, sigmas = np.stack([m[0] for m in made]), np.array([m[1] for m in made])
    r = score_windows(xs, members, device, sigmas=sigmas) if jobs else None
    out, k = [], 0
    for (time, flux), st in zip(items, starts):
        n, m = len(flux), len(st)
        if m == 0:
            empty = np.zeros(0)
            out.append(dict(starts=st, t_start=empty, prob_mean=empty, prob_std=empty,
                            phys={q: empty for q in ("rp", "b", "dur", "t0")},
                            step_prob=np.full(n, np.nan, np.float16), searched_frac=0.0, n_models=len(members)))
            continue
        sl = slice(k, k + m)
        k += m
        prob, _ = stitch(n, st, r["seg_mean"][sl], cfg)
        phys = ({q: v[sl] for q, v in r["phys"].items()} if r["phys"]
                else {q: np.full(m, np.nan) for q in ("rp", "b", "dur", "t0")})
        out.append(dict(starts=st, t_start=np.asarray(time)[st + cfg.pad], prob_mean=r["prob_mean"][sl],
                        prob_std=r["prob_std"][sl], phys=phys, step_prob=prob.astype(np.float16),
                        searched_frac=searched_fraction(flux, st, cfg), n_models=len(members)))
    return out


# ---------------------------------------------------------------- the Kaggle search job
VARIANTS = ("real", "inverted", "injected")


# AI-assisted (Claude), 17 Dec
def saved_part(folder: Path | None, tag: dict, make):
    """make() -> results of one part of a search, kept in `folder` so that a stopped search continues there. The file name is the hash of
    `tag` (light curves, models, settings, variant): a search that differs in anything never picks up another one's part."""
    if folder is None:
        return make()
    import hashlib
    import pickle
    path = Path(folder) / (hashlib.sha256(json.dumps(tag, sort_keys=True).encode()).hexdigest()[:24] + ".pkl")
    if path.exists():
        return pickle.loads(path.read_bytes())
    out = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(out))
    tmp.replace(path)                                   # a half-written part never gets the final name
    return out


def _star_lookup(targets) -> dict[int, tuple[float, float]]:
    """TIC -> (radius Rsun, density solar) where the TIC values are usable (same rule as training)."""
    from .dataset import MIN_RSTAR
    from .inject import star_density
    out = {}
    for r in targets.drop_duplicates("tic").itertuples():
        rho = star_density(r.mass, r.radius)
        if np.isfinite(rho) and float(r.radius) >= MIN_RSTAR:
            out[int(r.tic)] = (float(r.radius), rho)
    return out


def check_fold_table(members: list[Member], table_sha: str, expected_fold_sha: str | None = None) -> None:
    """Leakage guard: every cross-fitted model must have trained with THIS fold table. A model's own record
    (config.json fold_sha256) is used; models trained before that record existed (run 7) need
    expected_fold_sha (job.yaml fold_sha256). Refuses when neither matches."""
    for m in members:
        if m.fold < 0:
            continue
        rec = m.fold_sha or expected_fold_sha
        if rec != table_sha:
            raise RuntimeError(f"{m.name}: fold table {table_sha[:12]} is not the one it trained with "
                               f"({(rec or 'unknown')[:12]}); a star may have moved fold (leakage)")


def run_search(lc_dir, catalog_dir, models_dir, out_dir, variants=VARIANTS, seed: int = 2026,
               max_files: int = 0, chunk: int = 300, device=None, log=print,
               expected_fold_sha: str | None = None, parts_dir: Path | None = None) -> dict:
    """Search every light curve of mdwarf_targets.csv, for each variant (real / inverted / injected), with
    the models each star is allowed (allowed_members). Writes per variant into out_dir/<variant>/:
    windows.csv.gz, steps.npz (prob float16 concatenated, offset, n, lc_id), lightcurves.csv and, for the
    injected variant, injections.csv. Every star's models are checked BEFORE any scoring.
    parts_dir: keep every finished chunk there, so that a stopped search continues (scripts/20_search_local.py)."""
    import time as _time
    from concurrent.futures import ThreadPoolExecutor

    import pandas as pd

    from .dataset import FOLD_CSV_NAME, file_sha256, load_binned, read_folds, tic_of
    from .targets import load_targets

    t_all = _time.time()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    catalog_dir, out_dir = Path(catalog_dir), Path(out_dir)
    targets = load_targets(catalog_dir / "mdwarf_targets.csv")
    folds = read_folds(catalog_dir / FOLD_CSV_NAME)
    members = load_members(models_dir, device)          # raises on a name/fold mismatch
    cfg = members_pipeline(members)                     # same window settings as the models' training
    check_fold_table(members, file_sha256(catalog_dir / FOLD_CSV_NAME), expected_fold_sha)
    wanted = set(zip(targets["tic"].astype(int), targets["sector"].astype(int)))
    paths = sorted(p for p in Path(lc_dir).rglob("TIC*_SPOC.npz") if ".tmp" not in p.name)
    paths = [p for p in paths if (tic_of(p), int(p.name.split("_S")[1][:3])) in wanted]
    if max_files:
        paths = paths[:max_files]
    lcs = pd.DataFrame(dict(lc_id=np.arange(len(paths)), tic=[tic_of(p) for p in paths],
                            sector=[int(p.name.split("_S")[1][:3]) for p in paths], file=[p.name for p in paths]))
    lcs["group"] = np.where(lcs["tic"].isin(list(folds)), "clean", "all15")
    allowed = {t: allowed_members(t, folds, members) for t in lcs["tic"].unique()}   # leakage guard, up front
    key = {t: (folds.get(int(t), "all")) for t in allowed}
    log(f"{len(paths)} light curves, {len(members)} models on {device}; groups: "
        f"{lcs['group'].value_counts().to_dict()}")
    with ThreadPoolExecutor(16) as pool:
        data = list(pool.map(lambda p: load_binned(p, cfg), paths))
    log(f"loaded in {_time.time() - t_all:.0f} s")
    stars = _star_lookup(targets)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "settings.json").write_text(json.dumps(dict(pipeline=members[0].pipeline, seed=seed,
                                                           models=[m.name for m in members])))
    summary = dict(light_curves=len(paths), models=[m.name for m in members], max_nan_frac=cfg.max_nan_frac,
                   variants={})

    for variant in variants:
        t0 = _time.time()
        vdir = out_dir / variant
        vdir.mkdir(parents=True, exist_ok=True)
        fluxes, injections = [], []
        for row, (time, flux) in zip(lcs.itertuples(), data):
            if variant == "inverted":
                flux = invert(flux)
            elif variant == "injected":
                st = window_starts(flux, cfg)
                if len(st):
                    rng = np.random.default_rng([seed, int(row.lc_id)])
                    flux, info = inject_full(time, flux, st, stars.get(int(row.tic)), rng, cfg)
                    injections.append(dict(lc_id=row.lc_id, tic=row.tic, sector=row.sector, **info))
            fluxes.append(flux)
        results = [None] * len(lcs)
        for k in sorted(set(key.values()), key=str):
            ids = [i for i, t in enumerate(lcs["tic"]) if key[t] == k]
            mem = allowed[lcs["tic"].iloc[ids[0]]]
            for c in range(0, len(ids), chunk):
                part = ids[c:c + chunk]
                tag = dict(variant=variant, seed=seed if variant == "injected" else None, models=[m.name for m in mem],
                           models_dir=str(Path(models_dir).resolve()), pipeline=repr(cfg),
                           files=[[lcs["file"][i], paths[i].stat().st_size, *([int(i), str(stars.get(int(lcs["tic"][i])))] if variant == "injected" else [])]
                                  for i in part])
                found = saved_part(parts_dir, tag, lambda: search_many([(data[i][0], fluxes[i]) for i in part], mem, device, cfg))
                for i, r in zip(part, found):
                    results[i] = r
                if parts_dir is not None:
                    log(f"  {variant}: {sum(r is not None for r in results)}/{len(results)} light curves")
        win = pd.concat([pd.DataFrame(dict(lc_id=row.lc_id, tic=row.tic, sector=row.sector, start=r["starts"],
                                           t_start=r["t_start"], prob_mean=r["prob_mean"], prob_std=r["prob_std"],
                                           **r["phys"]))
                         for row, r in zip(lcs.itertuples(), results)], ignore_index=True)
        small = ["prob_mean", "prob_std", "rp", "b", "dur", "t0"]   # BTJD t_start keeps full precision
        win[small] = win[small].astype(np.float32)
        win.to_csv(vdir / "windows.csv.gz", index=False)
        n = np.array([len(r["step_prob"]) for r in results], np.int64)
        np.savez_compressed(vdir / "steps.npz", prob=np.concatenate([r["step_prob"] for r in results]),
                            offset=np.concatenate(([0], np.cumsum(n)[:-1])).astype(np.int64), n=n,
                            lc_id=lcs["lc_id"].to_numpy())
        out = lcs.assign(n_points=n, searched_frac=[r["searched_frac"] for r in results],
                         n_models=[r["n_models"] for r in results])
        out.to_csv(vdir / "lightcurves.csv", index=False)
        if variant == "injected":
            pd.DataFrame(injections).to_csv(vdir / "injections.csv", index=False)
        summary["variants"][variant] = dict(seconds=round(_time.time() - t0), windows=len(win),
                                            mean_searched_frac=float(out["searched_frac"].mean()))
        log(f"{variant}: {len(win)} windows in {_time.time() - t0:.0f} s")
    summary["seconds"] = round(_time.time() - t_all)
    return summary


# ---------------------------------------------------------------- from scores to events (run locally)
@dataclass
class EventRules:
    """Starting values from the design; tuned later on the tuning injections only (10_search_report.py)."""
    step_thr: float = 0.5          # a time step is "in an event" when its stitched probability is above this
    merge_gap_h: float = 1.0       # runs closer than this are merged
    min_dur_min: float = 30.0      # shorter runs are dropped
    keep_score: float = 0.1        # events whose score is below this are not kept


def find_runs(step_prob: np.ndarray, cfg: PipelineConfig, rules: EventRules) -> list[tuple[int, int]]:
    """Index ranges [i0, i1) where the per-step probability is above rules.step_thr, after merging runs
    closer than merge_gap_h and dropping runs shorter than min_dur_min. NaN (unsearched) counts as no."""
    on = np.nan_to_num(np.asarray(step_prob, float), nan=0.0) > rules.step_thr
    e = np.diff(np.concatenate(([0], on.astype(np.int8), [0])))
    runs = list(zip(np.where(e == 1)[0].tolist(), np.where(e == -1)[0].tolist()))
    merged = []
    for a, b in runs:
        if merged and (a - merged[-1][1]) * cfg.cadence_min < rules.merge_gap_h * 60:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [(a, b) for a, b in merged if (b - a) * cfg.cadence_min >= rules.min_dur_min]


def extract_events(time, flux_detrended, sigma: float, step_prob, windows, cfg: PipelineConfig,
                   rules: EventRules):
    """Events of one light curve. windows: this light curve's rows of windows.csv.gz (start, t_start,
    prob_mean, prob_std, rp, b, dur, t0). Event score = highest ensemble window probability among windows
    that contain the whole event (whole_window=True), else among the windows that overlap it."""
    import pandas as pd
    time = np.asarray(time)
    rel = np.asarray(flux_detrended, float)
    w0 = windows["start"].to_numpy() + cfg.pad
    w1 = w0 + cfg.window
    rows = []
    for i0, i1 in find_runs(step_prob, cfg, rules):
        whole = (w0 <= i0) & (w1 >= i1)
        use = whole if whole.any() else (w0 < i1) & (w1 > i0)
        if not use.any():
            continue
        j = np.flatnonzero(use)[np.argmax(windows["prob_mean"].to_numpy()[use])]
        w = windows.iloc[j]
        if w["prob_mean"] < rules.keep_score:
            continue
        seg = rel[i0:i1]
        seg = seg[np.isfinite(seg)]
        depth = float(-seg.mean()) if seg.size else np.nan
        span = (cfg.window - 1) * cfg.cadence_days
        rows.append(dict(i0=i0, i1=i1, t_start=time[i0] - cfg.cadence_days / 2,
                         t_end=time[i1 - 1] + cfg.cadence_days / 2, t_mid=0.5 * (time[i0] + time[i1 - 1]),
                         duration_h=(i1 - i0) * cfg.cadence_min / 60, depth=depth,
                         snr=depth / sigma * np.sqrt(seg.size) if sigma and sigma > 0 else np.nan,
                         peak_step_prob=float(np.nanmax(np.asarray(step_prob[i0:i1], float))),
                         score=float(w["prob_mean"]), spread=float(w["prob_std"]), rp=w["rp"], b=w["b"],
                         dur_h=w["dur"] * 24, t0_btjd=w["t_start"] + w["t0"] * span,
                         whole_window=bool(whole.any())))
    return pd.DataFrame(rows, columns=["i0", "i1", "t_start", "t_end", "t_mid", "duration_h", "depth", "snr",
                                       "peak_step_prob", "score", "spread", "rp", "b", "dur_h", "t0_btjd",
                                       "whole_window"])


def star_flags(targets):
    """Star-level flags from mdwarf_targets.csv (any sector counts, as in clean_paths): deep_dip, is_eb and
    known_object (TOI, community TOI or known planet). Indexed by TIC."""
    t = targets.copy()
    t["known_object"] = t[["is_toi", "is_ctoi", "is_known_planet"]].astype(bool).any(axis=1)
    t["deep_dip"] = t["has_deep_dip"].astype(bool)
    t["is_eb"] = t["is_eb"].astype(bool)
    return t.groupby("tic")[["deep_dip", "is_eb", "known_object"]].any()


def add_flags(events, tic: int, sector: int, time, flux, targets_row, toi_rows, n_models: int,
              cfg: PipelineConfig | None = None, gap_days: float = 0.5):
    """Add tic, sector and the flags: known_toi (overlaps a catalogued TOI transit), and from targets_row
    (a star_flags row) is_eb, deep_dip, known_object; near_gap (a data gap > 1 h, or the end of the light curve, within gap_days of the event), n_models."""
    from .catalog import known_transit_mask
    cfg = cfg or PipelineConfig()
    ev = events.copy()
    time = np.asarray(time)
    nan = ~np.isfinite(np.asarray(flux, float))
    e = np.diff(np.concatenate(([0], nan.astype(np.int8), [0])))
    gap = np.zeros(len(time), bool)
    for a, b in zip(np.where(e == 1)[0], np.where(e == -1)[0]):
        if b - a > cfg.max_gap_points:
            gap[a:b] = True
    known, near = [], []
    for r in ev.itertuples():
        known.append(bool(len(toi_rows)) and bool(known_transit_mask(time[r.i0:r.i1], toi_rows).any()))
        lo, hi = r.t_start - gap_days, r.t_end + gap_days
        near.append(bool(lo < time[0] or hi > time[-1] or gap[(time >= lo) & (time <= hi)].any()))
    ev.insert(0, "sector", int(sector))
    ev.insert(0, "tic", int(tic))
    ev["known_toi"] = known
    ev["is_eb"] = bool(targets_row.get("is_eb", False))
    ev["deep_dip"] = bool(targets_row.get("deep_dip", False))
    ev["known_object"] = bool(targets_row.get("known_object", False))
    ev["near_gap"] = near
    ev["n_models"] = int(n_models)
    return ev


def flag_duos(events, depth_factor: float = 2.0, dur_frac: float = 0.3):
    """duo = the star has another event (any sector) with depth within depth_factor and duration within
    dur_frac (of the longer one). No period fitting."""
    ev = events.copy()
    duo = np.zeros(len(ev), bool)
    for _, g in ev.groupby("tic"):
        idx = g.index.to_numpy()
        d, t = g["depth"].to_numpy(float), g["duration_h"].to_numpy(float)
        for a in range(len(idx)):
            for b in range(len(idx)):
                if a == b or not (d[a] > 0 and d[b] > 0):
                    continue
                if max(d[a], d[b]) / min(d[a], d[b]) <= depth_factor and \
                        abs(t[a] - t[b]) <= dur_frac * max(t[a], t[b]):
                    duo[ev.index.get_loc(idx[a])] = True
    ev["duo"] = duo
    return ev


# ---------------------------------------------------------------- measuring the search (10_search_report.py)
def tuning_mask(lightcurves, folds: dict[int, int], seed: int = 7) -> np.ndarray:
    """True for the light curves whose injections may be used to tune the event rules: clean stars of
    fold 0, and a fixed half (by star) of the stars scored by all models. Every reported completeness
    number comes from the other light curves, so tuning and reporting never share data."""
    tics = lightcurves["tic"].astype(int)
    all15 = np.array(sorted(set(tics[lightcurves["group"] != "clean"])))
    np.random.default_rng(seed).shuffle(all15)
    tune15 = set(all15[:len(all15) // 2].tolist())
    return np.array([(folds.get(t) == 0) or (t in tune15) for t in tics])


def recovered(injections, events) -> np.ndarray:
    """Per injection: True if an event of the same light curve contains the injected mid-time."""
    out = np.zeros(len(injections), bool)
    by = {k: g for k, g in events.groupby("lc_id")} if len(events) else {}
    for i, r in enumerate(injections.itertuples()):
        g = by.get(r.lc_id)
        if g is not None:
            out[i] = bool(((g["t_start"] <= r.t0) & (g["t_end"] >= r.t0)).any())
    return out


def false_alarm_curve(inv_events, lightcurves, scores):
    """Expected number of noise events per light curve with score >= s (from the inverted light curves),
    per group (clean = 3 models, all15 = all models)."""
    import pandas as pd
    grp = lightcurves.set_index("lc_id")["group"]
    ev_grp = inv_events["lc_id"].map(grp) if len(inv_events) else pd.Series(dtype=object)
    rows = []
    for g, n in lightcurves["group"].value_counts().items():
        sc = inv_events["score"][ev_grp == g] if len(inv_events) else pd.Series(dtype=float)
        rows += [dict(group=g, score=s, events=int((sc >= s).sum()), light_curves=int(n),
                      events_per_lc=float((sc >= s).sum() / n)) for s in scores]
    return pd.DataFrame(rows)


def tune_rules(evaluate, step_thrs=(0.3, 0.4, 0.5, 0.6, 0.7), min_durs=(20.0, 30.0, 45.0)):
    """Pick the event rules. evaluate(rules) -> (recovery of findable tuning injections, inverted-run
    events per light curve at score >= 0.5 on tuning stars). Among the rules that make no more noise
    events than the starting rules, take the one recovering most (ties: fewer noise events, then the
    smallest change from the starting rules).
    AI-assisted (Claude): the objective is Claude's call; the design fixes only which data tuning uses."""
    import pandas as pd
    start = EventRules()
    rows = []
    for thr in step_thrs:
        for dur in min_durs:
            r = EventRules(step_thr=thr, min_dur_min=dur)
            rec, fa = evaluate(r)
            rows.append(dict(step_thr=thr, min_dur_min=dur, recovery=rec, false_alarms_per_lc=fa))
    df = pd.DataFrame(rows)
    base = df[(df.step_thr == start.step_thr) & (df.min_dur_min == start.min_dur_min)]
    cap = float(base["false_alarms_per_lc"].iloc[0]) if len(base) else float(evaluate(start)[1])
    df["change"] = (df["step_thr"] - start.step_thr).abs() / 0.1 + (df["min_dur_min"] - start.min_dur_min).abs() / 10
    ok = df[df["false_alarms_per_lc"] <= cap + 1e-12].sort_values(["recovery", "false_alarms_per_lc", "change"],
                                                                 ascending=[False, True, True])
    best = ok.iloc[0]
    return EventRules(step_thr=float(best.step_thr), min_dur_min=float(best.min_dur_min)), df.drop(columns="change")


def toi_recovery(events, lcs_info: dict, toi):
    """Known-TOI recovery. lcs_info: lc_id -> (tic, binned time, searched mask). Every predicted transit
    (epoch + n * period; single-transit TOIs: the epoch only) that falls on a searched step counts;
    it is recovered if an event of that light curve overlaps [t - duration, t + duration]."""
    import pandas as pd
    by_tic = {t: g for t, g in toi.groupby("tic")}
    ev = {k: g for k, g in events.groupby("lc_id")} if len(events) else {}
    rows = []
    for lc_id, (tic, time, searched) in lcs_info.items():
        if int(tic) not in by_tic or len(time) == 0:
            continue
        cad = float(np.median(np.diff(time))) if len(time) > 1 else 0.0
        for r in by_tic[int(tic)].itertuples():
            if not np.isfinite(r.epoch_btjd):
                continue
            if np.isfinite(r.period) and r.period > 0:
                n0 = np.ceil((time[0] - r.epoch_btjd) / r.period)
                n1 = np.floor((time[-1] - r.epoch_btjd) / r.period)
                preds = r.epoch_btjd + np.arange(n0, n1 + 1) * r.period
            else:
                preds = np.array([r.epoch_btjd])
            dur = r.duration_days if np.isfinite(r.duration_days) else 0.1
            for t in preds:
                i = int(np.argmin(np.abs(time - t)))
                if abs(time[i] - t) > cad or not searched[i]:
                    continue
                g = ev.get(lc_id)
                hit = g is not None and bool(((g["t_start"] <= t + dur) & (g["t_end"] >= t - dur)).any())
                rows.append(dict(toi=r.toi, tic=int(tic), lc_id=lc_id, t_pred=float(t), depth_ppm=r.depth_ppm,
                                 duration_days=dur, recovered=hit))
    return pd.DataFrame(rows, columns=["toi", "tic", "lc_id", "t_pred", "depth_ppm", "duration_days", "recovered"])
