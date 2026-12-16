# AI-assisted (Claude): do the detectors find REAL single transits that other teams already found? 16 Dec 2026.
"""Usage (CPU; downloads about 450 light curves the first time, safe to stop and start again):
    python scripts/38_known_single_transits.py --download --date 2026-12-16
    python scripts/38_known_single_transits.py --date 2026-12-16 --detector "<runs>" --astronet "<runs>" \
        --search-models data/processed/models_cf_inv --md results/known_single_transits_2026-12-16.md

Rules, fixed before any score was computed:
  - TOIs without a period, or with a period >= 27 d; not called false by the follow-up teams; no star a model trained on.
  - One transit per TOI: the one nearest to the catalogue's epoch that has 2-minute data.
  - One window per transit: the search window in which it lies nearest to the middle.
  - Empty windows: all other windows of the same light curves that touch no catalogued transit.
  - Main number: clear transits (expected strength >= 7, from the catalogue depth) found when 1% of the empty windows of THESE
    stars give a false alarm. Second: the same at the threshold from the M dwarf test set (what the search would really use).
Added AFTER seeing the result (marked so in the report): the threshold from the upside-down windows, because some "empty" windows hold
strong dips that no catalogue lists; and the split at 9.2 hours, the length that 99% of the artificial training transits stay below.
The per-TOI table stays in data/processed/known_transits (git-ignored); only counts are committed.
"""
import argparse
import glob
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.baseline import box_search, default_durations
from transit_hunter.catalog import load_toi_table
from transit_hunter.config import CATALOG_DIR, DATA, PipelineConfig
from transit_hunter.dataset import FOLD_CSV_NAME, load_binned
from transit_hunter.download import CURL_SCRIPT_URL, download_lc_url, is_valid_npz, lc_path, sector_lc_urls
from transit_hunter.known_transits import (expected_snr, quiet_windows, recall_table, sector_start, select_tois, transit_sectors,
                                           transit_window)
from transit_hunter.metrics import FINDABLE_SNR

FOLDER = DATA / "processed" / "known_transits"
LAST_SECTOR = 109
TRAINED_HOURS = 9.2       # 99% of the transits injected in search 2 (M dwarfs, same recipe as the training) are shorter than this


def sector_starts(cache: Path) -> dict[int, float]:
    """Start time of every sector, read from the first bytes of MAST's bulk-download scripts."""
    if cache.exists():
        return {int(k): v for k, v in json.loads(cache.read_text()).items()}

    def one(s):
        req = urllib.request.Request(CURL_SCRIPT_URL.format(sector=s), headers={"User-Agent": "python-urllib", "Range": "bytes=0-1500"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return sector_start(r.read(1500).decode())
    with ThreadPoolExecutor(6) as pool:
        out = dict(pool.map(one, range(1, LAST_SECTOR + 1)))
    cache.write_text(json.dumps(out))
    return out


def toi_list(date: str) -> pd.DataFrame:
    trained = set(pd.read_csv(CATALOG_DIR / FOLD_CSV_NAME)["tic"])
    return select_tois(load_toi_table(CATALOG_DIR / f"exofop_toi_{date}.csv"), trained)


def download(date: str) -> pd.DataFrame:
    """One light curve per TOI; writes transits.csv (toi, tic, group, sector, t0, ...)."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    starts = sector_starts(FOLDER / "sector_starts.json")
    tois = toi_list(date)
    options = [transit_sectors(r.epoch_btjd, r.period, starts) for r in tois.itertuples()]
    need = sorted({s for o in options for s, _ in o[:6]})
    print(f"{len(tois)} TOIs {tois['group'].value_counts().to_dict()}; file lists of {len(need)} sectors", flush=True)
    with ThreadPoolExecutor(4) as pool:
        urls = dict(zip(need, pool.map(lambda s: sector_lc_urls(s, FOLDER / "lists"), need)))

    def one(job):
        r, opts = job
        for s, t0 in opts[:6]:                       # nearest transit first; six tries, then the TOI is left out
            url = urls[s].get((int(r.tic), s))
            if url is None:
                continue
            p = lc_path(r.tic, s, out_dir=FOLDER / "lc")
            if not is_valid_npz(p) and download_lc_url(url, int(r.tic), FOLDER / "lc") is None:
                return dict(toi=r.toi, status="download failed")
            time, flux = load_binned(p, replace(PipelineConfig(), max_nan_frac=0.25))
            near = np.abs(time - t0) < 0.5 * r.duration_days
            if np.isfinite(flux[near]).sum() >= 0.5 * r.duration_days / PipelineConfig().cadence_days:
                return dict(toi=r.toi, status="ok", sector=s, t0=t0)
        return dict(toi=r.toi, status="no 2-minute data of a transit")
    (FOLDER / "lc").mkdir(exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        got = pd.DataFrame(list(pool.map(one, zip(tois.itertuples(), options))))
    out = tois.merge(got, on="toi")
    out.to_csv(FOLDER / "transits.csv", index=False)
    print(out.groupby(["group", "status"]).size().to_string(), flush=True)
    return out


def load_models(pattern: str) -> list:
    import torch
    from transit_hunter.model import build_model
    out = []
    for d in sorted(glob.glob(pattern)):
        ck = torch.load(Path(d) / "model.pt", map_location="cpu")
        m = build_model(ck["model"], **ck["model_kw"])
        m.load_state_dict(ck["state_dict"])
        out.append((Path(d).name, m.eval()))
    if not out:
        raise SystemExit(f"no models: {pattern}")
    return out


def window_logits(models, x: np.ndarray) -> np.ndarray:
    import torch
    with torch.no_grad():
        return np.stack([np.concatenate([m(torch.from_numpy(x[i:i + 256]))["window"].float().numpy()
                                         for i in range(0, len(x), 256)]) for _, m in models])


def build_windows(tr: pd.DataFrame, toi_all: pd.DataFrame, cfg: PipelineConfig):
    """Model inputs: one window per transit, the empty ones, and the empty ones upside down."""
    from transit_hunter.search import invert, render_window
    rows, xs, used = [], [], set()
    lcs = {}
    for r in tr.itertuples():
        path = lc_path(r.tic, int(r.sector), out_dir=FOLDER / "lc")
        time, flux = lcs[path] = lcs[path] if path in lcs else load_binned(path, cfg)
        s = transit_window(time, flux, r.t0, r.duration_days, cfg)
        if s is not None:
            x, sigma = render_window(flux, s, cfg)
            t = time[s + cfg.pad:s + cfg.pad + cfg.window]
            n = int((x[1][np.abs(t - r.t0) < r.duration_days / 2] > 0).sum())
            rows.append(dict(kind="transit", toi=r.toi, tic=r.tic, sector=r.sector, group=r.group, start=s,
                             hours=r.duration_days * 24, snr=expected_snr(r.depth_ppm * 1e-6, r.duration_days, sigma, n), t0=r.t0))
            xs.append(x)
        if path in used:
            continue
        used.add(path)
        up = invert(flux)
        for q in quiet_windows(time, flux, toi_all[toi_all["tic"] == r.tic], cfg):
            for kind, f in (("empty", flux), ("flipped", up)):
                rows.append(dict(kind=kind, tic=r.tic, sector=r.sector, start=q))
                xs.append(render_window(f, q, cfg)[0])
    return pd.DataFrame(rows), np.stack(xs), lcs


def mdwarf_thresholds(cache: str, names: dict) -> dict:
    """Per model, the threshold that 1% of the empty M dwarf test windows pass (saved by 27_star_bootstrap.py)."""
    z = np.load(cache)
    neg = z["y"] < 0.5
    return {n: np.quantile(z[f"scores_{k}"][:, neg], 0.99, axis=1) for n, k in names.items()}


def search_events(tr: pd.DataFrame, lcs: dict, models_dir: str) -> pd.DataFrame:
    """The real search (15 models, stitched steps, event rules of search 2) on every light curve that holds a transit."""
    import torch
    from transit_hunter.search import EventRules, extract_events, load_members, members_pipeline, search_light_curve, _detrend_points
    from transit_hunter.preprocess import detrend, robust_sigma
    members = load_members(models_dir, torch.device("cpu"))
    cfg = members_pipeline(members)
    rules = EventRules(step_thr=0.5, min_dur_min=45.0)
    rows = []
    for path, (time, flux) in lcs.items():
        r = search_light_curve(time, flux, members, torch.device("cpu"), cfg)
        win = pd.DataFrame(dict(start=r["starts"], t_start=r["t_start"], prob_mean=r["prob_mean"], prob_std=r["prob_std"], **r["phys"]))
        rel = detrend(np.asarray(flux, float), _detrend_points(cfg))
        ev = extract_events(time, rel, robust_sigma(rel), r["step_prob"], win, cfg, rules) if len(win) else pd.DataFrame()
        sel = tr[(tr["tic"] == int(path.name[3:].split("_")[0])) & (tr["sector"] == int(path.name.split("_S")[1][:3]))]
        for q in sel.itertuples():
            i = int(np.argmin(np.abs(time - q.t0)))
            hit = ev[(ev["t_start"] <= q.t0 + q.duration_days / 2) & (ev["t_end"] >= q.t0 - q.duration_days / 2)] if len(ev) else ev
            rows.append(dict(toi=q.toi, searched=bool(np.isfinite(r["step_prob"][i])), event_score=float(hit["score"].max()) if len(hit) else 0.0))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="date of the saved ExoFOP table")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--detector")
    ap.add_argument("--astronet")
    ap.add_argument("--mdwarf-scores", default="results/kaggle/2026-12-16/star_bootstrap_run17.npz")
    ap.add_argument("--search-models")
    ap.add_argument("--md")
    a = ap.parse_args(argv)
    if a.download:
        download(a.date)
        return
    tr = pd.read_csv(FOLDER / "transits.csv")
    counts = tr.groupby(["group", "status"]).size()
    tr = tr[tr["status"] == "ok"].reset_index(drop=True)
    cfg = replace(PipelineConfig(), max_nan_frac=0.25)           # as in the search
    toi_all = load_toi_table(CATALOG_DIR / f"exofop_toi_{a.date}.csv")
    rows, x, lcs = build_windows(tr, toi_all, cfg)
    print(rows["kind"].value_counts().to_string(), flush=True)
    durations = default_durations(cfg.cadence_days)
    scores = {"TransitUNet": window_logits(load_models(a.detector), x), "AstroNet": window_logits(load_models(a.astronet), x),
              "Box search": np.array([[box_search(v[0], durations)[0] for v in x]])}
    pos_all, neg = np.flatnonzero(rows["kind"] == "transit"), np.flatnonzero(rows["kind"] == "empty")
    flip = np.flatnonzero(rows["kind"] == "flipped")
    tic, snr, group = rows["tic"].to_numpy(), rows["snr"].to_numpy(), rows["group"].to_numpy()
    clear = pos_all[snr[pos_all] >= FINDABLE_SNR]
    np.savez_compressed(FOLDER / "scores.npz", **{f"scores_{k}": v for k, v in scores.items()})
    rows.to_csv(FOLDER / "windows.csv", index=False)

    out = ["# Known single transits: does the detector find real ones?", "",
           f"AI-assisted (Claude), `scripts/38_known_single_transits.py`, TOI list of {a.date}.", "",
           "Sample (TOI = official TESS candidate; one transit each):", "", "| Group | 2-minute data | TOIs |", "|---|---|---|",
           *[f"| {g} | {s} | {n} |" for (g, s), n in counts.items()], "",
           f"{len(pos_all)} transits in a searchable window, {len(clear)} of them clear (expected strength >= {FINDABLE_SNR:g}); "
           f"{len(neg)} empty windows of the same {len(np.unique(tic))} stars.", ""]
    out += ["## Found when 1% of these stars' empty windows give a false alarm", "",
            "| Method | Clear transits found | 95% range | TransitUNet's lead | 95% range |", "|---|---|---|---|---|"]
    for n, r in recall_table(scores, clear, neg, tic[clear], tic[neg]).items():
        out.append(f"| {n} | {r['recall']:.1%} | {r['lo']:.1%} to {r['hi']:.1%} | " + ("| |" if n == "TransitUNet" else
                   f"{100 * r['diff']:+.1f} points | {100 * r['diff_lo']:+.1f} to {100 * r['diff_hi']:+.1f} |"))
    thr = {n: np.quantile(s[:, neg], 0.99, axis=1) for n, s in scores.items()}
    out += ["", "## By group and by strength (same thresholds)", "", "| Transits | number | " + " | ".join(scores) + " |", "|---" * (2 + len(scores)) + "|"]
    sn = snr[pos_all]
    bins = [(f"strength {lo:g}-{hi:g}" if hi < 1e9 else f"strength > {lo:g}", pos_all[(sn >= lo) & (sn < hi)])
            for lo, hi in ((0, 5), (5, 7), (7, 10), (10, 15), (15, 25), (25, 1e9))]
    bins += [("clear, one transit known", clear[group[clear] == "single"]), ("clear, period >= 27 d", clear[group[clear] == "long"])]
    for name, sel in bins:
        if len(sel):
            out.append(f"| {name} | {len(sel)} | " + " | ".join(f"{np.mean([(s[k][sel] > thr[n][k]).mean() for k in range(len(s))]):.0%}"
                                                             for n, s in scores.items()) + " |")
    md = mdwarf_thresholds(a.mdwarf_scores, {"TransitUNet": "detector+flipped", "AstroNet": "AstroNet norm"})
    out += ["", "## With the thresholds from the M dwarf test set", "", "| Method | Clear transits found | Empty windows that pass (should be 1%) | Flipped windows that pass |", "|---|---|---|---|"]
    for n, t in md.items():
        f = lambda sel: np.mean([(scores[n][k][sel] > t[k]).mean() for k in range(len(t))])
        out.append(f"| {n} | {f(clear):.1%} | {f(neg):.1%} | {f(flip):.1%} |")
    hours = rows["hours"].to_numpy()
    short, long_ = clear[hours[clear] <= TRAINED_HOURS], clear[hours[clear] > TRAINED_HOURS]
    out += ["", "## Added after seeing the result: threshold from the upside-down windows", "",
            "Some of the \"empty\" windows hold strong dips that no catalogue lists, so they are a bad measure of false alarms. Upside-down windows",
            "cannot hold a transit. Threshold: 1% of them pass. The split: 99% of the artificial training transits are shorter than "
            f"{TRAINED_HOURS} hours.", "", "| Clear transits | number | Method | Found | 95% range | TransitUNet's lead | 95% range |", "|---|---|---|---|---|---|---|"]
    for name, sel in (("all", clear), (f"up to {TRAINED_HOURS} h", short), (f"longer than {TRAINED_HOURS} h", long_),
                      (f"up to {TRAINED_HOURS} h, strength 7-10", short[snr[short] < 10])):
        for n, r in recall_table(scores, sel, flip, tic[sel], tic[flip]).items():
            out.append(f"| {name} | {len(sel)} | {n} | {r['recall']:.1%} | {r['lo']:.1%} to {r['hi']:.1%} | " + ("| |" if n == "TransitUNet" else
                       f"{100 * r['diff']:+.1f} points | {100 * r['diff_lo']:+.1f} to {100 * r['diff_hi']:+.1f} |"))
    if a.search_models:
        ev = search_events(tr, lcs, a.search_models)
        ev.to_csv(FOLDER / "search_events.csv", index=False)
        m = rows[rows["kind"] == "transit"].merge(ev, on="toi")
        m = m[m["searched"] & (m["snr"] >= FINDABLE_SNR)]
        out += ["", "## The real search (15 models, event rules of search 2)", "", f"{len(m)} clear transits at searched times.", "",
                f"| Event with a score of at least | All | Up to {TRAINED_HOURS} h | Longer |", "|---|---|---|---|"]
        ok = m["hours"] <= TRAINED_HOURS
        out += [f"| {c:g} | {(m['event_score'] >= c).mean():.1%} | {(m['event_score'][ok] >= c).mean():.1%} | {(m['event_score'][~ok] >= c).mean():.1%} |"
                for c in (0.1, 0.5, 0.9, 0.96)]
    text = "\n".join(out) + "\n"
    print(text)
    if a.md:
        Path(a.md).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
