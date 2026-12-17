# AI-assisted (Claude): do artificial planets survive EVERY check, the pixel checks too? Daily task, 17 Dec 2026.
"""Usage:
    python scripts/47_full_chain_injection.py --stage light     light-curve checks on every injected planet that the searches found
    python scripts/47_full_chain_injection.py --stage pixel     pixel checks on a sample of the survivors (downloads ~45 MB per star)
    python scripts/47_full_chain_injection.py --report <date>   tables -> results/full_chain_<date>.md and the pass curve
Private tables in results/candidates/full_chain/ (they hold star numbers).

Before, the injected planets were checked with their TRUE start and end, and never in the pixels. Here they go the way of a real
candidate: the search finds them (score above the cut of that search), gives its own start and end, and then
scripts/15_candidate_table.py's checks follow in the same order and with the same code. For the pixel checks the same dip is put into
the star's pixel movie (src/transit_hunter/pixel_injection.py).
Not included: checks that need two dips (about 1% and 2% of real pairs are lost there, results/vetting_known_2026-12-13.md) and the look by eye.
"""
import argparse
import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.bursts import add_burst_flag
from transit_hunter.candidates import CANDIDATE_TIERS, add_background, add_centroid, add_dipper, add_source, add_tiers, add_vsx
from transit_hunter.centroid import tpf_path
from transit_hunter.config import DATA, RESULTS_DIR, PipelineConfig
from transit_hunter.dataset import load_binned
from transit_hunter.download import save_npz_atomic
from transit_hunter.pixel_injection import inject_pixels, model_at
from transit_hunter.search import _star_lookup, inject_full, window_starts
from transit_hunter.targets import load_targets
from transit_hunter.vetting import flags_for, vet_event

HERE, PRIV = Path(__file__).resolve().parent, RESULTS_DIR / "candidates" / "full_chain"
CFG, SEED = PipelineConfig(max_nan_frac=0.25), 2026
P = DATA / "processed"
# name: (private search folder, light curves, star list, score cut)
SEARCHES = {"99-108": ("search_2026-12-15", P / "lc", DATA / "catalogs", 0.96),
            "89-98": ("search_2026-12-16_older", P / "lc_older", DATA / "catalogs_older", 0.97),
            "85-88": ("search_2026-12-17_s85_88", P / "lc_s85_88", DATA / "catalogs_s85_88", 0.93)}
SAMPLE_EDGES = [0, 7, 10, 15, 25, np.inf]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(Path(name).stem, HERE / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def found_injections(inj: pd.DataFrame, events: pd.DataFrame, cut: float) -> pd.DataFrame:
    """One row per injected planet that the search found: its best event (score >= cut) that contains the injected mid-time."""
    cols = ["lc_id", "t_start", "t_end", "t_mid", "depth", "score"]
    m = inj.merge(events.loc[events["score"] >= cut, cols].rename(columns={"depth": "event_depth"}), on="lc_id")
    m = m[(m["t_start"] <= m["t0"]) & (m["t_end"] >= m["t0"])]
    return m.sort_values("score", ascending=False).drop_duplicates("lc_id").sort_values("lc_id").reset_index(drop=True)


def injected_curve(path: Path, star, lc_id: int, ref) -> tuple:
    """(time, flux with the dip, flux without) exactly as the search saw them; refuses when the dip is not the same one."""
    time, flux = load_binned(path, CFG)
    new, info = inject_full(time, flux, window_starts(flux, CFG), star, np.random.default_rng([SEED, int(lc_id)]), CFG)
    if not (np.isclose(info["t0"], ref.t0, rtol=1e-9) and np.isclose(info["rp"], ref.rp, rtol=1e-6)):
        raise ValueError(f"light curve {lc_id}: the injected planet differs from the one in the search")
    return time, new, flux


def lc_file(search: str, tic, sector) -> Path:
    return SEARCHES[search][1] / f"TIC{int(tic)}_S{int(sector):03d}_SPOC.npz"


def stage_light() -> pd.DataFrame:
    parts = []
    for name, (folder, _, cat, cut) in SEARCHES.items():
        d = RESULTS_DIR / "candidates" / folder
        inj = pd.read_csv(d / "injections_recovered.csv")
        targets = load_targets(cat / "mdwarf_targets.csv")
        stars, size = _star_lookup(targets), targets.drop_duplicates("tic").set_index("tic")[["radius", "mass", "tmag"]]
        ev = found_injections(inj, pd.read_csv(d / "injected_events.csv"), cut)
        print(f"{name}: {len(inj)} injected, {len(ev)} found at score >= {cut}", flush=True)
        rows = []
        for r in ev.itertuples():
            t, new, _ = injected_curve(lc_file(name, r.tic, r.sector), stars.get(int(r.tic)), r.lc_id, r)
            radius, mass, _ = size.loc[int(r.tic)]
            v = vet_event(t, new, r.t_start, r.t_end, radius, mass)
            rows.append({**v, "flags": ";".join(flags_for(v))})
        ev = ev.join(pd.DataFrame(rows, index=ev.index)).assign(search=name, tmag=size["tmag"].reindex(ev["tic"]).to_numpy())
        ev["passed"] = ev["flags"] == ""
        ev = add_burst_flag(ev, pd.read_csv(d / "events.csv"))   # against the real run: do many stars dip at that moment?
        real = pd.read_csv(d / "events.csv")
        ev["is_eb"] = ev["tic"].isin(set(real.loc[real["is_eb"].astype(bool), "tic"])) if "is_eb" in real else False
        parts.append(ev)
    return pd.concat(parts, ignore_index=True)


def choose_sample(light: pd.DataFrame, per_bin: int, seed: int = 17) -> pd.DataFrame:
    """per_bin survivors of the light-curve checks in each SNR range, at random, one per star."""
    ok = light[light["passed"].astype(bool) & (light["rp_earth"] <= 4)].sample(frac=1, random_state=seed).drop_duplicates("tic")
    b = pd.cut(ok["snr"], SAMPLE_EDGES, right=False, labels=False)
    return pd.concat([g.head(per_bin) for _, g in ok.groupby(b)]).reset_index(drop=True)


def write_movies(sample: pd.DataFrame, paths: dict, out_dir: Path) -> pd.DataFrame:
    """The pixel movies with the dips put in, in the same file format; returns the rows that have one."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stars = {s: _star_lookup(load_targets(SEARCHES[s][2] / "mdwarf_targets.csv")) for s in sample["search"].unique()}
    keep = []
    for i, r in sample.iterrows():
        src, dst = paths.get((int(r.tic), int(r.sector))), tpf_path(r.tic, r.sector, out_dir)
        if src is None:
            continue
        with np.load(src) as z:
            d = {k: z[k] for k in z.files}
        if not np.isfinite(d["target_xy"]).all() or not np.isfinite(r.tmag):
            continue
        if not dst.exists():
            t, new, old = injected_curve(lc_file(r.search, r.tic, r.sector), stars[r.search].get(int(r.tic)), r.lc_id, r)
            d["flux"] = inject_pixels(d["flux"], model_at(d["time"], t, new / old), d["target_xy"], r.tmag)
            save_npz_atomic(dst, **d)
        keep.append(i)
    return sample.loc[keep].reset_index(drop=True)


def stage_pixel(light: pd.DataFrame, per_bin: int, dipper: bool) -> pd.DataFrame:
    from transit_hunter.exofop import add_nearby_flag, crossmatch, fetch_tables, load_ephemerides
    from transit_hunter.neighbours import fetch_neighbours
    from transit_hunter.vsx import lookup, star_verdicts
    cen, bkg, src, nbs = (_script(n) for n in ("17_centroid_check.py", "36_background_check.py", "22_source_star.py", "13_neighbour_check.py"))
    sample = choose_sample(light, per_bin)
    sample["duration_h"] = (sample["t_end"] - sample["t_start"]) * 24    # of the event, as in a search table
    movies = DATA / "processed" / "tpf_injected"
    ev = write_movies(sample, cen.fetch_tpfs(zip(sample["tic"], sample["sector"])), movies)
    print(f"{len(ev)} of {len(sample)} have a pixel movie", flush=True)
    paths = {(int(t), int(s)): tpf_path(t, s, movies) for t, s in zip(ev["tic"], ev["sector"])}
    ev = add_centroid(ev, cen.centroid_table(ev, paths, 5.0))          # the same limits as scripts/15_candidate_table.py
    ev = add_background(ev, bkg.background_table(ev, movies))
    ev.to_csv(PRIV / "pixel_partial.csv", index=False)
    print("stars nearby, ExoFOP, VSX ...", flush=True)
    ev["blend_depth"] = np.where(ev["local_depth"] > 0, ev["local_depth"], ev["event_depth"])
    near = fetch_neighbours(ev["tic"].unique(), nbs.CACHE)
    ev = nbs.add_settings(ev, near, "blend_depth")
    toi, ctoi = fetch_tables(pd.Timestamp.now().strftime("%Y-%m-%d"))
    tables = [load_ephemerides(toi, "toi"), load_ephemerides(ctoi, "ctoi")]
    ev = add_nearby_flag(crossmatch(ev, *tables), near, tables)
    ev = add_vsx(ev, star_verdicts(lookup(ev["tic"].unique(), _script("32_vsx_check.py").CACHE)))
    ev.to_csv(PRIV / "pixel_partial.csv", index=False)
    print("which star ...", flush=True)
    src.TPF_DIR = movies
    ok = add_tiers(ev)
    found, _ = src.run(ok[ok["tier"].isin(CANDIDATE_TIERS)], ev.set_index("tic")["tmag"].to_dict())
    if len(found):
        ev = add_source(ev, found)
    ev.to_csv(PRIV / "pixel_partial.csv", index=False)
    if dipper:
        print("irregular fading in other sectors ...", flush=True)
        dip = _script("25_dipper_check.py")
        ok = add_tiers(ev)
        ev = add_dipper(ev, dip.star_summary(dip.run(ok.loc[ok["tier"].isin(CANDIDATE_TIERS), "tic"].unique())))
    shutil.rmtree(movies)                                              # ~6 MB per star, easy to make again
    return add_tiers(ev)


def wilson(k: int, n: int, z: float = 1.0) -> tuple[float, float]:
    """68% range of a share k / n."""
    if n == 0:
        return np.nan, np.nan
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def flag_share(df: pd.DataFrame) -> pd.Series:
    return df["flags"].fillna("").str.split(";").explode().replace("", np.nan).dropna().value_counts() / max(len(df), 1)


def pass_curve(light: pd.DataFrame, pixel: pd.DataFrame, edges=SAMPLE_EDGES) -> pd.DataFrame:
    """Share that passes the light-curve checks, of those the pixel and catalogue checks, and both, per SNR range (up to 4 Earth radii)."""
    light, rows = light[light["rp_earth"] <= 4], []
    for lo, hi in zip(edges, edges[1:]):
        a, b = (d[(d["snr"] >= lo) & (d["snr"] < hi)] for d in (light, pixel))
        ka, kb = int((a["passed"].astype(bool) & ~a["is_eb"].astype(bool)).sum()), int(b["tier"].isin(CANDIDATE_TIERS).sum())
        pa, pb = (k / n if n else np.nan for k, n in ((ka, len(a)), (kb, len(b))))
        rows.append(dict(snr_lo=lo, snr_hi=hi, n_light=len(a), light=pa, n_pixel=len(b), k_pixel=kb, pixel=pb, both=pa * pb))
    return pd.DataFrame(rows)


def spot_ratio(df: pd.DataFrame) -> pd.Series:
    """Strength of the dip in the pixels / strength in the light curve, for the dips that could be measured."""
    ok = df[df["cen_snr"].notna() & (df["local_snr"] >= 5)]
    return ok["cen_snr"] / ok["local_snr"]


def report(light: pd.DataFrame, pixel: pd.DataFrame, known: pd.DataFrame, date: str) -> tuple[str, pd.DataFrame]:
    c = pass_curve(light, pixel)
    pct = lambda v: f"{100 * v:.0f}%"
    n = len(pixel)
    kn = known[(known["group"] == "planet") & known["cen_status"].ne("no_data")]
    lines = [f"# Do artificial planets survive every check? - {date}", "",
             "AI-assisted (Claude), daily task. Script: `scripts/47_full_chain_injection.py`; the dips in the pixels: `src/transit_hunter/pixel_injection.py`. Counts only.", "",
             f"{len(light):,} artificial planets that the three big searches found above their score cut went through the light-curve checks, with the start and "
             f"end that the search gave them. {n} of the survivors up to 4 Earth radii (one per star, about the same number per signal-to-noise range) then went through "
             "the pixel and catalogue checks, with the same dip put into the pixels.", "",
             "## Share that passes", "", "| SNR | light-curve checks | pixel and catalogue checks | all (68% range of the pixel part) |", "|---|---|---|---|"]
    for r in c.itertuples():
        lo, hi = wilson(r.k_pixel, r.n_pixel)
        lines.append(f"| {r.snr_lo:g}-{r.snr_hi:g} | {pct(r.light)} of {r.n_light} | {pct(r.pixel)} of {r.n_pixel} | **{pct(r.both)}** ({pct(r.light * lo)}-{pct(r.light * hi)}) |")
    small = light[light["rp_earth"] <= 4]
    lines += ["", "## Which checks throw planets away", "", "| check | planets flagged | of |", "|---|---|---|"]
    lines += [f"| `{k}` (light curve) | {100 * v:.1f}% | {len(small):,} |" for k, v in flag_share(small).items()]
    lines += [f"| `{k}` (pixels, catalogues) | {100 * v:.1f}% | {n} |" for k, v in flag_share(pixel).items()]
    lines += ["", "## What the pixels say about planets that are really there", "", "| centroid test | dips | share |", "|---|---|---|"]
    lines += [f"| {k.replace('_', ' ')} | {v} | {pct(v / n)} |" for k, v in pixel["cen_status"].value_counts().items()]
    cand = pixel[pixel["tier"].isin(CANDIDATE_TIERS)]
    counts = cand["cautions"].fillna("").str.split(";").explode().replace("", "(none)").value_counts()
    lines += ["", f"Cautions on the {len(cand)} that pass (they reject nothing): " + ", ".join(f"`{k}` {v}" for k, v in counts.items()) + ".",
              "", "## Are the dips in the pixels realistic?", "",
              "Strength of the dip in the pixels divided by its strength in the light curve (median, 16%-84%):", ""]
    for name, d in (("artificial planets", pixel), ("transits of confirmed planets", kn)):
        q = spot_ratio(d).quantile([0.5, 0.16, 0.84])
        lines.append(f"- {name}: {q[0.5]:.2f} ({q[0.16]:.2f}-{q[0.84]:.2f}), {len(spot_ratio(d))} dips")
    return "\n".join(lines) + "\n", c


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["light", "pixel"])
    ap.add_argument("--report", metavar="DATE")
    ap.add_argument("--known", type=Path, default=RESULTS_DIR / "candidates" / "centroid_known_2026-12-15.csv")
    ap.add_argument("--per-bin", type=int, default=45)
    ap.add_argument("--no-dipper", action="store_true")
    a = ap.parse_args(argv)
    PRIV.mkdir(parents=True, exist_ok=True)
    if a.report:
        text, curve = report(pd.read_csv(PRIV / "light.csv"), pd.read_csv(PRIV / "pixel.csv"), pd.read_csv(a.known), a.report)
        curve.to_csv(PRIV / "pass_curve.csv", index=False)
        (RESULTS_DIR / f"full_chain_{a.report}.md").write_text(text, encoding="utf-8")
        print(text)
        return
    if not a.stage:
        ap.error("give --stage or --report")
    if a.stage == "light":
        df = stage_light()
        df.to_csv(PRIV / "light.csv", index=False)
    else:
        df = stage_pixel(pd.read_csv(PRIV / "light.csv", keep_default_na=True), a.per_bin, not a.no_dipper)
        df.to_csv(PRIV / "pixel.csv", index=False)
        print(df["tier"].value_counts().to_string(), "\n", df["cen_status"].value_counts().to_string())
    print(flag_share(df).round(3).to_string())


if __name__ == "__main__":
    main()
