# AI-assisted (Claude): a blind test of the look by eye. Daily task, 17 Dec 2026.
"""Usage:
    python scripts/48_blind_look.py --make [--n 20]     draws --n artificial planets and --n upside-down noise dips, mixed, without names
    python scripts/48_blind_look.py --score <answers.csv> [--md <file>]
The last step of the vetting is a look at pictures. Does that look throw planets away? Both kinds passed all automatic light-curve and pixel checks:
  planet  an artificial planet that the search found (scripts/47_full_chain_injection.py), dip put into the pixels too
  noise   a dip that the search found in an upside-down light curve; the pixel movie is turned upside down as well
Whoever looks gets pictures case_01.png ... and writes answers.csv: case,verdict (keep / unclear / reject),reason. The key (key.csv) is kept in another folder.
Private folder: results/candidates/full_chain/blind/ (pictures) and results/candidates/full_chain/blind_key/.
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.centroid import tpf_path
from transit_hunter.config import DATA, RESULTS_DIR
from transit_hunter.download import save_npz_atomic
from transit_hunter.search import _star_lookup, invert
from transit_hunter.targets import load_targets
from transit_hunter.vetting_sheet import event_sheet

HERE = Path(__file__).resolve().parent
VERDICTS = ["keep", "unclear", "reject"]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(Path(name).stem, HERE / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def flipped_events(chain) -> pd.DataFrame:
    """Upside-down events of the big searches that pass the light-curve checks, one per star."""
    parts = []
    for name, (folder, _, cat, cut) in chain.SEARCHES.items():
        f = pd.read_csv(RESULTS_DIR / "candidates" / folder / "vetted_flipped.csv")
        tmag = load_targets(cat / "mdwarf_targets.csv").drop_duplicates("tic").set_index("tic")["tmag"]
        f = f[(f["score"] >= cut) & f["passed"].astype(bool)]
        parts.append(f.assign(search=name, tmag=tmag.reindex(f["tic"]).to_numpy()))
    return pd.concat(parts, ignore_index=True).sample(frac=1, random_state=5).drop_duplicates("tic").reset_index(drop=True)


def flip_movie(flux) -> np.ndarray:
    """Every pixel upside down around its own median: the noise stays, dips become bumps."""
    return 2 * np.nanmedian(flux, axis=0, keepdims=True) - flux


def light_curve_picture(t, f, r, out: Path) -> None:
    """The whole sector and three days around the dip, 10-minute points."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(11, 5))
    rel = (f / np.nanmedian(f) - 1) * 1e3
    for ax, w in zip(axes, (np.inf, 1.5)):
        m = np.abs(t - (r.t_start + r.t_end) / 2) <= w
        ax.plot(t[m], rel[m], ".", ms=3 if w > 2 else 5, color="0.3")
        ax.axvspan(r.t_start, r.t_end, color="tab:orange", alpha=0.25, lw=0)
        ax.set_ylabel("brightness - 1 (ppt)")
    axes[1].set_xlabel("days")
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


def make(n: int, n_try: int) -> None:
    chain, cen, bkg = _script("47_full_chain_injection.py"), _script("17_centroid_check.py"), _script("36_background_check.py")
    from transit_hunter.candidates import CANDIDATE_TIERS
    pics, key_dir, movies = chain.PRIV / "blind", chain.PRIV / "blind_key", DATA / "processed" / "tpf_blind"
    for d in (pics, key_dir, movies):
        d.mkdir(parents=True, exist_ok=True)
    flips = flipped_events(chain).head(n_try)
    paths = cen.fetch_tpfs(zip(flips["tic"], flips["sector"]))
    flips = flips[[paths[(int(a), int(b))] is not None for a, b in zip(flips["tic"], flips["sector"])]].reset_index(drop=True)
    for r in flips.itertuples():
        with np.load(paths[(int(r.tic), int(r.sector))]) as z:
            d = {k: z[k] for k in z.files}
        d["flux"] = flip_movie(d["flux"])
        save_npz_atomic(tpf_path(r.tic, r.sector, movies), **d)
    here = {(int(a), int(b)): tpf_path(a, b, movies) for a, b in zip(flips["tic"], flips["sector"])}
    flips = bkg.background_table(cen.centroid_table(flips, here, 5.0), movies)
    ok = (flips["cen_status"] != "off_target") & (flips["bkg_status"] != "background")
    print(f"upside-down events: {len(flips)} with pixels, {int(ok.sum())} pass the pixel checks")
    flips.to_csv(key_dir / "flipped_pixels.csv", index=False)
    noise = flips[ok].head(n)
    px = pd.read_csv(chain.PRIV / "pixel.csv")
    px = px[px["tier"].isin(CANDIDATE_TIERS) & ~px["tic"].isin(noise["tic"])]
    # the same strength as the noise dips: for each noise dip the unused planet with the closest local SNR
    take = []
    for s in noise["local_snr"]:
        left = px.drop(index=take)
        take.append((np.log(left["local_snr"]) - np.log(s)).abs().idxmin())
    planets = px.loc[take].reset_index(drop=True)
    chain.write_movies(planets, {(int(a), int(b)): tpf_path(a, b, cen.TPF_DIR) for a, b in zip(planets["tic"], planets["sector"])}, movies)
    both = pd.concat([planets.assign(truth="planet"), noise.assign(truth="noise")], ignore_index=True)
    both = both.sample(frac=1, random_state=int(np.random.default_rng().integers(1 << 30))).reset_index(drop=True)
    stars = {s: _star_lookup(load_targets(chain.SEARCHES[s][2] / "mdwarf_targets.csv")) for s in both["search"].unique()}
    from transit_hunter.dataset import load_binned
    for i, r in enumerate(both.itertuples(), 1):
        f = chain.lc_file(r.search, r.tic, r.sector)
        if r.truth == "planet":
            t, lc, _ = chain.injected_curve(f, stars[r.search].get(int(r.tic)), int(r.lc_id), r)
        else:
            t, lc = load_binned(f, chain.CFG)
            lc = invert(lc)
        light_curve_picture(t, lc, r, pics / f"case_{i:02d}_light.png")
        with np.load(tpf_path(r.tic, r.sector, movies)) as z:
            event_sheet(z["time"], z["flux"], z["aperture"], z["target_xy"], r.t_start, r.t_end, pics / f"case_{i:02d}_pixels.png",
                        f"case {i:02d}   Tmag {r.tmag:.1f}   depth {r.local_depth:.4f}   local SNR {r.local_snr:.1f}   about {r.radius_earth:.1f} Earth radii",
                        f"centroid: {r.cen_status}  spot SNR {r.cen_snr:.1f}  offset {r.cen_offset_pix:.2f} pix = {r.cen_offset_sigma:.1f} sigma")
    both.insert(0, "case", np.arange(1, len(both) + 1))
    both[["case", "truth", "tic", "sector", "search", "snr", "local_snr", "score", "cen_status", "cen_snr"]].to_csv(key_dir / "key.csv", index=False)
    import shutil
    shutil.rmtree(movies)
    print(f"{len(both)} cases in {pics}")


def score(key: pd.DataFrame, answers: pd.DataFrame) -> pd.DataFrame:
    """Rows: planet / noise; columns: how many were kept, unclear, rejected."""
    m = key.merge(answers[["case", "verdict"]], on="case", how="left", validate="one_to_one")
    if m["verdict"].isna().any() or not m["verdict"].isin(VERDICTS).all():
        raise ValueError("every case needs one verdict: keep, unclear or reject")
    return pd.crosstab(m["truth"], m["verdict"]).reindex(index=["planet", "noise"], columns=VERDICTS, fill_value=0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--try", dest="n_try", type=int, default=45)
    ap.add_argument("--score", type=Path)
    a = ap.parse_args(argv)
    if a.make:
        make(a.n, a.n_try)
    elif a.score:
        key = pd.read_csv(RESULTS_DIR / "candidates" / "full_chain" / "blind_key" / "key.csv")
        print(score(key, pd.read_csv(a.score)).to_string())


if __name__ == "__main__":
    main()
