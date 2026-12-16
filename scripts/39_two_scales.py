# AI-assisted (Claude): does a second look at 20 minutes per point find the long transits that the networks miss? 16 Dec 2026.
"""Usage (CPU, no training; needs the light curves of script 38):
    python scripts/39_two_scales.py --date 2026-12-16 --detector "<runs>" --astronet "<runs>" --md results/two_scales_2026-12-16.md

Two samples, the same networks, the same counting:
  real    the 272 clear real single transits of script 38 (mostly Sun-like stars); noise = their empty windows upside down
  M dwarf one artificial transit in one light curve of every test star (recipe of search 2); noise = the same light curves upside down
Rules, written before any score was computed:
  - Budget: as many false-alarm windows as 1% of the fine windows. "Both looks" gets half of it per look.
  - The second look is recommended only if more real transits above 9.2 h are found (95% range of the gain above zero) AND the recall on
    M dwarfs falls by at most 1 point.
  - Second question, only for information: do the detector and AstroNet together (mean of their standardized scores) beat two copies of
    the detector? Two networks of one kind are the fair comparison, because averaging helps by itself.
"""
import argparse
import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from transit_hunter.config import CATALOG_DIR, DATA, LC_DIR, PipelineConfig
from transit_hunter.dataset import load_binned, tic_of
from transit_hunter.download import lc_path
from transit_hunter.known_transits import expected_snr, transit_window
from transit_hunter.metrics import FINDABLE_SNR
from transit_hunter.search import _star_lookup, inject_full, invert, render_window, window_starts
from transit_hunter.two_scales import coarse_config, found, rebin


def _script(name: str):
    p = Path(__file__).resolve().parent / name
    spec = importlib.util.spec_from_file_location(p.stem, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s38 = _script("38_known_single_transits.py")
FINE = replace(PipelineConfig(), max_nan_frac=0.25)
COARSE = coarse_config(FINE)
SCALES = {"fine": FINE, "coarse": COARSE}


class Sample:
    """Model inputs of one sample: for each transit a fine window and, if there is one, a coarse window; and every window of the
    same light curves upside down. (Script 38 used only the empty windows; a coarse window is so long that most light curves with a
    transit have no empty one. Upside down a transit is a bump, so it cannot count as a correct find.)"""

    def __init__(self):
        self.pos, self.x = [], {"fine": [], "coarse": []}
        self.noise, self.noise_tic = {"fine": [], "coarse": []}, {"fine": [], "coarse": []}

    def add_noise(self, time, flux, tic):
        for name, cfg in SCALES.items():
            f = flux if name == "fine" else rebin(time, flux)[1]
            up = invert(f)
            for q in window_starts(f, cfg):
                self.noise[name].append(render_window(up, q, cfg)[0])
                self.noise_tic[name].append(tic)

    def add_transit(self, time, flux, t0, duration, tic, snr=None, depth=None) -> bool:
        s = transit_window(time, flux, t0, duration, FINE)
        if s is None:
            return False
        x, sigma = render_window(flux, s, FINE)
        if snr is None:
            t = time[s + FINE.pad:s + FINE.pad + FINE.window]
            snr = expected_snr(depth, duration, sigma, int((x[1][np.abs(t - t0) < duration / 2] > 0).sum()))
        if snr < FINDABLE_SNR:
            return False
        t2, f2 = rebin(time, flux)
        s2 = transit_window(t2, f2, t0, duration, COARSE)
        self.x["fine"].append(x)
        self.x["coarse"].append(np.zeros_like(x) if s2 is None else render_window(f2, s2, COARSE)[0])
        self.pos.append(dict(tic=tic, hours=duration * 24, snr=snr, has_coarse=s2 is not None))
        return True


def real_sample() -> Sample:
    out = Sample()
    tr = pd.read_csv(s38.FOLDER / "transits.csv")
    done = set()
    for r in tr[tr["status"] == "ok"].itertuples():
        path = lc_path(r.tic, int(r.sector), out_dir=s38.FOLDER / "lc")
        time, flux = load_binned(path, FINE)
        out.add_transit(time, flux, r.t0, r.duration_days, r.tic, depth=r.depth_ppm * 1e-6)
        if path not in done:
            done.add(path)
            out.add_noise(time, flux, r.tic)
    return out


def mdwarf_sample(max_files: int = 0) -> Sample:
    """One artificial transit in every clean test light curve (the networks never trained on these stars)."""
    from transit_hunter.targets import load_targets
    from transit_hunter.train import load_splits
    out = Sample()
    stars = _star_lookup(load_targets(CATALOG_DIR / "mdwarf_targets.csv"))
    rng = np.random.default_rng(39)
    done = set()
    paths = load_splits(LC_DIR, CATALOG_DIR)[0]["test"]
    for path in paths[:max_files or None]:
        time, flux = load_binned(path, FINE)
        starts = window_starts(flux, FINE)
        if not len(starts):
            continue
        tic = tic_of(path)
        new, info = inject_full(time, flux, starts, stars.get(tic), rng, FINE)
        out.add_transit(time, new, info["t0"], info["duration"], tic, snr=info["snr"])
        if tic not in done:                         # one light curve per star is enough noise
            done.add(tic)
            out.add_noise(time, flux, tic)
    return out


def score(sample: Sample, models: dict) -> dict:
    out = {}
    for net, pattern in models.items():
        members = s38.load_models(pattern)
        for scale in SCALES:
            p = s38.window_logits(members, np.stack(sample.x[scale])).astype(float)
            if scale == "coarse":
                p[:, ~np.array([r["has_coarse"] for r in sample.pos])] = -np.inf
            out[net, scale, "pos"] = p
            out[net, scale, "noise"] = s38.window_logits(members, np.stack(sample.noise[scale])).astype(float)
            print(net, scale, "scored", flush=True)
    return out


def recalls(sc: dict, net: str, sel, wp, wf, wc, pick) -> np.ndarray:
    """Recall of the transits `sel` with the fine look, the coarse look and both; weights = how often each star was drawn."""
    budget = 0.01 * wf.sum()
    rows = []
    for k in pick:
        f = found(sc[net, "fine", "pos"][k][sel], sc[net, "coarse", "pos"][k][sel], sc[net, "fine", "noise"][k],
                  sc[net, "coarse", "noise"][k], budget, wf, wc)
        rows.append([(wp * f[n]).sum() / max(wp.sum(), 1) for n in ("fine", "coarse", "both")])
    return np.mean(rows, 0)


def report(sample: Sample, sc: dict, nets, groups: dict, n_boot: int) -> tuple[list[str], dict]:
    tic = np.array([r["tic"] for r in sample.pos])
    nf, nc = np.array(sample.noise_tic["fine"]), np.array(sample.noise_tic["coarse"])
    stars, idx = np.unique(np.r_[tic, nf, nc], return_inverse=True)
    ip, jf, jc = np.split(idx, [len(tic), len(tic) + len(nf)])
    lines = ["| Transits | number | Network | Fine look (as now) | Coarse look only | Both looks | Both minus fine | 95% range |", "|---" * 8 + "|"]
    res = {}
    for net in nets:
        n_seeds = len(sc[net, "fine", "pos"])
        for g, sel in groups.items():
            one = np.ones(len(stars))
            base = recalls(sc, net, sel, one[ip[sel]], one[jf], one[jc], range(n_seeds))
            rng = np.random.default_rng(0)
            d = []
            for _ in range(n_boot):
                w = np.bincount(rng.integers(0, len(stars), len(stars)), minlength=len(stars)).astype(float)
                r = recalls(sc, net, sel, w[ip[sel]], w[jf], w[jc], rng.integers(0, n_seeds, n_seeds))
                d.append(r[2] - r[0])
            lo, hi = np.percentile(d, [2.5, 97.5])
            res[net, g] = dict(base=base, gain=base[2] - base[0], lo=lo, hi=hi)
            lines.append(f"| {g} | {len(sel)} | {net} | {base[0]:.1%} | {base[1]:.1%} | {base[2]:.1%} | "
                         f"{100 * (base[2] - base[0]):+.1f} points | {100 * lo:+.1f} to {100 * hi:+.1f} |")
    return lines, res


def together(sc: dict, groups: dict, a: str, b: str) -> list[str]:
    """Fine look only: mean of two networks' scores, each divided by its spread on the noise windows (so neither dominates)."""
    z = {}
    for net in (a, b):
        p, n = sc[net, "fine", "pos"], sc[net, "fine", "noise"]
        m, s = n.mean(1, keepdims=True), n.std(1, keepdims=True)
        z[net] = ((p - m) / s, (n - m) / s)
    k = len(z[a][0])
    pairs = {f"two copies of {a}": [(a, i, a, j) for i in range(k) for j in range(i)],
             f"two copies of {b}": [(b, i, b, j) for i in range(k) for j in range(i)],
             f"{a} + {b}": [(a, i, b, j) for i in range(k) for j in range(k)]}
    lines = ["| Pair | " + " | ".join(groups) + " |", "|---" * (1 + len(groups)) + "|"]
    for name, ps in pairs.items():
        r = []
        for m, i, q, j in ps:
            pos, noise = z[m][0][i] + z[q][0][j], z[m][1][i] + z[q][1][j]
            thr = np.quantile(noise, 0.99)
            r.append([(pos[sel] > thr).mean() for sel in groups.values()])
        lines.append(f"| {name} | " + " | ".join(f"{v:.1%}" for v in np.mean(r, 0)) + " |")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--detector", required=True)
    ap.add_argument("--astronet", required=True)
    ap.add_argument("--md")
    ap.add_argument("--max-files", type=int, default=0, help="M dwarf light curves (0 = all), for a quick trial")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args(argv)
    nets = {"TransitUNet": a.detector, "AstroNet": a.astronet}
    out = ["# A second, coarser look for long transits", "", f"AI-assisted (Claude), `scripts/39_two_scales.py`, {a.date}. No new training.", ""]
    for title, sample in (("Real known single transits", real_sample()), ("Artificial transits, M dwarf test stars", mdwarf_sample(a.max_files))):
        hours = np.array([r["hours"] for r in sample.pos])
        n2 = int(sum(r["has_coarse"] for r in sample.pos))
        print(title, len(hours), "transits", {k: len(v) for k, v in sample.noise.items()}, flush=True)
        sc = score(sample, nets)
        np.savez_compressed(DATA / "processed" / "known_transits" / f"two_scales_{'real' if 'Real' in title else 'mdwarf'}.npz", hours=hours,
                            snr=[r["snr"] for r in sample.pos], tic=[r["tic"] for r in sample.pos],
                            **{"_".join(k): v for k, v in sc.items()})
        every = np.arange(len(hours))
        groups = {"all": every, f"up to {s38.TRAINED_HOURS} h": every[hours <= s38.TRAINED_HOURS],
                  f"longer than {s38.TRAINED_HOURS} h": every[hours > s38.TRAINED_HOURS]}
        groups = {k: v for k, v in groups.items() if len(v)}
        lines, _ = report(sample, sc, nets, groups, a.n_boot)
        out += [f"## {title}", "", f"{len(hours)} clear transits (strength >= {FINDABLE_SNR:g}), {n2} of them also fit in a coarse window; noise: "
                f"{len(sample.noise['fine'])} fine and {len(sample.noise['coarse'])} coarse windows upside down.", "", *lines, "",
                "Both networks together (fine look, 1% of the upside-down windows pass):", "", *together(sc, groups, *nets), ""]
    text = "\n".join(out) + "\n"
    print(text)
    if a.md:
        Path(a.md).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
