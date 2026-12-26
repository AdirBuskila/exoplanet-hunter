# AI-assisted (Claude): the figures of the final report, notebook, README and video, all from saved results. 21 Dec 2026.
"""Five figures, drawn from one small public file (no star names in it):
  recovery_by_snr    how many artificial transits each method finds, by strength of the dip
  every_training     every single training as one dot: which part of the network helps, and our lead over AstroNet
  upside_down        false alarms on upside-down light curves, before and after training with them
  planet_size        depth of real known transits: the physics head before and after its repair
  expected_vs_found  planets we expected against planets we found

`--collect` reads the raw results (git-ignored run folders and caches, only on Adir's PC) and writes
results/figures_data.json; without it the figures are drawn again from that file, which works on any clone.

Usage (seconds):
    python scripts/53_report_figures.py --collect
    python scripts/53_report_figures.py
"""
import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np

from transit_hunter.config import DATA, ROOT
from transit_hunter.metrics import FINDABLE_SNR

DATA_FILE = ROOT / "results" / "figures_data.json"
OUT = ROOT / "docs" / "img" / "results"
KAGGLE = ROOT / "results" / "kaggle"
MAX_HOURS = 9.2        # the length that 99% of the training transits stay below (script 42)

# label, run folders, colour group. "plain": trained without upside-down noise; "final": with it, like the networks of the search.
RUNS = {
    "plain": [("Chosen network", "2026-12-02/outputs/unet_detloc_s?", "ours"),
              ("No physics head", ["2026-11-29/outputs/unet_no_physics", "2026-11-30/outputs/unet_no_physics_s?"], "ours"),
              ("Physics head trained jointly", ["2026-11-29/run2/outputs/unet_full_s0", "2026-11-29/outputs/unet_full_s?"], "ours"),
              ("No transformer", "2026-12-15/outputs/unet_detloc_notrans_s?", "ours"),
              ("No transformer, same size", "2026-12-15/outputs/unet_detloc_notrans_wide_s?", "ours"),
              ("No redraw loss", "2026-12-15/outputs/unet_detloc_norecon_s?", "ours"),
              ("No flares, spots, reversal", "2026-12-15/outputs/unet_detloc_noaug_s?", "ours"),
              ("AstroNet", "2026-12-02/outputs/astronet_fp32_e40_s?", "astronet")],
    "final": [("TransitUNet", "2026-12-15/outputs/unet_detloc_inv_s?", "ours"),
              ("TransitUNet, repaired size head", "2026-12-19/outputs/unet_detloc_noise_s?", "ours"),
              ("AstroNet", "2026-12-15/outputs/astronet_inv_s?", "astronet"),
              ("AstroNet, He weights", "2026-12-16/outputs/astronet_he_inv_s?", "astronet"),
              ("AstroNet, batch norm", "2026-12-16/outputs/astronet_norm_inv_s?", "astronet")],
}
YIELDS = [("Sectors 99-108", "2026-12-17_all_checks_s99_108", 1), ("Sectors 89-98", "2026-12-17_all_checks_s89_98", 0),
          ("Sectors 85-88", "2026-12-17_all_checks_s85_88", 0), ("Sectors 79-84", "2026-12-20_all_checks_s79_84", 0),
          ("Sectors 76-78", "2026-12-22_all_checks_s76_78", 0), ("Sectors 73-75", "2026-12-22_all_checks_s73_75", 0),
          ("Sectors 28-30", "2026-12-23_all_checks_s28_30", 0), ("Sectors 25-27", "2026-12-23_all_checks_s25_27", 1),
          ("Sectors 31-36", "2026-12-26_all_checks_s31_36", 0)]   # last: new dips "keep" by eye
# AI-assisted (Claude), 24 Dec 2026: a dip that turned out to be a listed object only after its yield report was written (results/literature_2026-12-24.md).
KNOWN_LATER = {"Sectors 79-84": 1}
SEARCHES = [("First search", "search_2026-12-09.md"), ("After training with them", "search_2026-12-15.md")]


# ---------------------------------------------------------------- collect
def read_runs(patterns) -> list[dict]:
    folders = sorted(f for p in ([patterns] if isinstance(patterns, str) else patterns) for f in glob.glob(str(KAGGLE / p)))
    if not folders:
        raise SystemExit(f"no runs match {patterns}")
    return [json.loads((Path(f) / "metrics.json").read_text()) for f in folders]


def strong_alarms(text: str, score: str = "0.900") -> tuple[int, int]:
    """(upside-down, real) events of clean stars at this score, from a search report: the false-alarm table comes first."""
    n = [int(m) for m in re.findall(rf"^\| clean \| {re.escape(score)} \| (\d+) \|", text, flags=re.M)]
    if len(n) != 2:
        raise ValueError(f"expected two rows for clean stars at score {score}, found {len(n)}")
    return n[0], n[1]


def one_or_two(text: str) -> tuple[float, int]:
    """(expected planets with one or two transits, known ones found) at the search's own cut, from an expected-yield report."""
    part = text.split("One or two transits (what this project looks for)")[1]
    m = re.search(r"^\| 0\.\d+ \| ([\d.]+) \([^)]*\) \| (\d+) \|", part, flags=re.M)
    return float(m.group(1)), int(m.group(2))


def chance_of_so_few(expected: float, found: int, rate_error: float = 0.14) -> tuple[float, float]:
    """How often luck alone gives `found` planets or fewer when `expected` is the true average (Poisson), and the same when the
    average itself is uncertain by `rate_error` (log-normal: the 14% error of the planet frequencies)."""
    from scipy.stats import norm, poisson
    x = norm.ppf((np.arange(4000) + 0.5) / 4000)
    return float(poisson.cdf(found, expected)), float(poisson.cdf(found, expected * np.exp(rate_error * x)).mean())


def flipped_rates(text: str) -> list[dict]:
    """Mean and range of the upside-down windows that pass, from the table "Detector | AstroNet | ... + flipped" of the results file.
    (The runs without upside-down training were scored for this afterwards, so their run folders do not hold the numbers.)"""
    line = re.search(r"^\| Flipped noise windows that pass \|(.*\(.*)\|$", text, flags=re.M).group(1)
    cells = [[float(v) for v in re.findall(r"[\d.]+", c)] for c in line.split("|")]
    names = [("TransitUNet, before", "ours"), ("AstroNet, before", "astronet"), ("TransitUNet, after", "ours"), ("AstroNet, after", "astronet")]
    if [len(c) for c in cells] != [3] * 4:
        raise ValueError(f"unexpected table row: {line}")
    return [dict(label=n, kind=k, mean=c[0], low=c[1], high=c[2]) for (n, k), c in zip(names, cells)]


def collect() -> dict:
    d = {"note": "AI-assisted (Claude). Written by scripts/53_report_figures.py --collect; drawn by the same script."}
    d["trainings"] = {}
    for part, rows in RUNS.items():
        d["trainings"][part] = []
        for label, patterns, kind in rows:
            runs = read_runs(patterns)
            d["trainings"][part].append(dict(label=label, kind=kind, recall=[round(r["test"]["recall_at_1pct_fpr_findable"], 4) for r in runs]))
    by_snr = {}
    for name, patterns in (("ours", "2026-12-15/outputs/unet_detloc_inv_s?"), ("astronet", "2026-12-16/outputs/astronet_norm_inv_s?")):
        by_snr[name] = [[round(b["recovered"], 4) for b in r["test"]["completeness_by_snr"]] for r in read_runs(patterns)]
    from transit_hunter.demo import RECOVERY_BY_SNR
    d["recovery"] = dict(bins=list(RECOVERY_BY_SNR["snr"]), **by_snr, box=[float(v) for v in RECOVERY_BY_SNR["box_search"]])
    d["alarms"] = [dict(zip(("search", "upside_down", "real"), (name, *strong_alarms((ROOT / "results" / f).read_text(encoding="utf-8"))))) for name, f in SEARCHES]
    d["flipped_windows"] = flipped_rates((ROOT / "results" / "model_results_2026-11-29.md").read_text(encoding="utf-8"))
    d["depth"] = {}
    for name, f in (("before", "physics_check.npz"), ("after", "physics_check_unet_detloc_noise_s.npz")):
        c = np.load(DATA / "processed" / f)
        sel = (c["real_snr"] >= FINDABLE_SNR) & (c["real_dur"] * 24 <= MAX_HOURS)
        err = np.median(np.abs(c["real_head_depth"][:, sel] / c["real_depth"][sel] - 1), axis=1).mean()     # as in script 42's report
        d["depth"][name] = dict(true_ppt=[round(float(v), 3) for v in 1000 * c["real_depth"][sel]],
                                head_ppt=[round(float(v), 3) for v in 1000 * np.median(c["real_head_depth"][:, sel], axis=0)], typical_error=round(float(err), 4))
    d["yield"] = []
    for label, f, new in YIELDS:
        exp, known = one_or_two((ROOT / "results" / f"expected_yield_{f}.md").read_text(encoding="utf-8"))
        d["yield"].append(dict(search=label, expected=exp, known=known + KNOWN_LATER.get(label, 0), new=new))
    return d


# ---------------------------------------------------------------- draw
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
COLOR = {"ours": "#257de0", "astronet": "#f47230", "box": "#00b894"}        # checked for colour-blind readers (blue, orange, aqua)
NAME = {"ours": "TransitUNet (ours)", "astronet": "AstroNet", "box": "Box search"}


def new_figure(width, height, cols=1, title="", note="", **kw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS})
    f, axs = plt.subplots(1, cols, figsize=(width, height), facecolor=SURFACE, squeeze=False, layout="constrained", **kw)
    f.get_layout_engine().set(rect=(0.01, 0.06, 0.98, 0.84), wspace=0.06)
    f.text(0.015, 0.975, title, fontsize=15, fontweight="semibold", va="top")
    f.text(0.015, 0.02, note, fontsize=9, color=INK2, va="bottom")
    for ax in axs[0]:
        ax.set_facecolor(SURFACE), ax.spines[["top", "right"]].set_visible(False), ax.set_axisbelow(True), ax.tick_params(length=0)
    return f, axs[0]


def draw_recovery(d):
    r = d["recovery"]
    f, (ax,) = new_figure(9, 5, title="The lead over AstroNet is in the faint dips",
                          note="Artificial transits in unseen stars, 1% false alarms. Lines: mean of 5 trainings; bands: lowest to highest training.")
    x = np.arange(len(r["bins"]))
    for k, mark in (("ours", "o"), ("astronet", "s"), ("box", "^")):
        v = 100 * np.atleast_2d(r[k])
        if len(v) > 1:
            ax.fill_between(x, v.min(0), v.max(0), color=COLOR[k], alpha=0.12, lw=0)
        ax.plot(x, v.mean(0), color=COLOR[k], lw=2, marker=mark, ms=8, mec=SURFACE, mew=1.5, label=NAME[k], solid_capstyle="round")
    i = r["bins"].index("6-8")
    for k, dx, ha in (("ours", -10, "right"), ("astronet", 11, "left"), ("box", 0, "center")):
        v = 100 * np.atleast_2d(r[k]).mean(0)[i]
        ax.annotate(f"{v:.0f}%", (i, v), (dx, 9 if k == "box" else -3), textcoords="offset points", ha=ha, fontsize=11)
    ax.set_xticks(x, r["bins"]), ax.set_ylim(0, 103), ax.grid(axis="y", color=GRID, lw=1)
    ax.set(xlabel="Strength of the dip (signal-to-noise ratio)", ylabel="Transits found (%)")
    ax.legend(loc="upper left", frameon=False)
    return f


def side_by_side(values, step=0.17, near=0.12) -> np.ndarray:
    """Vertical shifts that keep (nearly) equal values visible as separate dots."""
    values, shift = np.asarray(values, float), np.zeros(len(values))
    order = np.argsort(values, kind="stable")
    group = [order[0]] if len(order) else []
    for i in [*order[1:], None]:
        if i is not None and values[i] - values[group[-1]] < near:
            group.append(i)
            continue
        shift[group] = (np.arange(len(group)) - (len(group) - 1) / 2) * step
        group = [i]
    return shift


def draw_trainings(d):
    t = d["trainings"]
    f, axs = new_figure(12, 4.9, 2, title="Every training as one dot: clear dips found (%)", sharex=True,
                        note="Signal-to-noise ratio of at least 7, 1% false alarms, test stars no network trained on. Tick: mean. "
                             "Equal results are drawn one above the other. Compare within one side only: the training data differ.")
    for ax, part, title in ((axs[0], "plain", "Change one part, train again"), (axs[1], "final", "Trained with upside-down noise too")):
        rows = t[part]
        for i, r in enumerate(rows):
            v = 100 * np.array(r["recall"])
            ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=2, zorder=2)
            ax.scatter(v, i + side_by_side(v), s=60, color=COLOR[r["kind"]], edgecolor=SURFACE, lw=1.2, zorder=3)
            ax.text(1.02, i, f"{v.mean():.1f}", va="center", transform=ax.get_yaxis_transform())
        ax.set_yticks(range(len(rows)), [r["label"] for r in rows], color=INK), ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.grid(axis="x", color=GRID, lw=1), ax.set_title(title, loc="left", fontsize=12, color=INK2), ax.spines["left"].set_visible(False)
        ax.set_xlabel("Clear dips found (%)")
    for k in ("ours", "astronet"):
        axs[1].scatter([], [], s=60, color=COLOR[k], label=NAME[k])
    f.legend(loc="upper right", ncols=2, frameon=False, bbox_to_anchor=(0.99, 0.995))
    return f


def draw_upside_down(d):
    f, axs = new_figure(11, 4.6, 2, title="Upside-down light curves showed a fault the test score had hidden",
                        note="A planet cannot make a bump, so every alarm on an upside-down light curve is false. "
                             "Right: events with a score of at least 0.9 on 14,437 light curves of clean stars.")
    rows = d["flipped_windows"]
    ax = axs[0]
    for i, r in enumerate(rows):
        ax.plot([r["low"], r["high"]], [i, i], color=COLOR[r["kind"]], lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(r["mean"], i, s=80, color=COLOR[r["kind"]], edgecolor=SURFACE, lw=1.5, zorder=3)
        ax.annotate(f"{r['mean']:.1f}%", (r["high"], i), (9, 0), textcoords="offset points", va="center")
    ax.axvline(1, color=INK2, lw=1.5, ls=(0, (6, 4))), ax.text(1.15, -0.45, "upright noise: 1%", color=INK2, fontsize=10)
    ax.set_yticks(range(len(rows)), [r["label"] for r in rows], color=INK), ax.set_ylim(len(rows) - 0.4, -0.7), ax.set_xlim(0, 14)
    ax.grid(axis="x", color=GRID, lw=1), ax.set_xlabel("Upside-down noise windows that raise an alarm (%)"), ax.spines["left"].set_visible(False)
    ax.set_title("Dot: mean of 5 trainings; line: lowest to highest", loc="left", fontsize=12, color=INK2)
    ax = axs[1]
    for i, a in enumerate(d["alarms"]):
        for j, (k, c) in enumerate((("upside_down", "#ec4647"), ("real", "#6a4ce2"))):
            y = i + (j - 0.5) * 0.36
            ax.barh(y, a[k], 0.32, color=c, label={"upside_down": "Upside-down light curves", "real": "Real light curves"}[k] if i == 0 else None)
            ax.annotate(f"{a[k]:,}", (a[k], y), (6, 0), textcoords="offset points", va="center")
    ax.set_yticks(range(len(d["alarms"])), [a["search"] for a in d["alarms"]], color=INK), ax.set_ylim(len(d["alarms"]) - 0.4, -0.6), ax.set_xlim(0, 3700)
    ax.grid(axis="x", color=GRID, lw=1), ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}"), ax.set_xlabel("Strong alarms in the whole search")
    ax.set_title("The whole search", loc="left", fontsize=12, color=INK2), ax.legend(loc="lower right", frameon=False)
    return f


def draw_planet_size(d):
    n = len(d["depth"]["after"]["true_ppt"])
    f, axs = new_figure(10, 5.2, 2, title="The physics head could not know the depth until it was told the noise", sharex=True, sharey=True,
                        note=f"{n} clear real transits found by other teams, up to {MAX_HOURS} hours long. One dot = one transit, median of 5 trainings. Line: head = catalogue.")
    every = np.concatenate([np.r_[v["true_ppt"], v["head_ppt"]] for v in d["depth"].values()])
    lim = (0.7 * every[every > 0].min(), 1.4 * every.max())
    for ax, k, title in ((axs[0], "before", "Before"), (axs[1], "after", "Repaired (noise level given)")):
        v = d["depth"][k]
        ax.plot(lim, lim, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)
        ax.scatter(v["true_ppt"], v["head_ppt"], s=34, color=COLOR["ours"], alpha=0.75, edgecolor=SURFACE, lw=0.8, zorder=2)
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Depth in the catalogue (parts per thousand)")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(lambda t, _: f"{t:g}"), axis.set_minor_formatter(lambda t, _: "")
        ax.grid(color=GRID, lw=1), ax.set_title(f"{title}: typical error {100 * v['typical_error']:.0f}%", loc="left", fontsize=12)
        ax.tick_params(which="both", length=0)
    axs[0].set_ylabel("Depth by the physics head")
    return f


def draw_yield(d):
    rows = d["yield"]
    exp, known, new = (sum(r[k] for r in rows) for k in ("expected", "known", "new"))
    f, (ax,) = new_figure(9, 4.9, title=f"About {exp:.0f} planets expected, {known + new} found",
                          note="Planets with one or two transits, 0.5-4 Earth radii. Expected: Dressing & Charbonneau (2015) and our measured losses.\n"
                               "A planet seen in two searches counts in both, in both bars (two known planets). The new dips are candidates, not confirmed planets.")
    f.get_layout_engine().set(rect=(0.01, 0.1, 0.98, 0.8))      # two lines of note
    for i, r in enumerate(rows):
        ax.barh(i - 0.18, r["expected"], 0.32, color="#c2c2c2", label="Expected" if i == 0 else None)
        ax.barh(i + 0.18, r["known"], 0.32, color=COLOR["ours"], label="Found: already known" if i == 0 else None)
        ax.barh(i + 0.18, r["new"], 0.32, left=r["known"], color="#6a4ce2", edgecolor=SURFACE, lw=1.5 if r["new"] else 0, label="Found: new, looks good" if i == 0 else None)
        ax.annotate(f"{r['expected']:.1f}", (r["expected"], i - 0.18), (6, 0), textcoords="offset points", va="center")
        ax.annotate(f"{r['known'] + r['new']}", (r["known"] + r["new"], i + 0.18), (6, 0), textcoords="offset points", va="center")
    ax.set_yticks(range(len(rows)), [r["search"] for r in rows], color=INK), ax.set_ylim(len(rows) - 0.4, -0.6), ax.set_xlim(0, max(9, 1.12 * max(max(r["expected"], r["known"] + r["new"]) for r in rows)))
    ax.grid(axis="x", color=GRID, lw=1), ax.set_xlabel("Number of planets"), ax.legend(loc="upper right", frameon=False)
    return f


FIGURES = {"recovery_by_snr": draw_recovery, "every_training": draw_trainings, "upside_down": draw_upside_down, "planet_size": draw_planet_size,
           "expected_vs_found": draw_yield}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true", help="read the raw results again and write results/figures_data.json")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if a.collect:
        DATA_FILE.write_text(json.dumps(collect(), indent=1), encoding="utf-8")
    d = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    a.out.mkdir(parents=True, exist_ok=True)
    for name, draw in FIGURES.items():
        draw(d).savefig(a.out / f"{name}.png", dpi=130, facecolor=SURFACE)
        print(a.out / f"{name}.png")
    exp, found = sum(r["expected"] for r in d["yield"]), sum(r["known"] + r["new"] for r in d["yield"])
    luck, both = chance_of_so_few(exp, found)
    print(f"planets with one or two transits: {exp:.1f} expected, {found} found; chance of so few {luck:.1%} (with the error of the frequencies {both:.1%})")


if __name__ == "__main__":
    main()
