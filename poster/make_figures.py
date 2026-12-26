# AI-assisted (Claude): the pictures of the poster, drawn at their printed size. 23 Dec 2026.
"""Reads poster/example.json and poster/results_figures_data.json (a copy of results/figures_data.json) and
results/fresh_stars_2026-12-26.json (the curves of the three methods on never-used stars), writes poster/img/*.png.
Every figure is drawn at the size it has on the B1 poster, 300 dpi, so a 32 pt label is really 32 pt in print (the course asks for 32-38).

Usage (seconds):  .venv/Scripts/python.exe poster/make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom

HERE = Path(__file__).parent
IMG = HERE / "img"
IMG.mkdir(exist_ok=True)
E = json.loads((HERE / "example.json").read_text())
D = json.loads((HERE / "results_figures_data.json").read_text(encoding="utf-8"))
NIGHT, INK, SOFT, GRID, PANEL = "#0b1224", "#121a2e", "#4d586e", "#dfe4ec", "#ffffff"
OURS, ASTRO, BOX, DIP = "#d9480f", "#3566b0", "#0f9d8a", "#ff8a3d"            # first three checked for colour-blind readers
PT = 32
plt.rcParams.update({"font.family": "Calibri", "font.size": PT, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.edgecolor": "#aab3c2", "axes.linewidth": 2, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})


def fig(w_cm, h_cm, left, right, bottom, top, face=PANEL):
    """Axes with margins in cm."""
    f = plt.figure(figsize=(w_cm / 2.54, h_cm / 2.54), facecolor=face)
    ax = f.add_axes((left / w_cm, bottom / h_cm, 1 - (left + right) / w_cm, 1 - (bottom + top) / h_cm), facecolor=face)
    ax.tick_params(length=0, pad=8)
    return f, ax


def save(f, name):
    f.savefig(IMG / name, dpi=300, facecolor=f.get_facecolor())
    plt.close(f)


arr = lambda v: np.array([np.nan if q is None else q for q in v], float)


# ---- the star: a limb-darkened red dwarf with a planet in front of it, painted from noise (no photograph)
def star_scene(w_cm, h_cm, cx, cy, r, planet, dpi=200):
    """cx, cy, r in cm from the top left corner; planet = (x, y, radius) in units of r."""
    px = dpi / 2.54
    W, H = round(w_cm * px), round(h_cm * px)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy = (xx / px - cx) / r, (yy / px - cy) / r
    d = np.hypot(dx, dy)
    rng = np.random.default_rng(4)
    img = np.zeros((H, W, 3), np.float32) + np.array([11, 18, 36], np.float32)
    glow = np.exp(-np.clip(d - 1, 0, None) * 3.2)[..., None] * 0.62 + np.exp(-np.clip(d - 1, 0, None) * 14)[..., None] * 0.5
    stars = np.zeros((H, W), np.float32)
    n = 420
    stars[rng.integers(0, H, n), rng.integers(0, W, n)] = rng.pareto(2.2, n) + 0.4
    stars = gaussian_filter(stars, 1.6)
    img += np.clip(stars / 0.12, 0, 1)[..., None] * np.array([150, 170, 205], np.float32) * (d > 1)[..., None]
    img = img * (1 - np.clip(glow, 0, 1)) + np.clip(glow, 0, 1) * np.array([214, 66, 14], np.float32)
    # surface: noise of several sizes
    tex = np.zeros((H, W), np.float32)
    for size, amp in ((1.6, 0.5), (0.7, 0.35), (0.28, 0.3), (0.12, 0.18)):
        cell = max(2, round(size * px))
        small = rng.normal(size=(H // cell + 4, W // cell + 4))
        big = zoom(small, cell, order=3)[:H, :W]
        tex += amp * big / big.std()
    mu = np.sqrt(np.clip(1 - d ** 2, 0, 1))
    light = np.clip((0.42 + 0.58 * mu) * (1 + 0.13 * tex), 0, 1.25)[..., None]
    lo, mid, hi = (np.array(c, np.float32) for c in ((120, 18, 4), (236, 88, 22), (255, 190, 104)))
    surf = np.where(light < 0.7, lo + (mid - lo) * light / 0.7, mid + (hi - mid) * np.clip((light - 0.7) / 0.5, 0, 1))
    edge = np.clip((1 - d) * r * px / 2, 0, 1)[..., None]
    img = img * (1 - edge) + surf * edge
    p = np.hypot(dx - planet[0], dy - planet[1])
    cover = np.clip((planet[2] - p) * r * px / 2, 0, 1)[..., None]
    img = img * (1 - cover) + np.array([9, 12, 22], np.float32) * cover
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(IMG / "hero.png", dpi=(dpi, dpi))


def strip(name, key, xmax, ylim, w, h):
    """A whole sector of brightness on the dark panel; dips in orange. Transparent, so the night sky shows through."""
    s = E[key]
    t, y = arr(s["days"]), arr(s["ppt"])
    if key == "single":
        a, b = s["transit"]
        hot = (np.arange(len(y)) >= a) & (np.arange(len(y)) <= b)
    else:                                                    # published period; first low point fixes the phase
        period = 3.633575
        phase = np.linspace(0, period, 400)
        t0 = min(phase, key=lambda q: np.nanmean(y[np.abs((t - q + period / 2) % period - period / 2) < 0.04]))
        hot = np.abs((t - t0 + period / 2) % period - period / 2) < 0.045
    f, ax = fig(w, h, 0.4, 0.4, 2.0, 0.2, face="none")
    ax.plot(t[~hot], y[~hot], ".", ms=5, color="#9fb4d6", mew=0)
    ax.plot(t[hot], y[hot], ".", ms=12, color=DIP, mew=0)
    ax.set(xlim=(0, xmax), ylim=ylim, yticks=[], xticks=[0, 5, 10, 15, 20, 25][:int(xmax // 5) + 1])
    ax.set_xticks([v for v in (0, 5, 10, 15, 20, 25) if v < xmax])
    ax.set_xticklabels([f"{v} days" if v == 0 else v for v in (0, 5, 10, 15, 20, 25) if v < xmax])
    ax.get_xticklabels()[0].set_ha("left")
    ax.tick_params(colors="#b9c7e0"), ax.spines["left"].set_visible(False), ax.spines["bottom"].set_color("#4a5a7c")
    f.savefig(IMG / name, dpi=300, transparent=True), plt.close(f)


def window(name, w, h, what):
    s = E["single"]
    lo, hi = s["window"]
    t = (arr(s["days"])[lo:hi] - s["days"][lo])
    f, ax = fig(w, h, 1.7, 0.4, 1.6, 0.3)
    ax.set_xlim(0, 7.1), ax.set_xticks(range(8)), ax.set_xticklabels(["0 days", "", *range(2, 8)])
    ax.get_xticklabels()[0].set_ha("left")
    if what == "input":
        y, k = arr(s["ppt"])[lo:hi], np.arange(lo, hi)
        hot = (k >= s["transit"][0]) & (k <= s["transit"][1])
        ax.plot(t[~hot], y[~hot], ".", ms=7, color="#8a96ab", mew=0), ax.plot(t[hot], y[hot], ".", ms=13, color=OURS, mew=0)
        ax.set_yticks([]), ax.set_ylabel("brightness", labelpad=14), ax.set_ylim(np.nanmin(y) * 1.12, np.nanmax(y) * 1.1)
    else:
        y = 100 * arr(s["score"])
        ax.fill_between(t, 0, y, color=OURS, alpha=0.18, lw=0), ax.plot(t, y, color=OURS, lw=5)
        ax.set_ylim(0, 108), ax.set_yticks([4, 100]), ax.set_yticklabels(["0", "1"]), ax.set_ylabel("score", labelpad=0)
    save(f, name)


def recovery(w, h):
    r = json.loads((HERE.parent / "results" / "fresh_stars_2026-12-26.json").read_text(encoding="utf-8"))
    r = {"bins": r["bins"], "ours": r["detector"], "astronet": r["astronet"], "box": r["box"]}
    f, ax = fig(w, h, 3.3, 0.9, 3.1, 0.4)
    x = np.arange(len(r["bins"]))
    for k, c, m in (("box", BOX, "^"), ("astronet", ASTRO, "s"), ("ours", OURS, "o")):
        v = 100 * np.atleast_2d(r[k])
        if len(v) > 1:
            ax.fill_between(x, v.min(0), v.max(0), color=c, alpha=0.13, lw=0)
        ax.plot(x, v.mean(0), color=c, lw=6, marker=m, ms=20, mec=PANEL, mew=3, clip_on=False, zorder=3)
    i = r["bins"].index("6-8")
    val = {k: 100 * np.atleast_2d(r[k]).mean(0)[i] for k in ("ours", "astronet", "box")}
    ax.text(i - 0.17, val["ours"] + 14, f"TransitUNet (ours)\n{val['ours']:.0f}%", ha="right", va="center", weight="bold", fontsize=34, linespacing=1.1, bbox=dict(fc=PANEL, ec="none", pad=1))
    ax.text(i + 0.24, val["astronet"] - 5, f"AstroNet  {val['astronet']:.0f}%", va="center", fontsize=34)
    ax.text(i + 0.0, val["box"] + 8, f"Box search  {val['box']:.0f}%", va="center", ha="center", fontsize=34)
    ax.set_xticks(x, [b.replace("-", "–") for b in r["bins"]]), ax.set_yticks(range(0, 101, 20)), ax.set_ylim(0, 102), ax.set_xlim(-0.15, 6.1)
    ax.grid(axis="y", color=GRID, lw=2), ax.set_xlabel("strength of the dip (signal-to-noise ratio)", labelpad=6), ax.set_ylabel("artificial transits found (%)", labelpad=8)
    save(f, "recovery.png")


def bars(name, w, h, rows, left, xmax, fmt):
    """Horizontal bars: rows of (label, value, colour)."""
    f, ax = fig(w, h, left, 0.2, 0.15, 0.15)
    for i, (label, v, c) in enumerate(rows):
        ax.barh(i, v, 0.66, color=c)
        ax.text(v + xmax * 0.015, i, fmt(v), va="center", weight="bold", fontsize=36)
        ax.text(-xmax * 0.015, i, label, va="center", ha="right", color=INK, fontsize=34)
    ax.set_ylim(len(rows) - 0.5, -0.5), ax.set_xlim(0, xmax), ax.set_xticks([]), ax.set_yticks([])
    ax.spines["bottom"].set_visible(False)
    save(f, name)


if __name__ == "__main__":
    from layout import SIZE as S
    star_scene(*S["hero"], *S["star"], planet=(-0.38, 0.30, 0.135))
    strip("strip_repeating.png", "repeating", 26, (-13, 5), *S["strip"])
    strip("strip_single.png", "single", 23.7, (-4.6, 2.6), *S["strip"])
    window("net_input.png", *S["window"], "input"), window("net_output.png", *S["window"], "output")
    recovery(*S["recovery"])
    bars("real.png", *S["bars3"], [("TransitUNet", 79.5, OURS), ("AstroNet", 83.3, ASTRO), ("Box search", 36.4, BOX)], 7.0, 112, lambda v: f"{v:.1f}%")
    a = D["alarms"]
    bars("alarms.png", *S["bars2"], [("Before", a[0]["upside_down"], "#8a96ab"), ("After", a[1]["upside_down"], OURS)], 7.0, 4050, lambda v: f"{v:,}")
    print("drawn:", *sorted(p.name for p in IMG.glob("*.png")))
