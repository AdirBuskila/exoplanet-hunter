# AI-assisted (Claude): draws the deck's light-curve figures from our real TESS data (dark deck theme).
"""Usage:  .venv/Scripts/python.exe presentation/make_figures.py   (writes presentation/img/*.png)

Stars used (all in data/processed/lc, sectors 99-108):
  TOI-672 (TIC 151825527, S100)  confirmed planet, 3.63-day period: what a transit looks like
  TIC 88478727 (S108)             bright fast rotator (P ~ 1.06 d): why we detrend
  TIC 124350360 (S102)            catalogued eclipsing binary: the main false positive
  a clean M dwarf from the test split, with and without an injected transit
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from transit_hunter.config import LC_DIR, PipelineConfig
from transit_hunter.dataset import InjectionDataset, load_binned, load_npz
from transit_hunter.preprocess import detrend

OUT = __import__("pathlib").Path(__file__).parent / "img"
OUT.mkdir(exist_ok=True)
CFG = PipelineConfig()
BG, DIM, MUTE, XRAY, WARM, BAD = "#070a11", "#8fa6c4", "#5d6f88", "#7fd0ff", "#ffcf7f", "#ff8a94"
plt.rcParams.update({"font.size": 15, "text.color": DIM, "axes.labelcolor": DIM, "xtick.color": MUTE,
                     "ytick.color": MUTE, "axes.edgecolor": "#24324a", "font.family": "DejaVu Sans"})


def fig(h=4.6, rows=1):
    f, ax = plt.subplots(rows, 1, figsize=(16, h), facecolor=BG, sharex=True, squeeze=False)
    for a in ax[:, 0]:
        a.set_facecolor(BG)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.grid(alpha=0.08)
    return f, ax[:, 0]


def save(f, name):
    f.tight_layout()
    f.savefig(OUT / name, dpi=120, facecolor=BG)
    plt.close(f)
    print("wrote", OUT / name)


def lc(tic, sector):
    return LC_DIR / f"TIC{tic}_S{sector:03d}_SPOC.npz"


def ppt(flux):
    return 1e3 * (flux / np.nanmedian(flux) - 1)


# 1. TOI-672: a real planet, many transits in one sector
d = load_npz(lc(151825527, 100))
t, f = load_binned(lc(151825527, 100), CFG)
det = detrend(f, round(CFG.detrend_window_days / CFG.cadence_days))
fg, (ax,) = fig(3.6)
ok = np.isfinite(d["flux"])
ax.plot(d["time"][ok] - t[0], ppt(d["flux"][ok]), ".", ms=1.2, color=MUTE, alpha=0.35, rasterized=True)
ax.plot(t - t[0], 1e3 * det, ".", ms=3.2, color=XRAY)
ax.set_ylim(-16, 9)
low = np.where(1e3 * det < -5)[0]
for k in np.split(low, np.where(np.diff(low) > 5)[0] + 1):
    if len(k):
        ax.plot(t[k] - t[0], 1e3 * det[k], ".", ms=5, color=WARM)
ax.set_xlabel("days since the start of sector 100"); ax.set_ylabel("brightness change (ppt)")
save(fg, "toi672.png")

# 2. A fast rotator: spots dominate; the running median removes them
t, f = load_binned(lc(88478727, 108), CFG)
win = round(CFG.detrend_window_days / CFG.cadence_days)
fg, (a1, a2) = fig(6.2, 2)
rel = ppt(f)
det = detrend(f, win)   # the pipeline's own 2-day running median
a1.plot(t - t[0], rel, ".", ms=2.4, color=XRAY)
a1.set_ylabel("raw (ppt)")
a2.plot(t - t[0], 1e3 * det, ".", ms=2.4, color=WARM)
a2.set_ylabel("detrended (ppt)"); a2.set_xlabel("days")
for a in (a1, a2):
    a.set_ylim(-45, 45)
save(fg, "rotator.png")

# 3. An eclipsing binary
t, f = load_binned(lc(124350360, 102), CFG)
fg, (ax,) = fig(3.2)
ax.plot(t - t[0], ppt(f), ".", ms=2.6, color=BAD)
ax.set_xlabel("days"); ax.set_ylabel("brightness change (ppt)")
save(fg, "eb.png")

# 4. One clean window, empty and with an injected single transit (test split star, per-star physics)
import pandas as pd
from transit_hunter.dataset import split_by_star
from transit_hunter.targets import clean_paths, load_targets
targets = load_targets()
paths = clean_paths(sorted(p for p in LC_DIR.glob("TIC*_SPOC.npz") if ".tmp" not in p.name), targets)
bright = set(targets.loc[targets["tmag"] < 11.5, "tic"])
test = [p for p in split_by_star(paths, seed=42)["test"] if int(p.name[3:].split("_")[0]) in bright][:40]
table = targets[["tic", "radius", "mass"]].drop_duplicates("tic")
inj = InjectionDataset(test, CFG, deterministic=True, seed=7, star_table=table, p_inject=1.0)
emp = InjectionDataset(test, CFG, deterministic=True, seed=7, star_table=table, p_inject=0.0)
pick = None
for i in range(len(inj)):
    d = inj.get_numpy(i)
    if 14 < d["snr"] < 22 and 0.25 < d["params"][2] < 0.75 and d["params"][1] * 24 > 2.5:
        pick = i
        break
d, e = inj.get_numpy(pick), emp.get_numpy(pick)
fg, (a1, a2) = fig(6.2, 2)
tt = d["time"] - d["time"][0]
a1.plot(tt, e["x"], ".", ms=2.4, color=MUTE)
a1.set_ylabel("flux / noise")
a2.plot(tt, d["x"], ".", ms=2.4, color=MUTE)
m = d["mask"] > 0
a2.plot(tt[m], d["x"][m], ".", ms=4.5, color=WARM)
a2.set_ylabel("flux / noise"); a2.set_xlabel("days (one 1024-point window, 10-min bins)")
for a in (a1, a2):
    a.set_ylim(-6, 4)
save(fg, "inject.png")
p = d["params"]
print(f"inject.png: {test[inj.index[pick][0]].name}  Rp={p[6]:.2f} Re  depth={p[0]*1e6:.0f} ppm  "
      f"dur={p[1]*24:.1f} h  b={p[4]:.2f}  SNR={d['snr']:.1f}")
