# AI-assisted (Claude), 14 Dec: writes the course notebook from the cell list below.
"""Builds notebooks/transit_hunter.ipynb (the public PyTorch notebook of the course submission).

The notebook is generated, not hand-edited, so that its code stays in git as readable Python and a test can
check it (tests/test_notebook.py: valid notebook, every code cell parses, every project name it uses exists).
Edit the CELLS list here and rerun:  python scripts/19_build_notebook.py

Part 1 (14 Dec): setup, data, preprocessing, injection, box-search baseline, the two networks, a short
training run of both, comparison with the full-scale results. Later parts: search, vetting, candidates.
The markdown text is a DRAFT by Claude; Adir rewrites it in his own words before submission.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "transit_hunter.ipynb"

MD, CODE = "markdown", "code"

CELLS = [
    (MD, """# Single-Transit Exoplanet Hunter
**Deep Learning course (HIT 60311), final project - Adir Buskila**

> DRAFT: the text cells of this notebook were drafted by Claude (AI-assisted) and will be rewritten by Adir.
> Code written with AI help is marked `# AI-assisted (Claude)` in the repository; see `docs/AI_USAGE.md`.

**Goal.** Find planets that the TESS space telescope saw pass in front of their star only once (a *single
transit*) or twice far apart (a *duo transit*). Standard pipelines look for dips that repeat, so they miss
these long-period planets. We train a neural network to spot one dip in a light curve (a star's brightness
over time) of small red stars (M dwarfs).

**This notebook** reruns the project at demo scale: about 600 light curves of one TESS sector instead of
17,284 of ten sectors, a few training epochs instead of 30. It runs end to end on a free Colab or Kaggle GPU
in well under an hour. The full-scale numbers are shown next to the demo numbers at the end."""),
    (MD, """## 1. Setup
Clones the project repository and installs it (the code lives in the package `transit_hunter`).
On a machine where the repository is already the working folder, nothing is cloned."""),
    (CODE, """import os, subprocess, sys
from pathlib import Path

REPO = "https://github.com/AdirBuskila/exoplanet-hunter"
if Path("src/transit_hunter").exists():          # already inside the repository
    ROOT = Path.cwd()
elif Path("../src/transit_hunter").exists():     # inside its notebooks/ folder
    ROOT = Path.cwd().parent
else:
    ROOT = Path("exoplanet-hunter").resolve()
    if not ROOT.exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO, str(ROOT)], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(ROOT), "astroquery"], check=True)
sys.path.insert(0, str(ROOT / "src"))
print("project folder:", ROOT)"""),
    (CODE, """import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from transit_hunter import demo
from transit_hunter.config import PipelineConfig
from transit_hunter.dataset import InjectionDataset, split_by_star, load_binned
from transit_hunter.model import build_model, n_params

SECTOR = 108            # the newest sector of the project (sectors 99-108)
N_STARS = 600           # light curves to download (~0.6 MB each; ~3 usable windows each)
SEED = 0
DEMO = ROOT / "data" / "demo"
LC = DEMO / "lc"
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, "| torch", torch.__version__)"""),
    (MD, """## 2. Data: M dwarfs of one TESS sector
TESS watches each patch of sky for about 27 days (a *sector*) and records the brightness of chosen stars
every 2 minutes. We take the list of 2-minute targets of one sector, look up each star in the TESS Input
Catalog (TIC: temperature, surface gravity, radius, mass) and keep M dwarfs, with the same cut as the project:
temperature <= 3900 K and (log g >= 4.5 or radius <= 0.65 solar radii).
Small stars make the dip of a small planet deeper, which is why the project targets them."""),
    (CODE, """stars = demo.pick_demo_stars(SECTOR, N_STARS, seed=SEED)
print(len(stars), "M dwarfs picked")
stars.describe()[["teff", "radius", "mass", "tmag"]].round(2)"""),
    (CODE, """paths = demo.download_demo(stars, LC, workers=8)
print(len(paths), "light curves downloaded to", LC)"""),
    (MD, """## 3. Preprocessing and injected transits
Each light curve is cleaned (bad-quality points removed, upward outliers such as flares clipped; dips are
never clipped), binned from 2 to 10 minutes, detrended with a 2-day running median (removes slow changes of the
star, keeps dips of a few hours) and divided by its noise level. The network sees windows of 1024 points
(about 7 days) with two channels: the flux and a mask of missing points.

There are far too few real single transits to train on, so we *inject* synthetic ones: a physical transit
model (`batman`) for a planet of 0.8-12 Earth radii, sized to the star (its TIC radius and density).
Half of the training windows get a transit; every epoch draws new ones."""),
    (CODE, """# Sectors 106-108 have 1-2 hour gaps every day: like the project's search models, allow windows with up to
# 25% missing points (the default 5% would drop about half the data).
cfg = PipelineConfig(max_nan_frac=0.25)
splits = split_by_star(paths, seed=42)     # train / validation / test by STAR, never by window
print({k: len(v) for k, v in splits.items()})

t, f = load_binned(splits["train"][0], cfg)
ds = InjectionDataset(splits["train"], cfg, deterministic=True, seed=1)
i = next(j for j in range(len(ds)) if ds.get_numpy(j)["y"] > 0 and ds.get_numpy(j)["snr"] > 10)
d = ds.get_numpy(i)

fig, ax = plt.subplots(2, 1, figsize=(11, 5))
ax[0].plot(t, f, ".", ms=1); ax[0].set(title="one binned light curve (relative flux)", xlabel="time [days]")
x = np.arange(cfg.window) * cfg.cadence_min / 1440
ax[1].plot(x, d["x"], ".", ms=2, label="window seen by the network (flux / noise)")
ax[1].fill_between(x, d["x"].min(), d["x"].max(), where=d["mask"] > 0, alpha=0.3, color="C1",
                   label=f"injected transit (SNR {d['snr']:.0f})")
ax[1].set(xlabel="days into window"); ax[1].legend(loc="lower left")
plt.tight_layout(); plt.show()"""),
    (MD, """## 4. Classical baseline: box search
A box search slides boxes of 1.5-18 hours over the window and reports the strongest dip in units of the
noise. It is the classical way to find single transits. We score the fixed test windows (stars never used
for training) and measure: ROC AUC, and recall at 1% false alarms (the fraction of injected transits found
when only 1% of empty windows are flagged). *Findable* = injected signal-to-noise ratio (SNR) >= 7."""),
    (CODE, """test_ds = InjectionDataset(splits["test"], cfg, deterministic=True, seed=123)
box = demo.box_scores(test_ds)
rows = [demo.summary_row("Box search", box["score"], box["y"], box["snr"])]
pd.DataFrame(rows).round(3)"""),
    (MD, """## 5. The networks
**TransitUNet** (ours, 1.6 M parameters): a 1D U-Net encoder shrinks the 1024-point window to 64 tokens, a
4-layer transformer lets every part of the window see every other part (a single transit has no repeat to
compare with, so the network must judge the dip against the whole window), and a decoder returns to full
length. Three outputs: a transit probability per time step (where is the dip), one per window (is there a
dip), and a *physics head* that predicts planet size, impact parameter, duration and mid-time and redraws the
dip with a differentiable transit model. The project found that the physics head's gradient hurt detection
when it flowed into the per-step output, so the chosen model *detaches* it there (`detach_locator`).

**AstroNet-style CNN** (baseline): the classic 1D convolutional classifier used for TESS/Kepler vetting,
one probability per window."""),
    (CODE, """unet = build_model("unet", detach_locator=True)
astronet = build_model("astronet")
print(f"TransitUNet: {n_params(unet):,} parameters | AstroNet: {n_params(astronet):,} parameters")
xb = torch.stack([test_ds[0]["x"], test_ds[1]["x"]])
out = unet(xb)
print({k: (tuple(v.shape) if torch.is_tensor(v) else {kk: tuple(vv.shape) for kk, vv in v.items()})
       for k, v in out.items() if v is not None})"""),
    (MD, """## 6. Training (demo scale)
`transit_hunter.train.run` is the same training loop the project ran on Kaggle: AdamW, one-cycle learning
rate, mixed precision, an SNR curriculum (early epochs only see strong transits, the floor falls to 0),
synthetic flares and star spots as negatives, time reversal, and the checkpoint with the best validation
recall at 1% false alarms on findable transits. Here: a few epochs on ~600 light curves (the project: 30
epochs on ~10,000). On a CPU, lower `EPOCHS` and `EPOCH_WINDOWS`."""),
    (CODE, """from transit_hunter.train import run

EPOCHS, EPOCH_WINDOWS = 8, 4000
common = dict(epochs=EPOCHS, epoch_windows=EPOCH_WINDOWS, val_windows=1000, batch_size=64, num_workers=2,
              time_budget_h=0.4, seed=SEED, pipeline=dict(max_nan_frac=0.25))
empty_catalogs = DEMO / "catalogs"; empty_catalogs.mkdir(parents=True, exist_ok=True)
metrics = {}
for name, conf in {
    "TransitUNet (detach_locator)": dict(model="unet", model_kw=dict(detach_locator=True), **common),
    "AstroNet CNN": dict(model="astronet", amp=False, **common),   # AstroNet diverges in fp16
}.items():
    print("===", name)
    metrics[name] = run(conf, lc_dir=LC, catalog_dir=empty_catalogs, out_dir=DEMO / "runs" / name.split()[0])"""),
    (MD, """## 7. Results: demo next to full scale
The demo numbers come from ~600 stars and a few epochs (only
~150 empty test windows, so "recall at 1% false alarms" rests on 1-2 windows): they are noisy and lower than the
full-scale ones; the order of the methods is what to compare. The full-scale table is the project's test split
(1,376 clean M dwarfs, 5 seeds per network)."""),
    (CODE, """rows += [demo.metrics_row(k, v) for k, v in metrics.items()]
print("Demo (this notebook):")
display(pd.DataFrame(rows).round(3))
print("Full scale (project results):")
display(demo.FULL_SCALE)"""),
]


def build() -> dict:
    cells = []
    for kind, text in CELLS:
        src = text.strip("\n").splitlines(keepends=True)
        cell = {"cell_type": kind, "metadata": {}, "source": src}
        if kind == CODE:
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}


def main():
    nb = build()
    for k, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{k:02d}"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    sys.exit(main())
