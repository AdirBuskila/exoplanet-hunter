# AI-assisted (Claude), 14 Dec: writes the course notebook from the cell list below. 18 Dec: section 11-12 brought up to date. 19 Dec: runs 19-20 in sections 5, 11, 12. 21 Dec: the networks here use the repaired size head.
"""Builds notebooks/transit_hunter.ipynb (the public PyTorch notebook of the course submission).

The notebook is generated, not hand-edited, so that its code stays in git as readable Python and a test can
check it (tests/test_notebook.py: valid notebook, every code cell parses, every project name it uses exists).
Edit the CELLS list here and rerun:  python scripts/19_build_notebook.py

Part 1 (14 Dec): setup, data, preprocessing, injection, box-search baseline, the two networks, a short
training run of both, comparison with the full-scale results. Part 2 (15 Dec): searching whole light curves (real,
flipped, injected), a known planet, light-curve vetting.
The markdown text is a DRAFT by Claude; Adir rewrites it in his own words before submission.
"""
import argparse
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
17,284 of ten sectors, a far shorter training. It runs end to end on a free Kaggle GPU
in well under an hour, and on a free Colab T4 GPU as well (tested on both; if NASA's archive is busy, run the failed cell again). The full-scale numbers are shown next to the demo numbers at the end.
The saved outputs below come from a complete run on a free Kaggle T4 GPU."""),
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
from IPython.display import Image, display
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
dip), and a *physics head* that predicts Rp/Rs (planet size), impact parameter, duration and mid-time and redraws the
dip with a differentiable transit model. The input is divided by the noise, so the head alone cannot know the real depth;
with the setting `depth_in_noise` it names the depth in units of the noise and is then told the noise (section 11). The project found that the physics head's gradient hurt detection
when it flowed into the per-step output, so the chosen model *detaches* it there (`detach_locator`).

**AstroNet-style CNN** (baseline): the classic 1D convolutional classifier used for TESS/Kepler vetting,
one probability per window.

**Why each part is there.** "Tested" means: we removed or changed it, trained again and compared (section 7). The other choices come from
the size of the problem or from published work, and were not varied by us.

| Part | Choice | Reason | Tested? |
|---|---|---|---|
| Input | 1024 points of 10 minutes, 2 channels | 7 days hold a whole transit (3-15 hours, 18-90 points) with a lot of quiet star around it; the second channel says which points are missing | no |
| Encoder | 4 stages, each halves the length; widths 32-48-64-96-128 | each stage sees twice as far; 1024 points become 64 tokens of 2.7 hours, few enough for attention | wider layers: yes, no gain (without the transformer) |
| Convolution | kernel 7, residual blocks, batch normalization | 7 points are 70 minutes, about the time a planet needs to enter the star's disk; the shortcut keeps gradients alive in a deep network | no |
| Activation | GELU | smooth around zero, so small negative signals (a faint dip is one) are damped but not cut to zero as with ReLU; the usual partner of a transformer | no |
| Middle | transformer, 4 layers, 4 heads, normalization first | one dip has no second dip to compare with, only the rest of the window. Salinas et al. 2025 found 4 layers best | transformer or none: yes |
| Decoder | upsampling with skip connections (U-Net) | the skips bring back the exact timing that the encoder threw away | no |
| Window output | from the 16 highest time steps and the pooled tokens | a transit fills only a small part of the window; a plain average would drown it | no |
| Physics output | no gradient into the per-step output; depth in units of the noise | both cured a measured fault (section 11) | yes |

The code of the network itself (the repository's `src/transit_hunter/model.py`, printed here so that it can be read in place):"""),
    (CODE, """import inspect
from IPython.display import Code
from transit_hunter.model import ModelConfig, ResBlock, TransitUNet

display(Code("\\n\\n".join(inspect.getsource(c) for c in (ModelConfig, ResBlock, TransitUNet)), language="python"))"""),
    (CODE, """unet = build_model("unet", detach_locator=True, depth_in_noise=True)
astronet = build_model("astronet")
print(f"TransitUNet: {n_params(unet):,} parameters | AstroNet: {n_params(astronet):,} parameters")
xb = torch.stack([test_ds[0]["x"], test_ds[1]["x"]])
out = unet(xb, torch.tensor([float(test_ds[0]["sigma"]), float(test_ds[1]["sigma"])]))   # window + its noise level
print({k: (tuple(v.shape) if torch.is_tensor(v) else {kk: tuple(vv.shape) for kk, vv in v.items()})
       for k, v in out.items() if v is not None})"""),
    (MD, """## 6. Training (demo scale)
`transit_hunter.train.run` is the same training loop the project ran on Kaggle: AdamW, one-cycle learning
rate, mixed precision, an SNR curriculum (early epochs only see strong transits, the floor falls to 0),
synthetic flares and star spots as negatives, time reversal, and the checkpoint with the best validation
recall at 1% false alarms on findable transits. Here: 40 short epochs (8,000 windows each) on ~400 training light curves
(the project: 30-40 epochs of 60,000 windows on ~10,000). On a free T4 GPU the whole notebook takes 10-15 minutes. On a CPU, lower
`EPOCHS` and `EPOCH_WINDOWS`.

**The loss** is a sum: cross-entropy for the window ("is there a transit?"), cross-entropy plus Dice overlap for the time steps ("where?"; Dice, because
only a few percent of the steps are in transit), and half the weight for the physics head (error of its numbers + difference between the redrawn and the real dip).

**Settings at full scale.** Compared by training again: the redraw loss (no benefit), synthetic flares, spots and time reversal (no measurable benefit),
the share of upside-down noise (0 or 25%), of longer transits (0 or 30%) and of windows with two transits (0, 10 or 30%).

**A small tuning table.** One thing changed at a time, 2 trainings each, clear transits found at 1% false alarms on the **validation** stars (the test stars were not used):

| ours: learning rate 0.001, 4 layers | learning rate 0.0003 | learning rate 0.003 | 2 transformer layers | 6 transformer layers |
|---|---|---|---|---|
| 91.5% | 91.0% | 91.3% | 91.8% | 91.1% |

Two trainings of the same version already differ by up to 1 point, so this shows no real difference and does not prove that ours is the best; nothing was replaced (`results/tuning_2026-12-26.md`).

Standard values that we did not tune: the one-cycle schedule, weight decay 0.01, batch size 128, dropout 0.1, gradients clipped at 1. Within one training, the validation stars choose the epoch.

**A lesson about starting weights.** With PyTorch's standard starting weights the AstroNet CNN often never started to learn here: its loss
stayed at 0.693, a coin toss. The reason: in the untrained network the difference between two windows shrinks at every layer, to about
0.00001 at the output, so all windows look the same to it. *He starting weights* (`init="he"`) keep the signal at its size through ReLU
layers, and the same network then learned in 8 of 8 trials. At full scale the standard start learned in all 5 trainings, thanks to many more
training steps; the fair comparison below shows AstroNet with and without this cure."""),
    (CODE, """from transit_hunter.train import run

EPOCHS, EPOCH_WINDOWS = 40, 8000
common = dict(epochs=EPOCHS, epoch_windows=EPOCH_WINDOWS, val_windows=1000, batch_size=64, num_workers=2,
              time_budget_h=0.4, seed=SEED, pipeline=dict(max_nan_frac=0.25))
empty_catalogs = DEMO / "catalogs"; empty_catalogs.mkdir(parents=True, exist_ok=True)
metrics = {}
for name, conf in {
    "TransitUNet (detach_locator)": dict(model="unet", model_kw=dict(detach_locator=True, depth_in_noise=True), **common),
    "AstroNet CNN": dict(model="astronet", model_kw=dict(init="he"), amp=False, **common),   # AstroNet diverges in fp16
}.items():
    print("===", name)
    metrics[name] = run(conf, lc_dir=LC, catalog_dir=empty_catalogs, out_dir=DEMO / "runs" / name.split()[0])"""),
    (MD, """## 7. Results: demo next to full scale
The demo numbers come from ~600 stars and one training per network (only
~150 empty test windows, so "recall at 1% false alarms" rests on 1-2 windows): they are noisy and lower than the
full-scale ones. Both networks should beat the box search clearly. The gap between the two networks is not reliable here; at full scale the two are only 1.4 points apart (section "A fair comparison"). The table below is the full-scale one of the development: the project's test split
(1,376 clean M dwarfs, 5 seeds per network).

The last line gives the physics head's errors. They rest on about 44 dips and one short training: here the repaired size head is no better than the old one
was (25% against 19% in two runs of this notebook). The repair shows only with the full training (6.4% against 28%)."""),
    (CODE, """rows += [demo.metrics_row(k, v) for k, v in metrics.items()]
print("Demo (this notebook):")
display(pd.DataFrame(rows).round(3))
print("Full scale (project results):")
display(demo.FULL_SCALE)
pe = metrics["TransitUNet (detach_locator)"]["test"]["param_errors"]
print(f"Physics head on the {pe['n']} findable test dips, typical (median) error: planet size Rp/Rs {pe['rp_rel_err_median']:.0%}, "
      f"duration {pe['dur_rel_err_median']:.0%}, mid-time {60 * pe['t0_abs_err_hours_median']:.0f} minutes (full scale: 6.4% for the size)")"""),
    (MD, """### Look inside our network
One clear test dip on its way through the TransitUNet you just trained: what goes in, what the first and the last stage of the encoder make of it, where the
transformer looks, and what comes out. Picture 4 describes where the network *looks*; whether it *needs* that light is tested in the next section.
At full scale (501 clear dips, 5 networks) the share of the attention on light more than 12 hours away falls from 86% in layer 1 to 61% in layer 4; in
empty windows it stays at 75-80%. Picture 6 is the dip redrawn from the physics head's four numbers; after this short training expect it to be rough.
Every step in plain words: `docs/MODEL_EXPLAINED.md`."""),
    (CODE, """from transit_hunter.look_inside import plot_steps

net = demo.load_demo_member(DEMO / "runs" / "TransitUNet", "cpu").model
clear = [d for d in (test_ds.get_numpy(j) for j in range(len(test_ds))) if d["y"] > 0 and d["snr"] >= 10]
d = max(clear, key=lambda d: d["valid"].mean() - abs(d["params"][2] - 0.5))     # few gaps, dip near the middle
fig, _ = plot_steps(net, np.stack([d["x"], d["valid"]]), float(d["sigma"]), cfg, float(d["params"][2]))
print(f"signal-to-noise ratio of this dip: {d['snr']:.0f}"); plt.show()"""),
    (MD, """### Which parts of the detector help?
An *ablation* removes one part, trains again from the start and compares. All rows are full-scale runs on the same test
split. Two kinds of luck have to be ruled out: the random start of the training (so 4-5 seeds per row) and the choice of
test stars (so the stars are drawn again 2,000 times; `diff_low` to `diff_high` is the 95% range of the change). A range that
includes zero means: not proven.

- Without the **transformer** the network finds about 2 points fewer clear dips, and it marks less exactly where the dip is
  (`dice`, the overlap between the marked and the true dip). That network is also a third smaller, so we trained one more:
  no transformer, but wider layers until it is as big as the full model (1.57 M parameters against 1.59 M). It is no better than
  the small one, so size does not explain the difference. For marking the dip the gain is clear; for finding dips both ranges just include zero.
- **The transformer again, on the 7,074 stars never used before:** against the equally big network it finds only 0.6 points more dips (95% range -0.2 to 1.5).
  So we **cannot show that it finds more dips**. What stays: it marks them more exactly, and it uses the far light curve (next point); `results/fresh_stars_2026-12-26.md`.
- **Does the transformer do what it was built for?** It should judge a dip against the rest of the window. We tested this without new training: everything
  farther than 12 hours from the dip was put in random order. As a control the same part was only reversed in time, which keeps the star's slow waves.
  TransitUNet finds 10 points fewer dips with random order than in the control (4 to 19); for the equally big network without transformer the
  two are the same (-0.3 points, range -8 to +9). So only the network with the transformer uses the order of the far light curve (`results/context_use_2026-12-17.md`).
- The **redraw-the-dip loss** and the **synthetic flares and spots** show no measurable benefit for detection."""),
    (CODE, """display(demo.ABLATIONS)
# full scale, drawn by scripts/53_report_figures.py from results/figures_data.json
display(Image(filename=str(ROOT / "docs/img/results/every_training.png"), width=1000))"""),
    (MD, """### A fair comparison with the baseline
The networks that search the real data were also trained on noise turned upside down (next section explains why). To compare
fairly, the baseline got the same training data. We also tried to make the baseline as strong as we could: He starting weights, and
batch normalization (rescaling the signal after every layer). Full scale, 5 seeds per row; `flipped_windows_pass` and
`flare_windows_pass` are false alarms, so lower is better.

- **The final test, on 7,074 stars that no training, tuning or comparison ever used:** TransitUNet finds 93.2% of the clear dips, the strongest AstroNet 91.8%,
  the box search 67.3%. The lead is **1.4 points (95% range 0.6 to 2.1)**: real, but small (`results/fresh_stars_2026-12-26.md`).
- The table and the figure below come from the test split used during the development. There the lead looked bigger, 3.6 points (1.4 to 5.7). We compared about 20
  versions on its 501 clear dips, which favours the version chosen that way; other stars and luck can add to it. The three AstroNet versions are too close to rank; we compare with the one that did best on the test stars, which is the
  choice that favours the baseline.
- If the 5 trainings of each network vote together, AstroNet gains 1.4 points and TransitUNet nothing: the lead is then 2.2 points (0.2 to 4.6),
  `results/calibration_2026-12-16.md`.
- With the newer training (a second transit in 10% of the transit windows) for both networks, the lead on the same development stars is 2.7 points (0.2 to 5.5),
  `results/two_transit_training_2026-12-24-dose10.md`.
- The lead comes from faint dips (figure): between SNR 6 and 8 TransitUNet finds 62%, AstroNet 45%, the box search 2% (on the never-used stars 51%, 45% and 2%).
- That lead is measured on artificial transits of small stars. On 272 clear **real** single transits that other teams found, mostly around
  Sun-like stars, there is no measurable lead: up to 9.2 hours TransitUNet finds 80%, AstroNet 83%, the box search 36%. Both networks miss most
  transits longer than that (17% and 28% found), because the training had almost none (`results/known_single_transits_2026-12-16.md`).
- TransitUNet has **no** advantage in false alarms: the improved AstroNets pass about as many flipped windows and slightly fewer flares.
- The big drop in upside-down false alarms comes from the **training data**, not from our network: the baseline gains as well.
  It has a price: more flares pass than before."""),
    (CODE, """display(demo.EQUAL_TERMS)
demo.plot_recovery_by_snr(); plt.tight_layout(); plt.show()"""),
    (MD, """## 8. Searching whole light curves
Windows are for training; the real job is to search a whole light curve. The trained network slides over it in
overlapping windows, its per-step transit probabilities are averaged where windows overlap, and every run of steps
above 0.5 becomes an *event* (a dip with a start, an end and a score).

How do we know whether the events are real? We search every test light curve three times:
- **as observed**;
- **flipped** upside down: no planet can make a dip there, so every event is a false alarm;
- **with one injected transit**: so we know exactly what should be found.

The stars are the test split: the network never saw them during training."""),
    (CODE, """member = demo.load_demo_member(DEMO / "runs" / "TransitUNet", device)
test_paths = splits["test"]
found = demo.search_demo(test_paths, member, cfg, stars, device, seed=SEED)
inj = found["injections"]
print(f"{len(test_paths)} light curves; injected transits recovered (SNR >= 7): "
      f"{inj.loc[inj.snr >= 7, 'recovered'].sum()} of {(inj.snr >= 7).sum()}; "
      f"(SNR < 7): {inj.loc[inj.snr < 7, 'recovered'].sum()} of {(inj.snr < 7).sum()}")
demo.false_alarm_table(found, len(test_paths)).round(3)"""),
    (CODE, """# One injected transit the search should find: the light curve and what the network thinks of every time step.
ok = inj[inj.recovered & (inj.snr >= 10)]
row = (ok if len(ok) else inj).sort_values("snr").iloc[0]
t, f = found["injected"]["time"][int(row.lc)], found["injected"]["flux"][int(row.lc)]
fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
ax[0].plot(t, f, ".", ms=2); ax[0].axvline(row.t0, color="C1", lw=1, label=f"injected transit (SNR {row.snr:.0f})")
ax[0].set(ylabel="relative flux"); ax[0].legend(loc="lower left")
ax[1].plot(t, found["injected"]["step_prob"][int(row.lc)].astype(float), lw=1)
ax[1].axhline(0.5, color="gray", ls=":"); ax[1].set(ylabel="transit probability", xlabel="time [BTJD days]")
plt.tight_layout(); plt.show()"""),
    (MD, """## 9. A real planet: TOI-672 b
A confirmed Neptune-size planet that passes in front of its red dwarf every 3.63 days. The network knows nothing
about the period: it has to find every dip on its own, which is what it must do for a planet that crosses only once.
Orange lines: the transit times predicted from the planet's published epoch and period."""),
    (CODE, """kp = demo.KNOWN_PLANET
kp_star = pd.DataFrame([dict(tic=kp["tic"], sector=kp["sector"], radius=kp["radius"], mass=kp["mass"])])
kp_path = demo.download_demo(kp_star, DEMO / "known", workers=1)
kf = demo.search_demo(kp_path, member, cfg, kp_star, device)["real"]
t, f, prob = kf["time"][0], kf["flux"][0], kf["step_prob"][0].astype(float)
n = np.arange(np.ceil((t[0] - kp["epoch_btjd"]) / kp["period"]), (t[-1] - kp["epoch_btjd"]) / kp["period"])
expected = kp["epoch_btjd"] + n * kp["period"]
fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
ax[0].plot(t, f, ".", ms=2); ax[0].set(title=f"{kp['name']}, TESS sector {kp['sector']}", ylabel="relative flux")
ax[1].plot(t, prob, lw=1); ax[1].set(ylabel="transit probability", xlabel="time [BTJD days]")
for a in ax:
    for x0 in expected:
        a.axvline(x0, color="C1", lw=0.8, alpha=0.6)
plt.tight_layout(); plt.show()
kf["events"][["t_mid", "duration_h", "depth", "snr", "score"]].round(3)"""),
    (MD, """## 10. Vetting: is the dip a planet?
Most dips are not planets. Two stars that eclipse each other, instrument jumps and flares also make the light drop.
For every event we measure, from the light curve and the star's size: does the dip survive a second, independent
detrending; how big would the object be (more than 22 Earth radii = a star); is the dip V-shaped (grazing stars); how
long must the orbit be; does the brightness jump across the dip; is there a second dip of another depth. A check
never deletes an event, it adds a *flag* with a reason. Good vetting keeps the injected planets and flags the
false alarms.

The full project adds checks that need other data: the pixel images (is the dip on our star, on a neighbour, or only a passing asteroid?),
catalogues of eclipsing binaries, and the public ExoFOP lists of known candidates."""),
    (CODE, """ev = found["injected"]["events"]
good = inj[inj.recovered & (inj.snr >= 7)]
is_inj = [bool(((good.lc == e.lc) & (good.t0 >= e.t_start) & (good.t0 <= e.t_end)).any()) for e in ev.itertuples()]
vet_planets = demo.vet_events(ev[is_inj], found["injected"], test_paths, stars)
flipped = found["flipped"]["events"]
vet_noise = demo.vet_events(flipped, found["flipped"], test_paths, stars)
print(f"injected planets (SNR >= 7) that pass every check: {vet_planets.passes.sum()} of {len(vet_planets)}")
print(f"false alarms (flipped light curves) that pass:     {vet_noise.passes.sum()} of {len(vet_noise)}")
real = demo.vet_events(found["real"]["events"], found["real"], test_paths, stars).sort_values("score", ascending=False)
real.drop(columns="lc").head(10).round(3)      # events on the real light curves, best score first"""),
    (MD, """These are *events*, not discoveries. The network of this demo saw a few hundred stars; the
project's own list uses two sets of 15 networks, 76,791 light curves and all the checks, and stays private until every dip has
been looked at.

## 11. Challenges, and what we did about them
### False alarms: the open problem of the proposal, now solved
A planet only blocks light, so it can make a dip but never a bump. Turn a light curve upside down, and every dip the network finds there is a false alarm.

| | First networks | Trained with upside-down noise |
|---|---|---|
| Empty upside-down windows that raise an alarm (limit set at 1% on normal ones) | about 10% | about 2% |
| Strong alarms (score 0.9 or more) on upside-down light curves of clean stars | 3,230 | 314 |

The first networks had never seen such noise. We trained again with a quarter of the empty windows turned upside down and labelled "no transit". It cost about 1 point
of recall. It is not perfect: 2% is still twice the 1% of normal windows. The score limit of every search is therefore set so that at most 0.01 upside-down
events per light curve pass (`results/flipped_noise_2026-12-13.md`). The first picture below shows both rows.

### Other challenges
- **A loss that hurt.** The physics head lowered detection from 91% to 87% when it was trained together with the rest. Stopping its
  gradient before the per-step output gave the detection back and kept the estimates of duration and mid-time.
- **A number the network could not know.** On real transits the physics head's duration (typical error 10%) and mid-time (7 minutes) are right, but its
  depth was 5.5 times too large. The network sees each light curve divided by its noise, and nobody told it the noise. When the head names the depth in
  units of the noise instead, the error falls from 46% to 10.5% on artificial and to 14.5% on real transits (only the head was trained again;
  `results/physics_head_repair_2026-12-17.md`). At full scale (5 trainings, `depth_in_noise`) the size error on artificial test transits falls
  from 28% to 6.4% with the same detection (0.897 both; `results/physics_head_run20_2026-12-19.md`). All planet sizes in this project
  come from a direct fit to the dip, so no result changed; on 217 real known transits the depth error falls from 445% to 12%
  (`results/physics_head_noise_2026-12-20.md`).
- **A baseline that did not start.** AstroNet's signal vanished in the untrained network (section 6). A weak baseline would have made our
  network look better than it is, so we repaired it first.
- **Dips that fool the eye.** Two of the best-looking candidates came from stars that dim irregularly in other sectors. And a
  second dip of the same depth proves little: noise alone gave one to 17-42% of control stars.
- **Asteroids that look like planets.** An asteroid that drifts past a star makes the sky around it brighter. The telescope's software then
  subtracts too much light from the star, which leaves a smooth dip of a few hours. In the older sectors 22 of the 35 dips that had passed all
  other checks were such cases. Flipped light curves cannot show this noise, because asteroids only make dips. We now test whether the empty pixels
  around the star lost the same light; this flags none of 1,191 dips of confirmed planets.
- **Few planets to find.** From how common planets are around small stars, all our searches together should find about 48 planets with one or two transits
  (up to 4 Earth radii). They found 16: 14 known ones (12 different, two of them in two searches) and 2 good new dips. That is far too few to be bad luck. The automatic checks are not the
  reason: artificial planets pass them, the pixel ones too, in 80-92% of cases (`results/full_chain_2026-12-17.md`). Our estimate may be too high: for the already known planets with one or two
  transits it promises 18.7, and we found 13, the lowest number that luck still allows (`results/known_planet_yield_2026-12-26.md`). One cause is found: we trained with at most one dip per window, and a second equal dip 1-3 days away
  lowers the detection of the first from 61% to 39% (`results/second_dip_2026-12-23.md`). Training with a second dip in 10% of the transit windows
  largely cures this (58% instead of 23% found on test stars) with no clear loss on single dips (88.8% against 89.7%, `results/two_transit_training_2026-12-24-dose10.md`).
  On 154 real transits of known planets, each next to the planet's previous or following one, it finds 67% instead of 39% (`results/real_neighbours_2026-12-24.md`).
  Only our last search, sectors 31-36, used this training. Another part of the gap is the look by eye: in a
  blind test it rejected none of 20 artificial planets but called 11 of them "unclear" (`results/blind_look_2026-12-20.md`). Also open: the planet
  frequencies themselves. In sectors 99-108 more upside-down dips than real ones (92 against 40) pass the light-curve checks, so the
  list as a whole is not a detection: each candidate needs its own evidence.
- **Stray light after a gap.** The best-looking dip of sectors 85-88 was scattered light right after a data gap, and no check could see it. A new caution
  asks whether the empty pixels changed as strongly as the star during the dip, bright on one side and dark on the other; it marks 1 of 1,234 real planet transits.

- **"Clear" dips that are not clear.** TransitUNet misses 51 of 501 clear test dips, and AstroNet misses 48 of the same 51. They are mostly
  bad luck: noise left only 80% of the depth (100% in the found ones), and points are missing more often. Our own cleaning removes just 8% of these dips.
- **A score is not the chance of a planet.** The networks learned with a transit in every second window. There, 98% of the windows with a score of
  0.9 or more really have one. In the sky we expect a transit in about 1 of 170 windows, so most high scores are noise: a score of 0.96 on
  one window is worth about 13%, and less for small planets (`results/calibration_2026-12-16.md`). That is why the score limit comes from upside-down light curves
  and every dip is checked afterwards.

Three of these stories as pictures (full scale): the alarms on upside-down light curves, the physics head before and after it was told the noise,
and the number of planets expected and found."""),
    (CODE, """for name in ("upside_down", "planet_size", "expected_vs_found"):
    display(Image(filename=str(ROOT / f"docs/img/results/{name}.png"), width=900))"""),
    (MD, """## 12. Limits and future work
- The 2-day detrending does not remove the spots of stars that rotate in about a day.
- Planets with periods under 3 days are mostly missed: their transits are too short for this search. Other pipelines cover them.
- Transits shorter than 1.5 hours are almost never found: 0 of 181 known ones of 1-1.5 hours (`results/known_planet_yield_2026-12-26.md`), because the artificial planets of the training
  data hardly contain such short dips. Training with short dips would hardly help our goal: at most about 1 more planet with one or two
  transits (19 -> 20 expected in sectors 79-108), because planets that cross so rarely have slow, long transits (`results/short_dips_2026-12-22.md`).
- The networks are made for small stars. Transits of bigger stars last longer, and those over about 9 hours are mostly missed. A second look with two
  points averaged into one finds half of them (17% -> 50%) without new training, but costs 3 points on small stars, so the search does not use it
  (`results/two_scales_2026-12-16.md`). Training with 30% of the artificial transits made longer cost 1 point on small stars (0.897 -> 0.887; AstroNet
  0.862 -> 0.842), more than the 1 point allowed before the run, so the search keeps the normal training (`results/wide_transits_2026-12-19.md`).
  It does find more of the long real transits (17% -> 61%, `results/known_single_transits_wide_2026-12-20.md`),
  so a separate network for bigger stars is the likely way.
- Flipped light curves are a strict noise test: real light curves have more upward bumps (flare leftovers) than dips.
- One dip gives only a rough period. From its length and the star's density we can estimate it: on 64 real planets with a measured period the typical error is a factor
  of 1.25, and the error ranges are honest (95% of the true periods lie in the 95% range, `results/period_from_one_dip_2026-12-17.md`). That helps to plan follow-up
  observations, which must confirm any candidate.
- Next: search more sectors (each adds stars, so adds chances); give the network the pixel images as a second input, because they
  show when a dip comes from another star; train on real instrument glitches instead of synthetic flares, which showed no benefit.

See `docs/` and `results/` in the repository for the full-scale search, its vetting and its measurements."""),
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


# AI-assisted (Claude), 26 Dec: a reader on GitHub or Colab sees the results without running anything
def add_outputs(nb: dict, executed: dict) -> list[int]:
    """Copy the saved outputs of a real run into the cells whose code is EXACTLY the same. Returns the code cells left without."""
    done = {"".join(c["source"]): c for c in executed["cells"] if c["cell_type"] == CODE and (c.get("execution_count") or c.get("outputs"))}
    empty = []
    for k, c in enumerate(nb["cells"]):
        if c["cell_type"] != CODE:
            continue
        run = done.get("".join(c["source"]))
        if run is None:
            empty.append(k)
        else:
            c.update(outputs=run["outputs"], execution_count=run["execution_count"])
    return empty


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", action="append", default=[], help="an executed copy of this notebook (results/kaggle/<date>/outputs/notebook/"
                    "executed.ipynb); without it the outputs already saved in the notebook are kept where the code did not change")
    a = ap.parse_args(argv)
    nb = build()
    for f in a.outputs or ([OUT] if OUT.exists() else []):
        add_outputs(nb, json.loads(Path(f).read_text(encoding="utf-8")))
    empty = [k for k, c in enumerate(nb["cells"]) if c["cell_type"] == CODE and not (c["outputs"] or c["execution_count"])]
    print(f"code cells without saved outputs: {empty or 'none'}")
    for k, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{k:02d}"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    sys.exit(main())
