# Single-Transit Exoplanet Hunter

![One dip, no repeat: a planet crossing a red M-dwarf star once, and the dip it leaves in the light curve](docs/img/deck/01-title.jpg)

Deep Learning course final project (HIT 60311) — Adir Buskila.

A neural network that searches TESS light curves for planets seen crossing their star only once.
Standard planet searches need repeating dips, so long-period planets are often missed.

> **AI use.** The infrastructure code in this repository was written with Claude (Anthropic) and is
> marked `# AI-assisted (Claude)` at the top of each file. See `docs/AI_USAGE.md`.

## The idea in five slides
From the proposal deck in [`presentation/`](presentation/): reveal.js with WebGL graphics. Run `presentation/present.cmd` to show it, or open [`presentation/deck.pdf`](presentation/deck.pdf).
The numbers are from the proposal (25 Nov 2026); newer results are in [`results/`](results/).

| | |
|---|---|
| ![Standard pipelines fold on the period; a planet with one dip has no period to fold](docs/img/deck/02-the-gap.jpg) | ![Real noise, fake planets: transits injected into real light curves](docs/img/deck/03-injection.jpg) |
| **The gap.** Searches stack repeating dips; one dip has nothing to stack. | **Training data.** Synthetic transits in real TESS noise, sized to each star. |
| ![A CNN sees the dip, a transformer sees the window, a physics decoder explains it](docs/img/deck/04-architecture.jpg) | ![The box filter finds the obvious ones; mid-strength dips are the gap](docs/img/deck/05-baseline.jpg) |
| **The model.** CNN for the dip's shape, transformer for context, physics head for the fit. | **The bar to beat.** The classic box search finds 11% of dips at signal-to-noise 10-15. |
| ![The most convincing fake single dip: a binary star](docs/img/deck/06-binary-stars.jpg) | |
| **The main false positive.** Eclipsing binary stars, and how the screen catches them. | |

## Layout
```
src/transit_hunter/   the Python package
  config.py           paths and pipeline settings (cadence, window length, injection ranges)
  catalog.py          ExoFOP TOI table; masks transits of already-known candidates
  download.py         downloads TESS light curves (lightkurve) into small .npz files
  preprocess.py       cleaning, binning, detrending, normalization
  inject.py           synthetic transits (batman)
  dataset.py          PyTorch dataset: real light-curve windows + injected transits
  baseline.py         box-search baseline, BLS wrapper, metrics
  targets.py          M-dwarf target list, known-object flags, deep-dip screen
  kaggle_ops.py       Kaggle credentials, weekly GPU-hour budget, notebook conversion
scripts/              numbered command-line steps
tests/                offline tests (no network)
kaggle/job/           the GPU job: job.yaml (what to run) + job_notebook.py (the Kaggle notebook)
notebooks/            the final course notebook will live here
data/                 downloaded data (not in git)
results/              figures and metrics
docs/                 plan, research report, AI-usage log
```

## Setup
```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
.venv/Scripts/python.exe -m pytest -q
```

## Pipeline
```powershell
.venv/Scripts/python.exe scripts/01_fetch_catalog.py            # ExoFOP TOI table
.venv/Scripts/python.exe scripts/02_download_lightcurves.py --n 20
.venv/Scripts/python.exe scripts/03_baseline_check.py           # dataset + box-search baseline (test split)
```

Real sample (M dwarfs, TESS sectors 99-108, SPOC 2-min):
```powershell
.venv/Scripts/python.exe scripts/04_build_target_list.py        # data/catalogs/mdwarf_targets.csv
.venv/Scripts/python.exe scripts/05_download_targets.py         # hours; safe to stop and restart
.venv/Scripts/python.exe scripts/06_screen_dips.py              # flag light curves with very deep dips
.venv/Scripts/python.exe scripts/03_baseline_check.py --targets # baseline on clean M dwarfs
```

## GPU on Kaggle
Put your Kaggle username and API token in `.env` (copy `.env.example`; `.env` is never committed).
```powershell
.venv/Scripts/python.exe scripts/kaggle_sync_data.py            # upload code + data to a private Kaggle dataset
.venv/Scripts/python.exe scripts/kaggle_run.py                  # run kaggle/job on a Kaggle GPU, fetch results
```
A Claude Code scheduled task (`kaggle-daily-gpu`) runs `kaggle_run.py` every day at 09:00 and writes
`results/kaggle/<date>/report.md`. It skips the run when nothing changed and keeps the week under
25 GPU-hours (Kaggle's week starts Saturday 00:00 UTC). The PC must be on at 09:00.

## How one training example is made
1. Cut a window from a real light curve (default: 1024 points at 10-minute cadence, about 7 days).
   Windows that overlap a known TOI transit are skipped.
2. With probability 0.5, multiply it by a synthetic transit with random size, duration and timing.
   On the M-dwarf sample the transit is sized to the star: its TIC radius and density (mass / radius^3)
   set the depth and duration; the planet is 0.8-12 Earth radii.
3. Remove slow trends with a 2-day running median, then scale to unit noise.
4. The label, the in-transit mask and the true transit parameters are known exactly.

Train/validation/test splits are by star, so the same star never appears in two splits.
