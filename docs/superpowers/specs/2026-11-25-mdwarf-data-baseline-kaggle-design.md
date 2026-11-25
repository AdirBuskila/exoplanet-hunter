# Design: M-dwarf data set, real-sample baseline, Kaggle daily GPU runs

Date: 25 Nov 2026. Status: approved by Adir, 25 Nov 2026.
Covers steps 1-3 of the work order. Steps 4+ (AstroNet CNN baseline, the custom model,
vetting) get their own designs later.

## Why
The pipeline works on a 25-light-curve smoke-test sample. Before any training we need:
(1) the real target sample, (2) real baseline numbers for the 7 Jan proposal, and
(3) a GPU we can use every day without sitting at the browser. Colab's free tier can't be
started unattended (no API, robot checks), so Kaggle is the GPU (Adir's choice, 25 Nov).

## Goals
- A list of M-dwarf stars observed at 2-min cadence by SPOC in the newest TESS sectors,
  downloaded and stored as the existing `.npz` format.
- Box-search baseline numbers (ROC AUC, recall at 1% FPR, completeness vs SNR) on that sample.
- A Kaggle GPU job that a Claude Code scheduled task starts once a day, with results copied
  back into `results/`.

## Non-goals
- No model training beyond a GPU smoke test. The AstroNet CNN is step 4; the custom
  architecture is Adir's and is designed with him.
- No commits or pushes unless Adir asks. Nothing public: Kaggle datasets and notebooks stay private.

## Anti-goals (would count as failure even if it "works")
- Training stars leaking into validation/test (split stays by star).
- Known planets or eclipsing binaries left unmasked in training windows labelled "no transit".
- The scheduled task burning the weekly GPU quota on runs that do nothing useful.

## Facts found (MAST query, 25 Nov 2026)
- SPOC 2-min light curves exist for sectors 99-107 (13,000 each) and 108 (10,802, still being
  released). Sectors 109+ have none yet. "Newest sectors" = **99-108** (TESS Year 8).
- Existing `.npz` files are about 180 KB per (star, sector).

## Approaches considered
- **Kaggle API, scheduled from this PC (chosen).** `kaggle kernels push` runs a notebook on a
  Kaggle GPU with nobody watching; a local Claude Code scheduled task starts it daily and reads
  the output. Needs the PC on at the scheduled time.
- Colab driven through Chrome: rejected. No official API, robot checks we must not solve,
  free tier is meant for interactive use.
- Kaggle's own built-in notebook scheduler: possible fallback, but it can't copy results back
  here or write a report, and it re-runs a fixed version of the notebook.

## Design

### 1. Target list and download
- New `src/transit_hunter/targets.py` + `scripts/04_build_target_list.py`:
  1. Query MAST for all SPOC 120-s light curves in sectors 99-108 -> TIC IDs and sectors.
  2. Look up those TIC IDs in the TESS Input Catalog (TIC v8.2) in batches.
  3. Keep M dwarfs: **Teff <= 3900 K and (logg >= 4.5 or R* <= 0.65 Rsun)**.
  4. Flag (don't drop) TOI hosts (ExoFOP table) and known eclipsing binaries (TESS EB catalogue,
     Prsa et al. 2022). Training uses unflagged stars; flagged ones are kept for evaluation
     (recovery of known single-transit TOIs) and as hard negatives later.
     The EB catalogue only covers sectors 1-26, and the TOI table misses CTOIs and planets that
     never became TOIs, so also flag hosts in the NASA Exoplanet Archive and the ExoFOP CTOI table,
     and run an automatic **dip screen**: box search on each light curve; any dip above
     SNR 15 (well above what we hope to find) flags that light curve `has_deep_dip`. Flagged
     light curves are left out of training negatives only; they are still searched.
  5. Write `data/catalogs/mdwarf_targets.csv` (tic, sector, teff, radius, logg, mass, tmag,
     is_toi, is_ctoi, is_known_planet, is_eb, has_deep_dip).
- Download: extend `download_star` with a `sectors=` filter so we fetch only sectors 99-108,
  and a new `scripts/05_download_targets.py` that runs 4-8 downloads in parallel threads,
  is resumable (skips existing files) and logs failures to retry later.
- Expected size: a few thousand stars x up to 10 sectors; about 15k-30k light curves,
  **about 3-6 GB of `.npz`**. The script prints the real count and size before starting and
  stops if free disk drops below 20 GB.
- Defaults kept from `PipelineConfig`: 10-min bins, 1024-point (7.1-day) windows. These are
  still open decision 2; changing them later only means rebuilding windows, not re-downloading.

### 2. Baseline on the real sample
- Extend `scripts/03_baseline_check.py` with `--targets` to run on the M-dwarf sample's
  test split (by star, existing `split_by_star`, seed 42). It must score only the test-split
  windows (the current script scores every window, so its 22 Nov numbers aren't test numbers).
- Headline number: **clean stars only** (no flag set). Flagged stars are reported separately
  later, once the vetting step can mask EB eclipses.
- Injection settings: **each star's own TIC radius and mass** set its density
  (rho = M / R^3, solar units). `InjectionDataset` takes a per-star table (tic -> R*, rho*)
  and draws the transit duration from that star's density instead of `rho_star_range`.
  The planet is drawn in Earth radii (log-uniform 0.8-12 R_earth) and converted to Rp/Rs with
  the star's radius, so the injected planets are physically sized. The injected parameters
  (Rp, Rp/Rs, b, duration, rho*) are stored with each example: the physics decoder will need
  them as targets later. Stars missing TIC radius or mass fall back to an M-dwarf range
  (rho 5-40x solar, R* 0.1-0.6 Rsun) and are counted in the output.
- Output: `results/baseline_mdwarf.json` (ROC AUC, recall at 1% FPR, completeness per SNR bin)
  and `results/baseline_mdwarf_completeness.png`.

### 3. Kaggle daily GPU runs
- One-time setup by Adir: Kaggle account with verified phone (needed for GPU), API username and key in the project `.env` (git-ignored; template in `.env.example`). Claude never handles the token.
- Add `kaggle` to the `dev` extras in `pyproject.toml`.
- Private Kaggle dataset `transit-hunter-data`: the `src/` package as a wheel plus the processed
  `.npz` files and catalogs. `scripts/kaggle_sync_data.py` creates it once, then uploads a new
  version only when files changed.
- Kaggle notebook `kaggle/job/` (notebook + `kernel-metadata.json`: private, GPU on, internet on,
  dataset attached). The notebook reads a small `job.yaml` saying what to run. For now the
  only job is a **smoke test**: print GPU type, install the package, run the offline tests,
  time one forward/backward pass of a tiny 1D CNN on GPU vs CPU, write `outputs/summary.json`.
  Step 4 replaces the job with CNN training.
- `scripts/kaggle_run.py`: push the notebook, poll its status every few minutes, download outputs
  to `results/kaggle/<YYYY-MM-DD>/`, append the run time to `results/kaggle/gpu_hours.csv`.
  **Budget guard:** skip the run if the hours logged since the last Saturday 00:00 UTC (Kaggle's
  weekly reset) plus the job's time limit would pass 25 hours. Kaggle's API doesn't report the
  quota, so this local log is our only count.
- Claude Code desktop scheduled task "kaggle-daily-gpu": every day at 09:00 local time (Adir, 25 Nov).
  It runs `kaggle_run.py`. That script **only pushes when something changed** since the last
  successful run (a hash of `job.yaml`, the code wheel and the dataset version); otherwise it
  logs "nothing new" and exits, so no GPU time is spent. The task then reads `summary.json`, writes `results/kaggle/<date>/report.md`
  (what ran, how long, key numbers, errors), and stops there. It doesn't edit code, commit or
  start extra runs. If the PC is off, that day is skipped.

### Housekeeping
- All new code marked `# AI-assisted (Claude): ...`; `docs/AI_USAGE.md`, `CLAUDE.md`,
  `docs/PLAN.md` updated.
- Offline tests for the M-dwarf filter, the sector filter and the budget guard.

## Decided by Adir
- GPU platform: Kaggle, scheduled daily (25 Nov 2026).
- Target sample: M dwarfs in the newest TESS sectors (25 Nov 2026).
- Injected transits use each star's own TIC radius and density (25 Nov 2026).
- Daily run at 09:00; design approved (25 Nov 2026).

## Claude's calls (Adir can change any)
- Sectors 99-108, SPOC 2-min only (FFI/TESS-SPOC 200-s light curves could add many more
  M dwarfs later).
- M-dwarf cut Teff <= 3900 K plus a dwarf check on logg or radius.
- TOI hosts and EBs are flagged, not dropped.
- 25 GPU-hours/week budget; smoke test as the first daily job.
- Extra known-planet sources (Exoplanet Archive, CTOIs) and the SNR-15 dip screen.
- Daily task pushes only when job, code or data changed.
- Baseline headline on clean stars only, test split only.
- Planet sizes drawn in Earth radii (0.8-12 R_earth); M-dwarf fallback range for stars
  missing TIC values.


## Left to the builder
- Thread count, retry policy, exact batch size for TIC queries.
- Poll interval and timeout handling in `kaggle_run.py`.
- File layout inside the Kaggle dataset.
