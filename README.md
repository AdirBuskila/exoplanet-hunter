# Single-Transit Exoplanet Hunter

![One dip, no repeat: a planet crossing a red M-dwarf star once, and the dip it leaves in the light curve](docs/img/deck/01-title.jpg)

Deep Learning course final project (HIT 60311) — Adir Buskila.

A neural network that searches TESS light curves for planets seen crossing their star only once.
Standard planet searches need repeating dips, so long-period planets are often missed.

> **AI use.** The code in this repository (pipeline, networks, experiments, vetting) was written with Claude (Anthropic) and is
> marked `# AI-assisted (Claude)`. Claude also ran most experiments on its own. What was done when: [`docs/AI_USAGE.md`](docs/AI_USAGE.md);
> every decision with its reason: [`docs/AUTO_DECISIONS.md`](docs/AUTO_DECISIONS.md).

## Results so far (26 Dec 2026)
Main number: how many clear transits (signal-to-noise ratio of at least 7) are found when 1% of the empty windows give a false alarm.

| Method | Artificial transits, 7,074 never-used M dwarfs | Real single transits up to 9.2 h (217) | Longer real ones (55) |
|---|---|---|---|
| **TransitUNet** (ours) | **93.2%** | 79.5% | 17% |
| AstroNet-style CNN (strongest of 3 versions) | 91.8% | 83.3% | 28% |
| Box search (classical) | 67.3% | 36.4% | 45% |

![Share of artificial transits found, by strength of the dip: TransitUNet leads for faint dips](docs/img/results/recovery_by_snr.png)

- The lead over AstroNet is real but small: **1.4 points (95% range 0.6 to 2.1)** on stars that no training, tuning or comparison ever used ([`fresh_stars`](results/fresh_stars_2026-12-26.md)). On the test
  split that we used during the development it looked bigger, 89.7% against 86.2% (3.6 points, 1.4 to 5.7). Likely reasons: about 20 comparisons on the same 501 transits favour the chosen network, other stars, and luck; we did not separate them. The figure above still shows that split.
  On real transits found by other teams, mostly around Sun-like stars, there is
  **no measurable lead**. Details: [`model_results`](results/model_results_2026-11-29.md), [`known_single_transits`](results/known_single_transits_2026-12-16.md).
- The transformer's gain in finding dips is **not confirmed**: 0.6 points on the never-used stars (95% range -0.2 to 1.5, against an equally big network without it); on the development split it looked like
  2 points. There it did mark the place of a dip more exactly. And it uses the context it was built for: if the light curve farther than 12 hours from the dip is put in random order, TransitUNet finds 10 points fewer dips (4 to 19) than in a control
  where that part is only reversed; for an equally big network without transformer it makes no difference. Details: [`context_use`](results/context_use_2026-12-17.md).
- The search of 17,284 light curves (sectors 99-108) ends with 10 stars that pass all automatic checks; by eye, 1 is promising and 4 are unclear. Sectors 73-98
  (about 32,600 more light curves) gave no promising new candidate; the best-looking dip there was stray light after a data gap, now caught by a check. Sectors 25-30
  (13,927 more) gave one good dip, which repeats about every 18 days, and 4 unclear ones ([`sectors_25_30`](results/sectors_25_30_2026-12-23.md)).
  Candidates are not discoveries; no names are published here.
- Fewer planets than expected: from planet frequencies around small stars, all searches together should find about 37 planets with one or two transits; we found
  12 (9 known ones, one of them in two searches, and 2 good new dips, [`numbers`](results/sectors_25_30_2026-12-23.md), [`literature`](results/literature_2026-12-24.md)). **Our estimate is too high, at least in part:** of the known planets with a listed period it promises 14.8 and we found 9.
  One cause is found: the networks were trained with at most one dip per 7-day window, and a second equal dip nearby lowers the detection of the first from 61% to 39%
  ([`second_dip`](results/second_dip_2026-12-23.md)). A second dip in 10% of the training windows with a transit largely cures this on test stars (23% to 58% found), with no
  clear loss on single dips (0.888 against 0.897). On 154 real transits of known planets it works too: 39% to 67% found next to the neighbouring transit ([`real_neighbours`](results/real_neighbours_2026-12-24.md)). It is the recommended setting for a future search; ours used the older training ([`two_transit_training`](results/two_transit_training_2026-12-24-dose10.md)). For known planets without such a neighbour the estimate holds (8.4 expected, 9 found); with one, 6.4 were expected and none found.
  Searching 1,255 light curves of known planet hosts again without their known dips found no hidden planet ([`known_hosts_again`](results/known_hosts_again_2026-12-23.md)). How much of the gap this closes is not calculated yet. Another part is our caution: in a blind test the look by eye
  rejected no artificial planet but called half of them "unclear" ([`blind_look`](results/blind_look_2026-12-20.md)). Artificial planets pass every check, pixel checks included, in 80-92% of cases.
  Blind spot: dips shorter than 1.5 hours are almost never found (0 of 119);
  closing it would add at most about 1 planet of the kind we look for ([`short_dips`](results/short_dips_2026-12-22.md)).
  Details: [`full_chain`](results/full_chain_2026-12-17.md), [`known_planet_yield`](results/known_planet_yield_2026-12-23.md).
- Two repairs tested on 19 Dec: giving the physics head the noise level cuts its planet-size error from 28% to 6% with the same detection (now recommended,
  [`physics_head_run20`](results/physics_head_run20_2026-12-19.md)); training with longer transits costs 1-2 points on M dwarfs, so it is not used
  ([`wide_transits`](results/wide_transits_2026-12-19.md)).
- Try it: [`notebooks/transit_hunter.ipynb`](notebooks/transit_hunter.ipynb) downloads a small sample, trains both networks and runs a small search
  (10-15 minutes on a Kaggle T4 GPU).

| | |
|---|---|
| ![Every training as one dot](docs/img/results/every_training.png) | ![False alarms on upside-down light curves before and after training with them](docs/img/results/upside_down.png) |
| **Which part helps.** Development stars: without the transformer about 2 points fewer (0.6 and not proven on new stars); the physics head hurts if it is trained jointly. | **Upside-down test.** No planet can make a bump, so every alarm there is false. |
| ![Depth of real transits by the physics head, before and after the repair](docs/img/results/planet_size.png) | ![Expected and found planets](docs/img/results/expected_vs_found.png) |
| **The repaired physics head.** Once it is told the noise, its depths of real transits are right. | **Fewer planets than expected**, see above. |

The figures come from `scripts/53_report_figures.py` and `results/figures_data.json`.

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

## How the network works
Step by step, in plain words, with the output of every layer for one light curve: [`docs/MODEL_EXPLAINED.md`](docs/MODEL_EXPLAINED.md).

## Layout
```
src/transit_hunter/   the Python package
  data                catalog, targets, download, preprocess, inject, augment, dataset
  networks            model (TransitUNet, AstroNetCNN), torch_transit (differentiable transit), losses, metrics, train
  baseline            baseline.py: box search
  search              search.py: whole light curves, 15 cross-fitted networks, events; two_scales.py: second, coarser look
  vetting             vetting, centroid, background (asteroids), source_star, neighbours, exofop, vsx, dippers, bursts,
                      candidates, fpp (TRICERATOPS), yields (expected number of planets), known_transits (test on real ones)
scripts/              numbered steps; each file starts with what it does and how to run it
notebooks/            the course notebook (built by scripts/19_build_notebook.py)
tests/                offline tests (no network)
kaggle/job/           the GPU job: job.yaml (what to run, with the history of all runs) + job_notebook.py
presentation/         proposal deck, and the draft deck of the final video
data/                 downloaded data (not in git)
results/              tables and figures
docs/                 plan, research report, decisions, AI-usage log
```

## Setup
```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
.venv/Scripts/python.exe -m pytest -q
```

## Pipeline
All commands: `.venv/Scripts/python.exe scripts/<name>`; the options are explained at the top of each script.

| Step | Scripts |
|---|---|
| Star list and light curves (hours; safe to stop and restart) | `01_fetch_catalog`, `04_build_target_list`, `05_download_targets`, `06_screen_dips` |
| Box-search baseline | `03_baseline_check --targets` |
| Training (GPU) and comparison of networks | `kaggle_run`, then `26_compare_runs`, `27_star_bootstrap` |
| Search of whole light curves | `09_crossfit_folds`, GPU job `search` or `20_search_local`, then `10_search_report` |
| Checks of the dips found | `15_candidate_table` (runs all automatic checks), `18_vetting_sheets`, `23_other_sectors` |
| Expected number of planets | `33_expected_yield` |
| Test on real known single transits | `38_known_single_transits`, `39_two_scales` |
| Honest probabilities; does the network use the context | `40_calibration`, `41_context_use` |

## GPU on Kaggle
Put your Kaggle username and API token in `.env` (copy `.env.example`; `.env` is never committed).
```powershell
.venv/Scripts/python.exe scripts/kaggle_sync_data.py            # upload code + data to a private Kaggle dataset
.venv/Scripts/python.exe scripts/kaggle_run.py                  # run kaggle/job on a Kaggle GPU, fetch results
```
A Claude Code scheduled task runs `kaggle_run.py` several times a day. It skips the run when nothing changed and keeps the week under
25 GPU-hours (Kaggle's week starts Saturday 00:00 UTC).

## How one training example is made
1. Cut a window from a real light curve (default: 1024 points at 10-minute cadence, about 7 days).
   Windows that overlap a known TOI transit are skipped.
2. With probability 0.5, multiply it by a synthetic transit with random size, duration and timing.
   On the M-dwarf sample the transit is sized to the star: its TIC radius and density (mass / radius^3)
   set the depth and duration; the planet is 0.8-12 Earth radii.
3. Remove slow trends with a 2-day running median, then scale to unit noise.
4. The label, the in-transit mask and the true transit parameters are known exactly.

Train/validation/test splits are by star, so the same star never appears in two splits.
