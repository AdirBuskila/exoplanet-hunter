# Single-Transit Exoplanet Hunter — notes for Claude

Final project of Adir Buskila for the Deep Learning course (HIT, course 60311, lecturer Idan Tobis).
This file is the hand-over for future chats. Keep it current when decisions change.

## Goal
Find planets that TESS saw cross their star only once ("single transits") or twice far apart ("duo
transits"). Standard pipelines look for repeating dips and mostly skip these. Adir also wants a real
scientific contribution: a vetted list of new candidates submitted to ExoFOP, and possibly a short
Research Note (RNAAS). Candidates are "candidates not on ExoFOP as of <date>", never "discoveries";
confirmation needs follow-up by other teams.

## Course requirements and dates
- Individual project. Novel application, CUSTOM architecture with justification, dataset with
  preprocessing/augmentation, PyTorch notebook shared publicly, at least one baseline, analysis of
  challenges and future work, 10-15 minute YouTube video.
- Proposal due Thu 7 Jan 2027 11:04. Final submission Sun 14 Feb 2027 18:05 (Moodle).
- Course Moodle: https://md.hit.ac.il/course/view.php?id=27857
- AI policy (binding): AI-written code is allowed if it is marked (`# AI-assisted (Claude): ...`),
  understood by Adir, and described in an AI-usage appendix. Hiding AI use, or submitting AI work with
  no understanding or contribution from Adir, is an integrity violation. Adir, 16 Dec: there is
  NO oral exam, only the video; frame explanations around what he says there. So: explain what you build, keep `docs/AI_USAGE.md` current, and leave design
  decisions and written analysis to Adir (ask him; edit his answers for accuracy, don't invent them).

## Planned approach
- Model (built 29 Nov, design `docs/superpowers/specs/2026-11-29-model-architecture-design.md`):
  TransitUNet = 1D U-Net encoder (1024 -> 64 tokens) + 4-layer transformer bottleneck + decoder, three
  heads: per-time-step transit logits, window logit, physics head (Rp/Rs, b, duration, t0 -> the
  differentiable transit model in `torch_transit.py` redraws the dip). 1.6M parameters.
  Adir decided: physics decoder = second head. Everything else was Claude's proposal that Adir accepted
  without reviewing details; walk him through it before he defends it.
- Training data: real TESS light curves + synthetic transits injected with `batman`.
- Baselines: box-search matched filter (done, `baseline.py`), AstroNet-style 1D CNN (`model.AstroNetCNN`).
- Evaluation: injection-recovery completeness vs SNR/depth, ROC AUC, recall at 1% FPR, calibration,
  recovery of known single-transit TOIs (109 in the ExoFOP table on 2026-11-22).
- Training: injected transits + synthetic flares/spots as negatives (`augment.py`), SNR curriculum
  (floor 15 -> 0 over 60% of epochs), time reversal, ensemble of 5 + temperature scaling planned.
  "Findable" = SNR >= 7; checkpoints chosen by val recall at 1% FPR on findable transits.
  Ablations planned: no recon loss, no physics head, no flares/spots.
- **The full diary of all runs is in `docs/HISTORY.md`** (read the part you need, not all of it). Below: the state on 26 Dec 2026.

### 28 Dec 2026 (these win over everything below)
- Adir: the project is finished, only the submission is left. Scheduled task `kaggle-daily-gpu` is PAUSED (he asked to delete it; the app only allows that from another session). No more runs.
- Submission package: `submission/` (private, not in git): checklist, answer sheet, corrected proposal, what to do afterwards. The AI appendix may be at most half a page.
- Adir, 28 Dec: the proposal is uploaded, working alone is fine (the project page says "in pairs"), and a poster IS required (PDF + PowerPoint; video QR code still missing). The AI policy lets the lecturer ask for oral explanations.
- ExoFOP takes new candidates only after a peer-reviewed publication, and RNAAS no longer takes simple candidate notes (checked 28 Dec): don't promise either.

### PRIORITIES since the audit of 26 Dec 2026 (these win over every older "next" in this file, in HISTORY and in AUTO_DECISIONS)
- The science is good enough for the course; what is missing is ADIR: his own answers, his own text, the video. `docs/FOR_ADIR.md` has the dates and the seven things he must understand and answer.
  The list of allowed experiments (runs 25c, 26, 27, sectors 31-36) is DONE since 26 Dec. No new ones.
- **FREEZE on Sun 10 Jan 2027**: after that no training, search, test or changed number, except the repair of an error. What is not finished then is left out.
- `scripts/66_fresh_stars.py` (26 Dec) is the one-time check on 8,000 stars no training, tuning or comparison ever used. Result: `results/fresh_stars_2026-12-26.md`. NEVER repeat it with other stars or choose a setting from it.
- The upside-down test is not circular in effect, although the networks were trained with upside-down noise: at the cut of sectors 99-108 the clean stars give 39 events the right way up and 122 upside down
  (`results/candidates_search_2026-12-15_2026-12-15.md`), so even if EVERY real event were noise, the true rate (0.003 per light curve) is below the one we use (0.008).
- The notebook now shows the code of the network, the reasons for each part and the saved outputs of a Kaggle run. `19_build_notebook.py` keeps saved outputs of unchanged cells; new ones: `--outputs <executed.ipynb>`.

### State (26 Dec 2026, 15:30; the older run entries are word for word at the end of `docs/HISTORY.md`)
- ALL trainings and searches are finished and in README, notebook, figures, slides, video draft and poster. The last Kaggle job (run 28, notebook on a fresh clone, 26 Dec) worked; its outputs are saved in the notebook. Nothing is open on Kaggle.
- FINAL TOTALS: 76,791 light curves searched (sectors 25-36, 73-109). 47.7 planets with 1-2 transits expected, 16 found = 14 known (12 different) + 2 keeps; 12 unclear. Every other total in this file or in HISTORY is older.
- Known planets as a check (`results/known_planet_yield_2026-12-26.md`): 18.7 expected, 13 found (13-24): just passes, failed on 23 Dec (14.8 and 9). Say "our estimate may be too high".
- Sectors 31-36 were searched with the networks `data/processed/models_cf_two10` (second dip in training), all older sectors with `cf_inv` (at most one transit per window: a second dip nearby hides the first, 61% -> 39% found). Say "no clear loss", never "no loss".
- Run 26: AstroNet with the same new training 0.861, ours 0.888: lead 2.7 points (0.2 to 5.5), development stars. Run 27, tuning: 91.0-91.8% on the validation stars, no real difference.
- Totals change in: `YIELDS` in script 53 (`--collect`), `make_video_deck.py`, `19_build_notebook.py`, `poster/build_poster.py` (if `uv` fails on a locked file: temporary venv with python-pptx and segno; then look at the PDF).
- Don't propose again: retraining for dips < 1.5 h, more light-curve-only tests of the unclear dips, lowering the cut. Never write an exact period of a private dip in a public file (`55_public_check.py` runs in every full test). Full tests fastest as 5 parallel pytest processes (~40 s).
- PUBLIC HISTORY WAS REWRITTEN on 24 Dec with Adir's approval: never push the older 24 Dec commits again.
- THE PC CRASHES (hardware error 0x124, 21 unclean shutdowns 3 Nov - 25 Dec): one heavy job at a time, commit early. It sleeps on battery.

### Detector (settled)
- TransitUNet with `model_kw: {detach_locator: true}`, trained with `pipeline: {p_neg_invert: 0.25}` (flipped noise as negatives). Adir chose: keep the physics head, then try detaching it; run 6
  showed that joint training costs 4 points of detection and that detaching at the locator gives them back.
- MAIN NUMBER since 26 Dec, on 7,074 never-used stars: findable recall at 1% false alarms 0.932 against 0.918 for the best AstroNet (batch norm) and 0.673 for the box search: lead 1.4 points (0.6 to 2.1). SNR 6-8: 51% / 45% / 2%.
  On the development test split (1,184 stars, used for ~20 comparisons) it was 0.897 against 0.862, 3.6 points (1.4 to 5.7), one network against one: name it only as the development number. Groups of five there: 2.2 points
  (0.2 to 4.6). Always name both. On 272 REAL known transits (mostly Sun-like stars) there is no measurable lead (79.5% vs 83.3% up to 9.2 h). Longer transits are mostly missed; training with longer transits (run 19) costs 1-2 points on M dwarfs, so it is not used.
- The transformer: its gain in FINDING dips is NOT confirmed (+0.6 points, -0.2 to 1.5, on the never-used stars; +2 on the development split); clearly better at locating (development split), not a matter of size; only it uses the order of the far light curve (10 points beyond the control; never quote the raw losses).
  Redraw loss, synthetic flares/spots: no measurable benefit.
- Physics head: duration and mid-time are right. In the models the searches used its DEPTH / Rp/Rs IS USELESS (never told the noise level): never use the column `rp` of search outputs; sizes come
  from the trapezoid fit. Cure `model_kw: {depth_in_noise: true}` (still off by default in code) is the RECOMMENDED setting since run 20 (19 Dec): Rp/Rs error 6.4% instead of 28.2%, same recall,
  b slightly worse (0.178 vs 0.165). The redraw loss stays on but has no measurable benefit.
- A score of 0.96 is not "96% planet" (about 13% for one window at the real rate). Adir's rule for the cut: lowest score with <= 0.01 flipped noise events per light curve.

### Searches (the 15 `cf_inv_f{fold}_s{seed}` models, sectors 31-36 the 15 `cf_two10`; each clean star is scored only by its own fold's models)
- Fold table `data/catalogs/crossfit_folds.csv` (sha256 9df074d19c1ab4cc824a5a5eb85aa51e28039f015603d3703a24087b85011e9b): NEVER rewrite it, nor `data/catalogs/exofop_toi.csv` (the trained models' masks depend on both).
- Sectors 99-108 (main list, search 2): cut 0.96, private `results/candidates/search_2026-12-15/`: 1 star "keep", 4 unclear. Sectors 89-98 ("older"): cut 0.97, 0 keep, 1 unclear. Sector 109: nothing.
  Sectors 85-88 (17 Dec): cut 0.93, 0 keep, 2 unclear, private `results/candidates/search_2026-12-17_s85_88/`.
  Sectors 79-84 (20 Dec): cut 0.97, 0 keep (the periodic one was downgraded 21 Dec: grazing, too large), 1 unclear (the second was a listed CTOI), private `results/candidates/search_2026-12-20_s79_84/`.
  Totals: see STATE above. The automatic checks are not the reason for the shortage (script 47: injected planets up to 4 R_earth pass ALL of them in 80-92%, `results/full_chain_2026-12-17.md`).
  The yield table knows nothing about dips < 1.5 h (no injections there): use `33_expected_yield.py --pass-curve results/candidates/full_chain/pass_curve.csv --min-hours 1.5`. The look by eye (script 48) rejects no planet but calls half of them unclear. Don't lower the cut.
- How to search more sectors on the CPU (no GPU needed): `34_new_sector.py --sector N` (safe to repeat until `data/catalogs_sNNN/complete.txt` exists), `34_new_sector.py --merge N M ... --name <name>`,
  `20_search_local.py --models data/processed/models_cf_inv --catalog-dir data/catalogs_<name> --lc-dir data/processed/lc_<name> --fold-sha256 9df0...11e9b --out results/kaggle/<date>/local_search_<name>`
  (1.5-5 h; every finished part is kept in `<out>/parts/`: start the same command again after a stop), `10_search_report.py --outputs <out> --rules 0.5 45 --lc-dir --catalog-dir --md results/search_<date>_<name>.md --private
  results/candidates/search_<date>_<name>`, `15_candidate_table.py --events <private>/events.csv --min-score <cut> --date <d> --lc-dir --targets data/catalogs_<name>/mdwarf_targets.csv --centroid`,
  `33_expected_yield.py --lc-dir --targets --md`, then sheets (18), other sectors (23), and a look by eye. The main list and folds never change.
- Vetting = `15_candidate_table.py` (light-curve checks, neighbours, ExoFOP, VSX, centroid, source star, dippers, many stars at once, asteroids/background, caution `uneven_sky` = stray light, mostly after gaps). Always look at a star in ALL its sectors
  (script 23's pictures) before believing a dip. TRICERATOPS (28) is information only. A matching second dip is NOT evidence (17-42% by chance).
- SIZE AND PERIOD FROM ONE DIP (17 Dec): `single_period.py`; tested on 64 real planets with published periods (`44_period_from_one_dip.py`, ranges honest, typical period error x1.25). ExoFOP's period of a planet seen twice
  is often only the gap between the two dips (2-58 times too long): never use it as the truth. `45_candidate_facts.py` writes private fact sheets (`results/candidates/facts/`, 6 stars done, for the one of S89-98 the fit failed; `--targets` for other sectors).
- Eclipsing binary found behind another team's single-transit CTOI: Adir reports it to ExoFOP himself around Feb 2027; remind him early February, send nothing.

### Kaggle
- Each job is written into `kaggle/job/job.yaml` with a comment block; the watcher only pushes when it or the data changed. Compare runs with `26_compare_runs.py` + `27_star_bootstrap.py`.
- After the notebook changed on master: one `job: notebook` run (~0.25 GPU h), then `19_build_notebook.py --outputs results/kaggle/<date>/outputs/notebook/executed.ipynb`, so that the saved outputs belong to the current version.
- Runs up to 27 are collected. Comments in job.yaml count as a change: a finished run's result is added only when the next job is written, or it is pushed again.

### Deliverables
- `docs/MODEL_EXPLAINED.md` (17 Dec): the network step by step for Adir, with picture and questions (`look_inside.py`, script 46; a test keeps its numbers equal to the code). The notebook has the same picture for its own network.
- Notebook `notebooks/transit_hunter.ipynb` is GENERATED by `19_build_notebook.py` (numbers in `demo.py`); runs end to end on a Kaggle GPU and on Colab (28 Dec, T4, after one NASA 503 error; `sector_lc_urls` now retries). `job: notebook` runs the public master's version.
- Drafts for Adir to rewrite: `docs/VIDEO_SCRIPT_DRAFT.md`, `presentation/video_DRAFT.html` (generated by `make_video_deck.py`, rerun after editing the script), `docs/AI_APPENDIX_DRAFT.md`.
- "Reading" parts of results/*.md are written by hand: rerunning a script with the same --md deletes them.

- Prior work to stay clear of: ExoMiner++ (arXiv:2502.09790), ExoMiner++ 2.0 (arXiv:2601.14877),
  Salinas et al. transformer without phase folding (arXiv:2502.07542), Planet Hunters TESS
  (arXiv:2011.13944). Our niche must be narrower: a stellar population and/or the newest sectors.
- Full research report: `docs/research_report.md`.

## What exists (basics of 25 Nov 2026; newer modules are named in `docs/HISTORY.md`)
- `src/transit_hunter/`: `config.py` (paths, PipelineConfig), `catalog.py` (ExoFOP TOI table, known
  transit mask), `targets.py` (M-dwarf list, known-object flags, deep-dip screen helpers),
  `download.py` (direct-URL bulk download -> .npz), `preprocess.py` (clean, bin, detrend, normalize),
  `inject.py` (batman transits, per-star sizes), `dataset.py` (InjectionDataset, split_by_star),
  `baseline.py` (box search, BLS wrapper, metrics), `kaggle_ops.py` (GPU budget, run status).
- `scripts/01`-`07` (catalog, downloads, baseline, target list, bulk download, dip screen, rotation
  check), `08_evaluate_ensemble.py`, `kaggle_sync_data.py`, `kaggle_run.py`; `kaggle/job/` (GPU notebook).
  Later scripts (09-63) say in their first lines what they do and how to run them; each is tested (`pytest -q`).
- Model code (29 Nov): `torch_transit.py`, `augment.py`, `model.py`, `losses.py`, `metrics.py`, `train.py`
  (`python -m transit_hunter.train --smoke` for a tiny CPU run). Kaggle `job: train` runs the list in
  `kaggle/job/job.yaml` (`runs:`), outputs in `results/kaggle/<date>/outputs/<run name>/`.
  After changing code, run `scripts/kaggle_sync_data.py` (full upload incl. lc.zip, ~3 GB) so Kaggle gets
  the new wheel; otherwise the job runs old code.
- Data: 17,284 of 17,285 M-dwarf light curves downloaded (2.9 GB, `data/processed/lc`; 1 has no MAST
  file). Known objects: 155 stars. Deep-dip screen (SNR > 15): 1,864 light curves (10.8%), 1,414 more
  stars. Clean: 9,174 stars, 14,438 light curves; split 10,152 / 2,166 / 2,119 by star.
- Box baseline on the clean test split (1,376 stars, 13,608 windows): ROC AUC 0.609, recall 0.13 at
  1% FPR; recovered 0.99 at SNR > 25, 0.73 at 15-25, 0.11 at 10-15, <= 0.03 below 10. 69% of injections
  have SNR < 4. (`results/baseline_mdwarf.json`)
- Dip-screen facts (`results/rotation_check.csv`): known EBs flagged 63%; Tmag < 10 flagged 33% vs 7%
  for Tmag > 14; fast rotators (P < 2 d) flagged 5.3% vs 11.9%. The 2-day detrend does not remove
  spots on stars spinning in ~1 day. Only 1 of the 109 single-transit TOIs is in our sample; our M
  dwarfs host 120 TOIs.
- Kaggle: dataset `transit-hunter-data` holds the light curves (lc.zip) since 25 Nov.
- `presentation/`: proposal deck (reveal.js, same theme as the pelvis-xray-3d deck), 17 slides with
  Hebrew speaker notes (a draft for Adir), `deck.pdf`, figures from `make_figures.py`. Serve with
  `present.cmd` (port 8766); `export_pdf.sh` makes the PDF.

## Decided (25 Nov 2026, by Adir)
- GPU: Kaggle, run by a Claude Code scheduled task (Colab can't run unattended).
- Target sample: M dwarfs in the newest TESS sectors, 99-108, SPOC 2-min. Cut: Teff <= 3900 K and
  (logg >= 4.5 or R* <= 0.65 Rsun). 10,743 stars, 17,285 light curves.
- Injected transits use each star's own TIC radius and density (rho = M / R^3); planets 0.8-12 R_earth.
- Design: `docs/superpowers/specs/2026-11-25-mdwarf-data-baseline-kaggle-design.md`;
  plan: `docs/superpowers/plans/2026-11-25-mdwarf-data-baseline-kaggle.md`.

## Open decisions (ask Adir)
1. The seven questions in `docs/FOR_ADIR.md` (they include the architecture choices Claude made).
(The physics head and the noise test are settled, see "Detector" and "Searches" above.)

## Environment
- Windows 10, no GPU (16-thread CPU). GPU = Kaggle (T4), about 30 GPU-hours/week; we cap ourselves
  at 25 h/week (week starts Saturday 00:00 UTC), logged in `results/kaggle/gpu_hours.csv`.
- Kaggle credentials live in `.env` (git-ignored; `KAGGLE_USERNAME`, `KAGGLE_API_TOKEN` or a `KGAT_`
  token in `KAGGLE_KEY`). Never open or print `.env`. Scripts load it via `kaggle_ops.load_kaggle_env()`
  BEFORE importing `kaggle` (the package logs in on import).
- Kaggle: private dataset `transit-hunter-data` (wheel, tests, catalogs, lc.zip) synced by
  `scripts/kaggle_sync_data.py`; job = `kaggle/job/job.yaml` + `job_notebook.py`, run by
  `scripts/kaggle_run.py`. Kaggle says "complete" even when the notebook failed: `summary.json`
  decides. Queue time is not GPU time.
- 13 Dec (chat, Adir: "full autonomy, more autonomous, speed things up"): the scheduled task now runs SIX times a
  day (since 26 Dec: THREE times, 09:30, 15:30, 21:30 local, and it stops early when nothing useful is left), merges its own PRs when tests pass, decides "Adir's call"
  items itself (logged, "to review"), emails once a day (first run after 09:00) plus when Kaggle results arrive,
  and writes course text in Adir's voice only as _DRAFT files. Prompt kept in `docs/scheduled_task_prompt.md`
  (copy of the task's SKILL.md). Safety for overlapping runs: `W\.auto_run.lock` (one run at a time, 3 h),
  `results/kaggle/watcher.lock` (one kaggle_run.py at a time; heartbeat every minute, stale after 15 min;
  `kaggle_ops.lock_held/hold_lock`), and `results/kaggle/pushed_job.json` (a pushed job is remembered until
  collected, so a job that finished while no watcher ran is collected, not pushed over; it is logged with the
  fingerprint it was pushed with). Colab is not used: it cannot run unattended; a second Kaggle account breaks
  Kaggle's rules. The older description of the task below is superseded where it differs.
- Claude Code scheduled task `kaggle-daily-gpu` (rewritten 2 Dec, prompt in
  `~/.claude/scheduled-tasks/kaggle-daily-gpu/SKILL.md`): daily 09:00, FULL AUTONOMY (Adir's choice).
  Runs/collects the Kaggle job, then picks the most valuable next step, does it on branch `auto/<date>`
  (based on the newest open auto/* branch, else master), opens a PR into master, logs each decision in
  `docs/AUTO_DECISIONS.md`, writes `results/daily/<date>.md` and emails Adir a summary. Adir reviews and
  merges the PRs; his PR comments override its choices. Candidate lists stay in git-ignored
  `results/candidates/` (public repo). The PC must be on.
  Since 6 Dec (Adir's choice) it works in its OWN git worktree `..\exoplanet-hunter-auto` (it was blocked
  3-6 Dec by uncommitted chat work in this folder). There `data`, `results\kaggle`, `results\candidates` and
  `kaggle\build` are junctions to this folder and `.env` is a hard link; it runs this folder's venv with
  `PYTHONPATH=src` so its own code is imported. Chat sessions: don't check out an `auto/*` branch while the
  worktree has it (the task detaches at the end of each run).
- `kaggle_run.py` never pushes while a job is queued/running on Kaggle: it waits for that job and collects
  it (3 Dec). A job that never left the queue (timeout or cancelled) is logged with 0 GPU hours.
- Kaggle notebook is `transit-hunter-job-v2` (4 Dec): the old `transit-hunter-job` sat queued ~30 h with
  quota and data fine. If a job queues > 4 h again, suspect the notebook and try a fresh slug. Only GPU
  shape left is `NvidiaTeslaT4` (P100 retired). The quota API prints 30 h as "21600s" (drops the day).
- MAST is often slow: download light curves by direct URL from the per-sector bulk scripts
  (`download.sector_lc_urls`), not with a lightkurve search per star.
- Python 3.12 venv in `.venv` (created with `uv`). Run things with `.venv/Scripts/python.exe`.
- `uv pip install --python .venv/Scripts/python.exe -e ".[dev]"`, tests: `.venv/Scripts/python.exe -m pytest -q`.
- Disk C: about 120 GB free (17 Dec; keep > 50). Downloads delete the FITS after conversion; keep an eye on size.
- The project was moved out of the Google-Drive-synced course folder on purpose. Don't put data or
  the venv back there. Course material lives in
  `C:\Users\Adir\Desktop\BSC\שנה ג\סמסטר א\למידה עמוקה`.
- Git: public repo https://github.com/AdirBuskila/exoplanet-hunter (created 2 Dec at Adir's request),
  branch `master`. Commit and push only when Adir asks. Never commit data, checkpoints or `.env`.

## Working with Adir
- Plain, simple English; explain astronomy and ML terms when they first appear.
- He wants the project to be ambitious, not minimal.
