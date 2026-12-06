# Whole-Sector Search with Cross-Fitted Models: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Search every M-dwarf light curve (sectors 99-108) with TransitUNet models that never trained on that star, turn the scores into a ranked event table, and measure the false-alarm rate, the completeness and the known-TOI recovery of the whole search.

**Architecture:** The clean stars are cut into 5 folds; 15 models (`cf_f{k}_s{seed}`, 3 seeds per fold) train on Kaggle with the existing `train.run`, each holding out its fold. A second Kaggle job (`job: search`) slides every model over the light curves it is allowed to see (real, inverted and injected variants) and saves stitched per-step probabilities and per-window ensemble scores. Event extraction, flags, threshold tuning and the report run locally on CPU in `scripts/10_search_report.py`.

**Tech Stack:** Python 3.12 venv (`.venv/Scripts/python.exe`), numpy, pandas, PyTorch, batman, matplotlib, pytest, Kaggle API (`scripts/kaggle_sync_data.py`, `scripts/kaggle_run.py`).

**Spec:** `docs/superpowers/specs/2026-12-05-sector-search-design.md` (approved by Adir, 5 Dec 2026)

## Global Constraints

- Every new or changed code file/function is marked `# AI-assisted (Claude): <what it does>` (AI policy).
- **No `git commit` or `git push` unless Adir asks.** A "Checkpoint" step means: run the full test suite and list the changed files, nothing more. Currently 67 tests pass; they must keep passing.
- Run with `.venv/Scripts/python.exe`; tests `.venv/Scripts/python.exe -m pytest -q`. Never open or print `.env`.
- **Leakage:** a clean star is never scored by a model whose training folds contain it. The search refuses to run otherwise.
- **Privacy:** event and candidate tables (anything with TIC numbers of new events) go only to git-ignored `results/candidates/search_<date>/`. Committed files hold aggregate numbers and known-TOI results only. Wording: "events" and "candidates", never "discoveries".
- Pipeline settings unchanged (`PipelineConfig`): 10-min cadence, `window` 1024, `pad` 144, `stride` 256, 2-day running-median detrend, `max_nan_frac` 0.05 in the old runs but **0.25 for the cf models and the search (Adir, 5 Dec, see spec section 3)**, gaps up to 1 h filled, `clip_sigma` 5.
- Folds: 5, by star, fixed seed; 15% of the training-fold stars (fixed seed) = validation; 3 seeds (0-2) per fold, run names `cf_f{k}_s{seed}`; training settings as `unet_detloc_s*`: `model_kw: {detach_locator: true}`, `epochs: 30`, `time_budget_h: 0.6`.
- Stars outside the fold table (deep-dip flagged, known objects) are scored by all 15 models.
- Scan: stride 256; window probability `sigmoid(logit / T)` with T from that model's `metrics.json`; ensemble = mean over allowed models, spread = std; stitching weights 0.5 on the outer 64 steps of each 1024-step window, 1 elsewhere.
- Events (starting values): per-step probability > 0.5, runs closer than 1 h merged, runs shorter than 30 min dropped; event score = highest ensemble window probability among windows that contain the whole event; keep events with score >= 0.1.
- Flags: known TOI transit (`catalog.known_transit_mask`), known EB (`is_eb`), deep-dip star (`has_deep_dip`), within 0.5 d of a data gap, scored by 3 or 15 models. Duo: 2+ events of one star with depth within a factor 2 and duration within 30%.
- Inversion (Adir's choice): flip the output of `load_binned` around its median (`2*median - flux`), then window and detrend as usual. No extra downward clipping.
- Threshold tuning uses only injections into fold 0 and the tuning half of the 15-model stars; completeness is reported on the other folds / half. False-alarm curve, completeness and suggested cut are reported separately for the 3-model and the 15-model groups.
- Kaggle: GPU budget 25 h/week (week starts Saturday 00:00 UTC). New code reaches Kaggle only through `scripts/kaggle_sync_data.py` (full upload with lc.zip).

## Review Focus

1. **Light curves with nothing searchable** (shorter than one 1312-point context, or every window over 5% missing): no crash; the light curve appears in `stars.csv` with `searched_frac = 0` and no events. Test in Task 3 (`test_short_light_curve_is_unsearched`).
2. **The last ~1.8 days of a light curve.** Plain stride-256 windows stop up to 255 points before the end, a blind tail in every sector. Add one extra window that ends at the last point (Claude's call). A dip in the last day must be covered. Test in Task 3 (`test_tail_is_covered`).
3. **A fold with missing models** (a training run crashed): the search must not quietly score those stars with other folds' models. Refuse if a fold has 0 models; record `n_models` per light curve. Test in Task 4 (`test_allowed_members_refuses_empty_fold`).
4. **One star in several sectors:** events keep their sector; duo grouping crosses sectors; `stars.csv` has one row per TIC. Test in Task 6 (`test_duo_across_sectors`).
5. **Stars with missing TIC radius or mass in the injected variant:** fall back to the training ranges (`fallback_rstar_range`, `fallback_rho_range`), counted, never a crash. Test in Task 3 (`test_inject_full_fallback_star`).

---

### Task 1: Cross-fit folds and training on a fold

**Files:**
- Modify: `src/transit_hunter/dataset.py` (add after `split_by_star`)
- Modify: `src/transit_hunter/train.py` (`TrainConfig`, `load_splits`, `run`)
- Create: `scripts/09_crossfit_folds.py`
- Modify: `scripts/kaggle_sync_data.py:42` (catalog file list)
- Test: `tests/test_crossfit.py`

**Interfaces:**
- Produces:
  - `dataset.crossfit_folds(tics, n_folds: int = 5, seed: int = 2026) -> dict[int, int]` (tic -> fold 0..4, sizes differ by at most 1)
  - `dataset.crossfit_splits(paths, folds: dict[int, int], fold: int, val_frac: float = 0.15, seed: int = 42) -> dict[str, list[Path]]` keys `train`, `val`, `test`; test = fold `fold`; val/train cut by star from the other folds. Raises `ValueError` if a path's TIC is not in `folds`.
  - `dataset.FOLD_CSV_NAME = "crossfit_folds.csv"`; `dataset.write_folds(folds, path)`, `dataset.read_folds(path) -> dict[int, int]` (columns `tic,fold`).
  - `TrainConfig.crossfit_fold: int = -1` (-1 = old 70/15/15 split); `load_splits(lc_dir, catalog_dir, max_files=0, crossfit_fold=-1)`.

- [ ] **Step 1: Write the failing tests** in `tests/test_crossfit.py`:
  - `test_folds_partition_stars`: 103 TICs -> every TIC in exactly one fold, fold sizes in {20, 21}, same result on a second call (fixed seed).
  - `test_crossfit_splits_hold_out_fold`: with `lc_files` (8 TICs) and `crossfit_folds(range(1, 9), n_folds=4)`, for each fold k: TICs of `test` == TICs with fold k; `train`, `val`, `test` share no TIC; val TICs non-empty when there are >= 4 training stars.
  - `test_crossfit_splits_rejects_unknown_star`: a path whose TIC is not in `folds` -> `pytest.raises(ValueError)`.
  - `test_fold_table_roundtrip`: `write_folds` then `read_folds` gives the same dict.
  - `test_trainconfig_crossfit_smoke`: run `train.run` with the smoke settings (`epochs=1, epoch_windows=64, val_windows=64, batch_size=16, num_workers=0, amp=False, crossfit_fold=1`) on `lc_files` with a `crossfit_folds.csv` written into a temp catalog dir; `metrics.json` exists and `config.json["crossfit_fold"] == 1`.

- [ ] **Step 2: Run** `.venv/Scripts/python.exe -m pytest tests/test_crossfit.py -q` — expected: FAIL (`ImportError: cannot import name 'crossfit_folds'`).

- [ ] **Step 3: Implement** the four dataset functions (shuffle sorted TICs with `np.random.default_rng(seed)`, then `np.array_split` into folds), the `crossfit_fold` field, and in `load_splits`: when `crossfit_fold >= 0`, read `catalog_dir / FOLD_CSV_NAME` and use `crossfit_splits` instead of `split_by_star` (everything after, star table, TOI table, `max_files` trimming, is unchanged). `run` passes `tc.crossfit_fold` through. `eval_datasets` is unchanged, so the test set (= fold k) gets the same deterministic injections (seed 123) as today.

- [ ] **Step 4: Write `scripts/09_crossfit_folds.py`**: loads `mdwarf_targets.csv`, takes the clean light-curve paths exactly as `load_splits` does (same `wanted` filter + `clean_paths`), calls `crossfit_folds(clean TICs)`, writes `data/catalogs/crossfit_folds.csv`, prints stars and light curves per fold. Refuses to overwrite an existing table unless `--force` (a changed table after training = leakage).

- [ ] **Step 5: Add** `dataset.FOLD_CSV_NAME` to the catalog files copied by `kaggle_sync_data.build_upload`.

- [ ] **Step 6: Run** the new tests, then the full suite — expected: all pass. Run `scripts/09_crossfit_folds.py` — expected: 5 folds of 1,834-1,835 stars (9,174 in total).

- [ ] **Step 7: Checkpoint.**

### Task 2: Launch the cross-fit training on Kaggle

GPU work, ~4.5 h. Start it as soon as Task 1 passes; Tasks 3-7 are built while it runs.

**Files:**
- Modify: `kaggle/job/job.yaml`

- [ ] **Step 1: Rewrite `job.yaml`**: header comment saying what this run is (cross-fit for the sector search, spec path), `job: train`, `time_limit_h: 5.5`, and 15 runs `cf_f{k}_s{seed}` (k 0-4, seed 0-2) each with `model_kw: {detach_locator: true}`, `epochs: 30`, `time_budget_h: 0.6`, `seed: <seed>`, `crossfit_fold: <k>`. Order by seed then fold (`cf_f0_s0 ... cf_f4_s0, cf_f0_s1 ...`), so a watchdog stop still leaves at least one model per fold.
- [ ] **Step 2: Run** `.venv/Scripts/python.exe scripts/kaggle_sync_data.py` — expected: "Uploading ... files" (wheel with `crossfit_fold`, `catalogs/crossfit_folds.csv`, lc.zip).
- [ ] **Step 3: Run** `.venv/Scripts/python.exe scripts/kaggle_run.py` in the background — expected at the end: status `'complete'`, `summary.json` lists 15 runs with no `error`, and `results/kaggle/<date>/outputs/cf_f*_s*/model.pt` exist (15). If a run is missing, put only the missing runs into `job.yaml` and run again.
- [ ] **Step 4: Record** in `docs/AUTO_DECISIONS.md` and the CLAUDE.md bullet list: date, job, hours from `gpu_hours.csv`, per-fold findable R@1% (from `summary.json`).

### Task 3: Search geometry (pure numpy)

**Files:**
- Create: `src/transit_hunter/search.py`
- Test: `tests/test_search.py`

**Interfaces:**
- Consumes: `dataset.load_binned`, `preprocess.detrend/normalize/robust_sigma`, `inject.inject/sample_transit_params_for_star/true_depth/star_density`.
- Produces:
  - `window_starts(flux: np.ndarray, cfg: PipelineConfig) -> np.ndarray[int]` — context starts every `cfg.stride`, plus one at `len(flux) - cfg.context` if not already there; drops a start whose context has more than `max_nan_frac` missing points; empty if `len(flux) < cfg.context`.
  - `render_window(flux: np.ndarray, start: int, cfg) -> tuple[np.ndarray, float]` — `x` float32 `[2, window]` (channel 0 normalized detrended flux with NaN -> 0, channel 1 valid mask) and sigma, exactly as `InjectionDataset._render` with no transit/augmentation.
  - `stitch(n: int, starts, seg_prob: np.ndarray[n_win, window], cfg, edge: int = 64) -> tuple[np.ndarray, np.ndarray]` — weighted mean per-step probability (NaN where uncovered) and coverage weight.
  - `searched_fraction(flux, starts, cfg) -> float` — fraction of finite points covered by at least one window.
  - `invert(flux) -> np.ndarray` — `2 * nanmedian(flux) - flux`, NaN stays NaN.
  - `inject_full(time, flux, starts, star: tuple[float, float] | None, rng, cfg) -> tuple[np.ndarray, dict]` — one batman transit with t0 at a random finite, covered time step (t_min = t_max = that time in `sample_transit_params_for_star`); `star=None` uses the fallback ranges; dict has `t0, duration, depth (true_depth), rp_earth, rp, b, snr, fallback` where `snr = depth / robust_sigma(detrended full lc) * sqrt(n in-transit finite points)`.

- [ ] **Step 1: Write the failing tests** (use `fake_lc` from conftest, binned through `load_binned` where a file is needed):
  - `test_render_matches_training`: for a `lc_files` light curve, `render_window(flux, s, cfg)[0]` equals `InjectionDataset([path], cfg, p_inject=0.0, deterministic=True).get_numpy(i)["x"]` (channel 0) and `["valid"]` (channel 1) for the matching index entry, `np.allclose`.
  - `test_short_light_curve_is_unsearched`: flux of 1,000 points -> `window_starts` empty, `searched_fraction == 0`.
  - `test_tail_is_covered`: 13-day light curve (1,872 binned points) -> last start == `1872 - cfg.context`, and `stitch` coverage > 0 at every index in `[cfg.pad, n - cfg.pad)` (the outer 144 points on each side are detrending context only, as in training).
  - `test_nan_window_skipped`: set 10% of one context to NaN -> that start is missing, others remain.
  - `test_stitch_weights`: two windows overlapping by 768 steps with constant seg probs 0.2 and 0.8 -> in the overlap away from edges the value is 0.5; at a step inside the first window's outer 64 and the second's interior the value is (0.5*0.2 + 1*0.8)/1.5.
  - `test_invert_removes_dip`: box dip of depth 5 sigma -> after `invert` the minimum of the detrended flux is above -4 sigma and the maximum near +5 sigma; `np.nanstd` unchanged within 1%.
  - `test_inject_full_in_covered_data`: 20 seeds -> t0 always inside a covered, finite step; reported depth > 0; same seed gives the same t0.
  - `test_inject_full_fallback_star`: `star=None` -> `fallback is True`, no exception.

- [ ] **Step 2: Run** `pytest tests/test_search.py -q` — expected: FAIL (`ModuleNotFoundError: transit_hunter.search`).
- [ ] **Step 3: Implement** the functions in `search.py` (module docstring summarises the spec's sections 3-6).
- [ ] **Step 4: Run** the tests — expected: PASS. **Step 5: Checkpoint.**

### Task 4: Scoring light curves with the allowed models

**Files:**
- Modify: `src/transit_hunter/search.py`
- Test: `tests/test_search_scoring.py`

**Interfaces:**
- Consumes: Task 3 functions, `model.build_model`, `dataset.read_folds`.
- Produces:
  - `Member` dataclass: `name: str, fold: int, temperature: float, model: torch.nn.Module`.
  - `load_members(models_dir: Path, device) -> list[Member]` — each subdir with `model.pt` + `config.json` + `metrics.json`; `fold` from `config.json["crossfit_fold"]`; raises `ValueError` if the run name's `f{k}` disagrees with it.
  - `allowed_members(tic: int, folds: dict[int, int], members) -> list[Member]` — star in table with fold k -> members with `fold == k`; star not in table -> all members. Raises `RuntimeError` if the result is empty, or if any returned member has `fold != folds[tic]` for a clean star (the leakage assert).
  - `score_windows(xs: np.ndarray[n_win, 2, window], members, device, batch: int = 512) -> dict` — `prob_mean [n_win]`, `prob_std [n_win]`, `seg_mean [n_win, window]` (mean over members of `sigmoid(seg)`), `phys` dict (`rp, b, dur, t0` means, `[n_win]`). fp16 autocast on CUDA only.
  - `search_light_curve(time, flux, members, device, cfg) -> dict` — runs Task 3 windowing + `score_windows` + `stitch`; returns `starts, t_start (BTJD of first in-window step per window), prob_mean, prob_std, phys, step_prob (float16, length n), searched_frac, n_models`.

- [ ] **Step 1: Write the failing tests** (tiny untrained `TransitUNet` built with `build_model("unet", detach_locator=True)`, saved to a temp `models/cf_f{k}_s0/` with `config.json` `{"crossfit_fold": k, ...}` and `metrics.json` `{"temperature": 1.5}`):
  - `test_allowed_members_by_fold`: folds {11: 0, 12: 3}; members of folds 0-4 -> TIC 11 gets only fold-0 members, TIC 12 only fold-3, TIC 99 (not in table) gets all.
  - `test_allowed_members_refuses_empty_fold`: no fold-2 member, TIC with fold 2 -> `RuntimeError`.
  - `test_load_members_name_mismatch`: dir `cf_f1_s0` with `crossfit_fold: 2` -> `ValueError`.
  - `test_score_windows_temperature`: with a stub module returning window logit 2.0 and T 2.0 -> `prob_mean == sigmoid(1.0)`; two members with logits 0 and 4 (T 1) -> `prob_std > 0`.
  - `test_search_light_curve_shapes`: on a `make_lc_file` light curve -> `len(step_prob) == len(flux)`, `step_prob.dtype == float16`, `0 < searched_frac <= 1`, `len(starts) == len(prob_mean)`.

- [ ] **Step 2: Run** — expected FAIL. **Step 3: Implement.** **Step 4: Run** — expected PASS. **Step 5: Checkpoint.**

### Task 5: The `search` Kaggle job and model upload

**Files:**
- Modify: `src/transit_hunter/search.py` (`run_search`)
- Modify: `kaggle/job/job_notebook.py` (new branch `job: search`, shared `lc_dir()` helper)
- Modify: `scripts/kaggle_sync_data.py` (`--models`)
- Test: `tests/test_search_scoring.py`, `tests/test_kaggle_ops.py`

**Interfaces:**
- Produces:
  - `run_search(lc_dir, catalog_dir, models_dir, out_dir, variants=("real", "inverted", "injected"), seed: int = 2026, max_files: int = 0, log=print) -> dict` — loads every light curve of `mdwarf_targets.csv` once (threads, as `InjectionDataset`), and for each variant writes to `out_dir/<variant>/`:
    - `windows.parquet`: `lc_id, tic, sector, start, t_start, prob_mean, prob_std, rp, b, dur, t0`
    - `steps.npz`: `prob` (all light curves' `step_prob` concatenated, float16), `offset` (int64, start of each light curve), `n` (points), `lc_id`
    - `lightcurves.csv`: `lc_id, tic, sector, file, n_points, searched_frac, n_models, group` (`group` = `clean` or `all15`)
    - `injected/injections.csv` (injected variant only): `lc_id, tic, sector, t0, duration, depth, rp_earth, rp, b, snr, fallback`; rng per light curve `np.random.default_rng([seed, lc_id])`.
    Returns counts for `summary.json` (light curves, windows, per variant seconds, n per group).
  - Notebook `job: search`: setup, tests, then `run_search(lc_dir(), catalog_dir, models_dir=dirname(find("cf_f0_s0/model.pt"))/.., out=f"{OUT}/search")`; `summary["search"]` = its return value. `JOB["variants"]` and `JOB["max_files"]` optional.
  - `kaggle_sync_data.py --models <run dir> ...`: copies `model.pt`, `config.json`, `metrics.json` of each given run dir into `upload/models/<run name>/`; refuses a dir missing any of the three.

- [ ] **Step 1: Write the failing tests**:
  - `test_run_search_writes_outputs` (temp lc dir with 6 `make_lc_file` stars, one with a 2% dip; temp catalog with a 6-row `mdwarf_targets.csv` and a fold table holding 4 of them; models dir with one tiny member per fold; `max_files=0`): all three variant folders exist; `lightcurves.csv` has 6 rows; the 2 stars outside the table have `n_models == 5` and `group == "all15"`; `steps.npz` `offset[-1] + n[-1] == len(prob)`; `injections.csv` has 6 rows; running twice gives identical `injections.csv` (seeded).
  - `test_run_search_refuses_leak`: a member dir named `cf_f0_s0` whose `config.json` says fold 1 -> `ValueError` before any scoring.
  - `test_sync_copies_models` (in `test_kaggle_ops.py`): call the extracted helper `copy_models(run_dirs, dest)` on two temp run dirs -> `dest/<name>/{model.pt,config.json,metrics.json}` exist; a dir without `metrics.json` -> `FileNotFoundError`.
- [ ] **Step 2: Run** — expected FAIL. **Step 3: Implement** (`copy_models` lives in `kaggle_sync_data.py`; the test imports it via `importlib` from the script path, as other script tests do — if none do, move `copy_models` into `kaggle_ops.py`). **Step 4: Run** — expected PASS.
- [ ] **Step 5: Local dry run** on 40 light curves with the tiny test models: `python -c "from transit_hunter.search import run_search; ..."` with `max_files=40` — expected: finishes, prints seconds per variant. Note the per-light-curve time; multiply up to choose `time_limit_h` in Task 8 (spec estimate: under 2 h on a T4).
- [ ] **Step 6: Checkpoint.**

### Task 6: From scores to events

**Files:**
- Modify: `src/transit_hunter/search.py`
- Test: `tests/test_search_events.py`

**Interfaces:**
- Produces:
  - `EventRules` dataclass: `step_thr: float = 0.5, merge_gap_h: float = 1.0, min_dur_min: float = 30.0, keep_score: float = 0.1`.
  - `find_runs(step_prob, cfg, rules) -> list[tuple[int, int]]` — half-open index ranges after merge and drop.
  - `extract_events(time, flux_detrended, sigma, step_prob, windows: pd.DataFrame, cfg, rules) -> pd.DataFrame` — one row per kept event: `i0, i1, t_start, t_end, t_mid, duration_h, depth, snr, peak_step_prob, score, spread, rp, b, dur_h, t0_btjd, whole_window` (`False` when no single window contains the whole event; then the score is the max over overlapping windows). `t0_btjd = t_start + t0 * (window - 1) * cadence_days`.
  - `add_flags(events, tic, sector, time, flux, targets_row, toi_rows, n_models) -> pd.DataFrame` — adds `known_toi` (any `known_transit_mask` point inside the event), `is_eb`, `deep_dip`, `near_gap` (a gap > 1 h within 0.5 d of the event edges, or the light-curve edge), `n_models`.
  - `flag_duos(events: pd.DataFrame) -> pd.DataFrame` — adds `duo` (bool) per the spec rule, over all sectors of a TIC.

- [ ] **Step 1: Write the failing tests**:
  - `test_merge_and_drop`: probs with runs of 5 steps (50 min), a 5-step gap (50 min, < 1 h) then 4 steps, and a separate 2-step run (20 min) -> one merged run covering the first two, the 2-step run dropped.
  - `test_gap_of_one_hour_not_merged`: gap of exactly 6 steps (60 min) -> two runs (strictly closer than 1 h merges).
  - `test_event_from_injected_box`: a `make_lc_file(…, depth=0.01)` light curve, with a synthetic `step_prob` = 0.9 on the dip steps and 0.01 elsewhere and windows built from `window_starts` with `prob_mean` 0.95 -> exactly one event, `abs(t_mid - dip centre) < 0.05` d, `duration_h` within 1 h of 4 h, `depth` within 20% of 0.01, `score == 0.95`, `whole_window` True.
  - `test_low_score_dropped`: same with `prob_mean` 0.05 -> no events.
  - `test_flags`: event over a TOI epoch -> `known_toi`; event 0.3 d from a 2-day NaN gap -> `near_gap`.
  - `test_duo_across_sectors`: TIC with events in S100 and S104, depths 0.010/0.015, durations 4.0/4.6 h -> both `duo`; a third TIC with depths 0.01/0.03 -> not `duo`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS. **Step 5: Checkpoint.**

### Task 7: The search report

**Files:**
- Create: `scripts/10_search_report.py`
- Modify: `src/transit_hunter/search.py` (report helpers below)
- Test: `tests/test_search_report.py`

**Interfaces:**
- Consumes: Task 5 output folders, Task 6 functions, local `data/processed/lc`, `mdwarf_targets.csv`, `exofop_toi.csv`, the fold table, the 15 `cf_*` `metrics.json` files.
- Produces:
  - `tuning_mask(lightcurves: pd.DataFrame, folds, seed: int = 7) -> np.ndarray[bool]` — True for fold-0 stars and for a fixed half (by TIC) of the `all15` stars.
  - `recovered(injections, events) -> np.ndarray[bool]` — an event of the same `lc_id` whose `[t_start, t_end]` contains the injected `t0`.
  - `false_alarm_curve(inv_events, n_lc, scores) -> pd.DataFrame` — events per light curve with score >= s, per group.
  - `tune_rules(...) -> EventRules` — grid `step_thr` in {0.3, 0.4, 0.5, 0.6, 0.7} x `min_dur_min` in {20, 30, 45} (merge gap fixed at 1 h): pick the rule with the highest recovery of tuning injections with SNR >= 7, among rules whose inverted-run events per light curve at score >= 0.5 (tuning stars) are not above the starting rule's. **(Claude's call: the spec fixes what data tuning may use, not the objective.)**
  - `toi_recovery(real_events, lcs, toi, searched)` — every predicted TOI transit (epoch + n*period, single-transit TOIs: the epoch only) that falls on a searched, finite step; recovered if an event overlaps it within ± its catalogue duration; table by TOI depth (ppm) bin.
  - Script CLI: `python scripts/10_search_report.py --outputs results/kaggle/<date>/outputs/search --date <YYYY-MM-DD>`. Writes private `results/candidates/search_<date>/{events.csv, stars.csv, inverted_events.csv, injected_events.csv, plots/top_###_TIC*.png}` (top 200 real events by score: light curve ± 1.5 d around the event, stitched per-step probability below) and committed `results/search_<date>.md`: chosen rules, light curves and searched fraction per group, false-alarm table at scores 0.1/0.3/0.5/0.7/0.9 per group, completeness by SNR bins (0-4, 4-7, 7-10, 10-15, 15-25, 25+) on reporting stars per group, event counts above each score (numbers only), duo count, known-TOI recovery table (TOI numbers allowed), cross-validated metrics: per fold the mean of its 3 runs' test findable R@1% and AUC, and the mean over all 15 **(Claude's call)**. No TIC numbers of non-TOI events in the .md.

- [ ] **Step 1: Write the failing tests** (build a tiny fake `outputs/search` with the Task 5 test helpers or by hand):
  - `test_tuning_mask`: fold-0 stars True; fold-1..4 False; exactly half (rounded down) of `all15` TICs True; deterministic.
  - `test_recovered`: injection t0 inside an event -> True; same time in another `lc_id` -> False.
  - `test_false_alarm_curve_monotone`: counts never increase with the score.
  - `test_toi_recovery_single_and_periodic`: a single-transit TOI whose epoch lies in a gap is not counted as predicted; a periodic TOI with 2 transits in data, one event -> recovered 1 of 2.
  - `test_report_has_no_new_tics`: run the script's `main` on the fake outputs; the .md contains no TIC of a non-TOI event; the private folder holds `events.csv`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS; full suite PASS. **Step 5: Checkpoint.**

### Task 8: Run the search and write it up

Needs Task 2's 15 models and Tasks 3-7.

**Files:**
- Modify: `kaggle/job/job.yaml`, `CLAUDE.md`, `docs/AI_USAGE.md`, `docs/AUTO_DECISIONS.md`
- Create (by the scripts): `results/search_<date>.md`, `results/candidates/search_<date>/`

- [ ] **Step 1:** `job.yaml`: `job: search`, `time_limit_h` from the Task 5 dry-run estimate (cap 3), comment with what it does.
- [ ] **Step 2:** `.venv/Scripts/python.exe scripts/kaggle_sync_data.py --models results/kaggle/<date>/outputs/cf_f*_s*` (15 dirs) — expected: upload includes `models/` (~100 MB) and the new wheel.
- [ ] **Step 3:** `.venv/Scripts/python.exe scripts/kaggle_run.py` (background) — expected: status `'complete'`; `summary.json["search"]` shows 17,284 light curves per variant.
- [ ] **Step 4:** `.venv/Scripts/python.exe scripts/10_search_report.py --outputs results/kaggle/<date>/outputs/search --date <date>` — expected: the .md and the private folder; check by eye that `git status` shows nothing under `results/candidates/`.
- [ ] **Step 5:** Docs: CLAUDE.md (what exists, the numbers, next step = vetting), `docs/AI_USAGE.md` (3-5 Dec work: queue fixes, new notebook, search design, this build), `docs/AUTO_DECISIONS.md` (the tuned rules). Tell Adir the headline numbers and that the vetting cut is his call.
- [ ] **Step 6: Checkpoint** (full tests, list changed files; commit only if Adir asks).
