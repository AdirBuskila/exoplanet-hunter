# M-dwarf Data, Real-Sample Baseline and Kaggle Daily GPU Runs — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the M-dwarf target sample from TESS sectors 99-108, measure the box-search baseline on it with per-star injected transits, and run a Kaggle GPU job every day at 09:00 from a Claude Code scheduled task.

**Architecture:** Pure, offline-testable logic goes in `src/transit_hunter/` (`targets.py`, `kaggle_ops.py`, extensions to `inject.py`, `dataset.py`, `download.py`). Network calls and runs go in numbered scripts. The Kaggle job is a private notebook in `kaggle/job/` that reads a private Kaggle dataset; `scripts/kaggle_run.py` pushes it, waits for it and fetches its outputs.

**Tech Stack:** Python 3.12 venv (`.venv/Scripts/python.exe`), numpy, pandas, astroquery/lightkurve (MAST), batman, PyTorch, pytest, Kaggle CLI/API, Claude Code desktop scheduled tasks.

**Spec:** `docs/superpowers/specs/2026-11-25-mdwarf-data-baseline-kaggle-design.md`

## Global Constraints

- Every new or changed code file starts with `# AI-assisted (Claude): <what it does>`.
- **No `git commit` or `git push` unless Adir asks.** The "Checkpoint" step of each task means: run the full test suite and list changed files, nothing more.
- Run everything with `.venv/Scripts/python.exe`; tests: `.venv/Scripts/python.exe -m pytest -q`. Existing 15 tests must keep passing.
- Sectors: **99-108**, SPOC, 120-s cadence only.
- M-dwarf cut: **Teff <= 3900 K and (logg >= 4.5 or R* <= 0.65 Rsun)**.
- Dip screen threshold: **box-search SNR 15**.
- Injection: planet radius **log-uniform 0.8-12 R_earth**; star density from TIC **rho = M / R^3 (solar units)**; fallback for missing TIC values **rho 5-40 solar, R* 0.1-0.6 Rsun** (log-uniform).
- Disk guard: stop downloading when free space on C: < **20 GB**.
- Kaggle: dataset and notebook **private**; GPU budget **25 h per week**, week resets **Saturday 00:00 UTC**. Credentials live in the project `.env` (`KAGGLE_USERNAME`, `KAGGLE_API_TOKEN` = new-style `KGAT_...` token; git-ignored). The loader `kaggle_ops.load_kaggle_env()` also accepts a `KAGGLE_KEY` holding a `KGAT_` token and exports it as `KAGGLE_API_TOKEN` (kaggle 2.2.5 rejects it as `KAGGLE_KEY`: verified 25 Nov, 401). Claude never reads, prints or writes `.env` or `kaggle.json`; scripts load it with `python-dotenv` **before** importing `kaggle` (the package authenticates on import).
- Scheduled task name **`kaggle-daily-gpu`**, daily at **09:00** local time. It does not edit code, commit, or start extra runs.
- Plain, simple English in docs and printed messages.

## Review Focus

1. **Truncated MAST results.** The 25 Nov probe returned exactly 13,000 light curves for sectors 98-107, which may be a server cap, not the real count. The target list must come from the official SPOC 2-min target lists (`https://tess.mit.edu/public/target_lists/2m/all_targets_S0NN_v1.csv`), and the script must print per-sector counts. Test in Task 1.
2. **Missing TIC values** (NaN Teff, logg, radius or mass). NaN Teff → not an M dwarf; NaN logg but R* <= 0.65 → still an M dwarf; NaN mass or radius → fallback injection range and counted. Tests in Tasks 1 and 4.
3. **Planets too big for tiny stars.** 12 R_earth around a 0.1 Rsun star gives Rp/Rs ≈ 1.1, which is not a transit. Redraw the planet radius until **Rp/Rs <= 0.3** (Claude's call, covers every M dwarf down to 0.1 Rsun for 3.3 R_earth). Test in Task 4.
4. **Interrupted downloads.** A half-written `.npz` must not be skipped forever as "already downloaded". Write to `<name>.tmp` then rename; treat unreadable files as missing. Test in Task 2.
5. **Failed or timed-out Kaggle runs.** They still count toward the weekly hours, and they must not be recorded as the last successful fingerprint, so the next day retries. Test in Task 6.

---

### Task 1: M-dwarf target list

**Files:**
- Create: `src/transit_hunter/targets.py`
- Create: `scripts/04_build_target_list.py`
- Test: `tests/test_targets.py`

**Interfaces:**
- Consumes: `catalog.load_toi_table() -> DataFrame` (columns `tic`, ...), `config.CATALOG_DIR`.
- Produces:
  - `TARGETS_CSV = CATALOG_DIR / "mdwarf_targets.csv"`
  - `parse_target_list(path_or_buffer, sector: int) -> DataFrame[tic:int64, sector:int]` (SPOC CSV has `#` comment lines; TIC column is `TICID`)
  - `fetch_sector_targets(sectors: Iterable[int]) -> DataFrame[tic, sector]` (network; caches each CSV in `CATALOG_DIR / "spoc_targets"`)
  - `fetch_tic_params(tics: Sequence[int], batch: int = 500) -> DataFrame[tic, teff, logg, radius, mass, tmag]` (astroquery `Catalogs.query_criteria(catalog="Tic", ID=...)`; columns `Teff, logg, rad, mass, Tmag`)
  - `select_mdwarfs(df) -> DataFrame` (boolean cut from Global Constraints; NaN-safe)
  - `fetch_ctoi_tics() -> set[int]` (ExoFOP CTOI CSV `https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv`, column `TIC ID`)
  - `fetch_known_planet_tics() -> set[int]` (NASA Exoplanet Archive TAP: `select distinct tic_id from pscomppars where tic_id is not null`; strip the `TIC ` prefix)
  - `fetch_eb_tics() -> set[int]` (TESS EB catalogue, Prsa et al. 2022, VizieR `J/ApJS/258/16`, via `astroquery.vizier`)
  - `add_flags(df, toi_tics, ctoi_tics, planet_tics, eb_tics) -> DataFrame` adding bool columns `is_toi, is_ctoi, is_known_planet, is_eb`, and `has_deep_dip=False`
  - CSV columns, in order: `tic, sector, teff, radius, logg, mass, tmag, is_toi, is_ctoi, is_known_planet, is_eb, has_deep_dip`

- [ ] **Step 1: Write failing tests** in `tests/test_targets.py`:

```python
def test_parse_target_list_skips_comments(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("# Sector 99\n# comment\nTICID,Camera,CCD,Tmag,RA,Dec\n123,1,1,10.0,0,0\n456,2,3,11.0,1,1\n")
    df = parse_target_list(p, 99)
    assert df["tic"].tolist() == [123, 456] and (df["sector"] == 99).all()

def test_select_mdwarfs_cut_and_nans():
    df = pd.DataFrame(dict(tic=[1, 2, 3, 4, 5, 6],
        teff=[3500, 3900, 4000, np.nan, 3400, 3300],
        logg=[4.9, 4.6, 4.8, 4.9, np.nan, 3.5],
        radius=[0.3, 0.7, 0.4, 0.3, 0.5, 1.5], mass=[0.3] * 6, tmag=[10] * 6))
    assert select_mdwarfs(df)["tic"].tolist() == [1, 2, 5]   # 3 too hot, 4 no Teff, 6 a giant

def test_add_flags():
    df = pd.DataFrame(dict(tic=[1, 2, 3, 4], sector=[99] * 4))
    out = add_flags(df, {1}, {2}, {3}, {3})
    assert out["is_toi"].tolist() == [True, False, False, False]
    assert out["is_ctoi"].tolist() == [False, True, False, False]
    assert out["is_known_planet"].tolist() == [False, False, True, False]
    assert out["is_eb"].tolist() == [False, False, True, False]
    assert not out["has_deep_dip"].any()
```

- [ ] **Step 2: Run** `.venv/Scripts/python.exe -m pytest tests/test_targets.py -q` — expected: FAIL (import error).
- [ ] **Step 3: Implement** the functions above in `src/transit_hunter/targets.py`. Network functions retry 3 times with a pause and raise a clear error naming the source.
- [ ] **Step 4: Run tests** — expected: PASS (new 3 + old 15).
- [ ] **Step 5: Write `scripts/04_build_target_list.py`** (`--sectors 99-108`, `--force`): fetch target lists, print rows per sector, fetch TIC params for unique TICs, cut, flag, write `TARGETS_CSV`, print: unique M dwarfs, (star, sector) pairs, count per flag, stars missing radius or mass.
- [ ] **Step 6: Run it for real** (network, a few minutes). Expected: per-sector rows in the thousands and not all identical; several thousand unique M dwarfs. If any sector's target list 404s (e.g. 108 not posted yet), the script warns and continues. Paste the printed summary into the task report.
- [ ] **Step 7: Checkpoint** (full test suite, list changed files).

### Task 2: Sector-filtered, safe, parallel download

**Files:**
- Modify: `src/transit_hunter/download.py` (`download_star`, add helpers)
- Create: `scripts/05_download_targets.py`
- Test: `tests/test_download.py`

**Interfaces:**
- Consumes: `targets.TARGETS_CSV`.
- Produces:
  - `download_star(tic, author="SPOC", exptime=120, max_sectors=None, out_dir=LC_DIR, keep_raw=False, verbose=True, sectors: Collection[int] | None = None) -> list[Path]` — when `sectors` is given, search-result rows whose `sequence_number` is not in it are skipped before downloading.
  - `is_valid_npz(path: Path) -> bool` — True only if the file opens and has `time` and `flux`.
  - `save_npz_atomic(path: Path, **arrays) -> None` — writes `path.with_suffix(".tmp.npz")` then `os.replace`.
  - `free_gb(path: Path) -> float` (`shutil.disk_usage`).
  - Existing-file skip in `download_star` uses `is_valid_npz`, not `exists()`.

- [ ] **Step 1: Write failing tests:**

```python
def test_save_npz_atomic_and_valid(tmp_path):
    p = tmp_path / "TIC1_S099_SPOC.npz"
    save_npz_atomic(p, time=np.arange(5.0), flux=np.ones(5))
    assert is_valid_npz(p) and not list(tmp_path.glob("*.tmp*"))

def test_truncated_npz_is_invalid(tmp_path):
    p = tmp_path / "TIC1_S099_SPOC.npz"
    save_npz_atomic(p, time=np.arange(5.0), flux=np.ones(5))
    p.write_bytes(p.read_bytes()[:20])
    assert not is_valid_npz(p)
    assert not is_valid_npz(tmp_path / "missing.npz")
```

- [ ] **Step 2: Run** — expected: FAIL. **Step 3: Implement.** **Step 4: Run** — expected: PASS.
- [ ] **Step 5: Write `scripts/05_download_targets.py`** (`--threads 6`, `--limit N` for trial runs, `--include-flagged`, default: all stars in `TARGETS_CSV`, flagged included so they can be searched and evaluated): first prints the number of stars and (star, sector) pairs still to fetch and the expected size (pairs x 0.18 MB) next to the free disk space, then groups by TIC, calls `download_star(..., sectors=<that star's sectors>)` in a `ThreadPoolExecutor`, checks `free_gb(LC_DIR) < 20` before each star and stops cleanly, appends failures to `results/download_failures.csv` (tic, sector, error), prints progress every 50 stars and the final count and size. Re-running retries only what's missing.
- [ ] **Step 6: Trial run** `--limit 20`; expected: files appear, time per star printed. Estimate the full run time from it and report it.
- [ ] **Step 7: Full run in the background** (`run_in_background`), hours. Continue with Task 4 meanwhile; Tasks 3 and 5 need it finished.
- [ ] **Step 8: Checkpoint.**

### Task 3: Deep-dip screen

**Files:**
- Modify: `src/transit_hunter/targets.py`
- Create: `scripts/06_screen_dips.py`
- Test: `tests/test_targets.py`

**Interfaces:**
- Consumes: `dataset.load_binned(path, cfg)`, `preprocess.detrend`, `preprocess.normalize`, `baseline.box_search(x, durations) -> (score, centre, dur)`, `baseline.default_durations(cadence_days)`, `dataset.tic_of`.
- Produces:
  - `max_dip_snr(path: Path, cfg: PipelineConfig) -> float` — whole light curve: load_binned, detrend (`round(cfg.detrend_window_days / cfg.cadence_days)` points), normalize, box_search over each contiguous finite segment; returns the max score (0.0 if too short).
  - `DEEP_DIP_SNR = 15.0`
  - `scripts/06_screen_dips.py`: computes `max_dip_snr` for every `.npz` (multiprocessing, 12 workers), sets `has_deep_dip=True` on the matching (tic, sector) rows of `TARGETS_CSV`, saves `results/dip_screen.csv` (tic, sector, max_snr) and prints how many were flagged.

- [ ] **Step 1: Write failing test** using the `fake_lc` helper pattern from `tests/test_pipeline.py` (copy it into a small `tests/conftest.py` shared fixture `make_lc_file(tmp_path, tic, depth=0.0)`):

```python
def test_max_dip_snr_flags_only_deep_dips(tmp_path):
    flat = make_lc_file(tmp_path, tic=1, depth=0.0)
    deep = make_lc_file(tmp_path, tic=2, depth=0.02)   # 2% eclipse, 4 h long
    cfg = PipelineConfig()
    assert max_dip_snr(flat, cfg) < DEEP_DIP_SNR
    assert max_dip_snr(deep, cfg) > DEEP_DIP_SNR
```

- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS.
- [ ] **Step 5: Run the screen** after Task 2's full download. Report the flagged fraction (expect a few percent; if > 20%, stop and report to Adir before Task 5 — that would mean the threshold or the detrending is wrong for M dwarfs, e.g. flares leaving dips).
- [ ] **Step 6: Checkpoint.**

### Task 4: Per-star transit injection

**Files:**
- Modify: `src/transit_hunter/inject.py`, `src/transit_hunter/dataset.py`, `src/transit_hunter/config.py`
- Test: `tests/test_inject_star.py`

**Interfaces:**
- Consumes: existing `TransitParams`, `A_RS_EARTH`.
- Produces:
  - `config.PipelineConfig` new fields: `rp_earth_range: tuple = (0.8, 12.0)`, `max_rp_rs: float = 0.3`, `fallback_rho_range: tuple = (5.0, 40.0)`, `fallback_rstar_range: tuple = (0.1, 0.6)`.
  - `inject.R_EARTH_PER_RSUN = 0.009168`
  - `inject.star_density(mass_sun, radius_sun) -> float` — `mass / radius**3`, `nan` if either is missing or <= 0.
  - `inject.sample_transit_params_for_star(rng, t_min, t_max, r_star: float, rho_star: float, rp_earth_range, period_range, b_max, max_rp_rs) -> tuple[TransitParams, float]` — returns params and the drawn planet radius in R_earth; redraws the radius until `rp_rs <= max_rp_rs`.
  - `InjectionDataset(..., star_table: pd.DataFrame | None = None)` — columns `tic, radius, mass`. When given, injection uses `sample_transit_params_for_star` with that star's R* and rho; a star with missing values draws R* and rho from the fallback ranges (log-uniform, per example) and is counted in `self.n_fallback_stars`. When `star_table is None`, behaviour is unchanged (old tests keep passing).
  - `params` grows from `[4]` to `[7]`: `depth, duration_days, t0_pos, rp_rs, b, rho_star, rp_earth` (last three 0 when `star_table is None` or y=0). Update the class docstring.

- [ ] **Step 1: Write failing tests:**

```python
def test_star_density():
    assert star_density(1.0, 1.0) == pytest.approx(1.0)
    assert star_density(0.3, 0.3) == pytest.approx(0.3 / 0.027)
    assert np.isnan(star_density(np.nan, 0.3)) and np.isnan(star_density(0.3, 0.0))

def test_planet_never_bigger_than_cap_on_tiny_star():
    rng = np.random.default_rng(0)
    for _ in range(500):
        p, rp_e = sample_transit_params_for_star(rng, 0, 1, r_star=0.1, rho_star=40.0,
            rp_earth_range=(0.8, 12.0), period_range=(20, 400), b_max=0.9, max_rp_rs=0.3)
        assert p.rp <= 0.3 and 0.8 <= rp_e <= 12.0
        assert p.rp == pytest.approx(rp_e * R_EARTH_PER_RSUN / 0.1)

def test_denser_star_gives_shorter_transit():
    rng1, rng2 = np.random.default_rng(1), np.random.default_rng(1)
    a, _ = sample_transit_params_for_star(rng1, 0, 1, 0.3, 1.0, (2, 2.0001), (50, 50.0001), 0.0, 0.3)
    b, _ = sample_transit_params_for_star(rng2, 0, 1, 0.3, 30.0, (2, 2.0001), (50, 50.0001), 0.0, 0.3)
    assert b.duration < a.duration

def test_dataset_uses_star_table(lc_files):   # reuse the fixture via tests/conftest.py
    stars = pd.DataFrame(dict(tic=range(1, 9), radius=[0.3] * 7 + [np.nan], mass=[0.3] * 8))
    ds = InjectionDataset(lc_files, deterministic=True, seed=3, p_inject=1.0, star_table=stars)
    d = ds.get_numpy(0)
    assert d["params"].shape == (7,) and d["params"][5] == pytest.approx(0.3 / 0.027, rel=1e-3)
    assert ds.n_fallback_stars == 1
```

Move the `lc_files` fixture and `fake_lc` from `tests/test_pipeline.py` into `tests/conftest.py` so both files share them.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run all tests** — PASS (old 15 included).
- [ ] **Step 5: Checkpoint.**

### Task 5: Baseline on the real M-dwarf sample

**Files:**
- Modify: `scripts/03_baseline_check.py`
- Test: `tests/test_targets.py` (helper only)

**Interfaces:**
- Consumes: `TARGETS_CSV`, `split_by_star`, `InjectionDataset(star_table=...)`, baseline metrics.
- Produces:
  - `targets.clean_paths(paths, targets_df) -> list[Path]` — keeps files whose (tic, sector) row has no flag set (`is_toi, is_ctoi, is_known_planet, is_eb, has_deep_dip` all False).
  - `03_baseline_check.py --targets`: clean paths → `split_by_star(seed=42)` → **test split only** → `InjectionDataset(test_paths, toi_table=toi, star_table=targets, deterministic=True)` → scores. Writes `results/baseline_mdwarf.json` (same keys as `baseline_check.json` plus `n_stars`, `n_fallback_stars`, `split: "test"`, `sample: "clean M dwarfs, sectors 99-108"`) and `results/baseline_mdwarf_completeness.png` (recovered fraction vs SNR bin). Without `--targets` the old behaviour stays, but it also scores only the test split, and prints that the 22 Nov numbers scored every window.
  - Windows are scored in a `multiprocessing.Pool(12)` (the test split may be thousands of windows).

- [ ] **Step 1: Write failing test:**

```python
def test_clean_paths_drops_any_flag(tmp_path):
    t = pd.DataFrame(dict(tic=[1, 2, 3], sector=[99, 99, 100], is_toi=[False, True, False],
        is_ctoi=False, is_known_planet=False, is_eb=False, has_deep_dip=[False, False, True]))
    paths = [tmp_path / "TIC1_S099_SPOC.npz", tmp_path / "TIC2_S099_SPOC.npz", tmp_path / "TIC3_S100_SPOC.npz"]
    assert clean_paths(paths, t) == paths[:1]
```

- [ ] **Step 2: Run** — FAIL. **Step 3: Implement** helper and script. **Step 4: Run tests** — PASS.
- [ ] **Step 5: Run** `.venv/Scripts/python.exe scripts/03_baseline_check.py --targets` and report ROC AUC, recall at 1% FPR, completeness table, `n_fallback_stars`. Don't interpret beyond the numbers; the analysis is Adir's.
- [ ] **Step 6: Checkpoint.**

### Task 6: Kaggle run bookkeeping (offline logic)

**Files:**
- Create: `src/transit_hunter/kaggle_ops.py`
- Test: `tests/test_kaggle_ops.py`

**Interfaces:**
- Produces:
  - `KAGGLE_DIR = ROOT / "kaggle"`, `KAGGLE_RESULTS = RESULTS_DIR / "kaggle"`, `HOURS_LOG = KAGGLE_RESULTS / "gpu_hours.csv"` (columns `start_utc, end_utc, hours, status, fingerprint`), `WEEKLY_BUDGET_H = 25.0`.
  - `week_start_utc(now: datetime) -> datetime` — most recent Saturday 00:00 UTC at or before `now` (tz-aware).
  - `hours_this_week(log: DataFrame, now: datetime) -> float` — sum of `hours` for rows with `start_utc >= week_start_utc(now)`, any status.
  - `fingerprint(paths: Iterable[Path]) -> str` — sha256 over sorted relative paths + file bytes.
  - `last_success_fingerprint(log) -> str | None` — fingerprint of the latest row with `status == "complete"`.
  - `decide(log, now, fp: str, job_limit_h: float) -> tuple[bool, str]` — `(False, "nothing new")` if `fp == last_success_fingerprint(log)`; `(False, "over budget: X h used")` if `hours_this_week + job_limit_h > WEEKLY_BUDGET_H`; else `(True, "run")`.

- [ ] **Step 1: Write failing tests:**

```python
UTC = timezone.utc
def test_week_start_is_saturday_midnight_utc():
    assert week_start_utc(datetime(2026, 11, 25, 9, tzinfo=UTC)) == datetime(2026, 11, 21, tzinfo=UTC)  # Wed -> Sat
    assert week_start_utc(datetime(2026, 11, 28, 0, 0, tzinfo=UTC)) == datetime(2026, 11, 28, tzinfo=UTC)
    israel = timezone(timedelta(hours=2))
    assert week_start_utc(datetime(2026, 11, 28, 1, 0, tzinfo=israel)) == datetime(2026, 11, 21, tzinfo=UTC)  # still Fri 23:00 UTC

def _log(rows): return pd.DataFrame(rows, columns=["start_utc", "end_utc", "hours", "status", "fingerprint"])

def test_failed_runs_count_hours_but_are_retried():
    now = datetime(2026, 11, 25, 9, tzinfo=UTC)
    log = _log([[pd.Timestamp("2026-11-24T07:00Z"), pd.Timestamp("2026-11-24T10:00Z"), 3.0, "error", "abc"]])
    assert hours_this_week(log, now) == 3.0
    assert decide(log, now, "abc", 2.0) == (True, "run")

def test_skip_when_nothing_new_or_over_budget():
    now = datetime(2026, 11, 25, 9, tzinfo=UTC)
    log = _log([[pd.Timestamp("2026-11-22T07:00Z"), pd.Timestamp("2026-11-22T07:10Z"), 0.2, "complete", "abc"],
                [pd.Timestamp("2026-11-23T07:00Z"), pd.Timestamp("2026-11-24T05:00Z"), 22.0, "complete", "def"]])
    assert decide(log, now, "def", 1.0) == (False, "nothing new")
    ok, why = decide(log, now, "new", 3.0)
    assert not ok and why.startswith("over budget")

def test_fingerprint_changes_with_content(tmp_path):
    f = tmp_path / "job.yaml"; f.write_text("job: smoke")
    a = fingerprint([f]); f.write_text("job: train"); assert fingerprint([f]) != a
```

- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS.
- [ ] **Step 5: Checkpoint.**

### Task 7: Kaggle dataset, GPU notebook and runner

**Precondition (Adir, by hand):** Kaggle account with a verified phone; `KAGGLE_USERNAME` and `KAGGLE_API_TOKEN` (or `KAGGLE_KEY`) filled in the project `.env`. Login verified working on 25 Nov. Check only that both are non-empty (`python -c` with `dotenv_values`, printing `set`/`missing`, never the values). Stop and ask Adir if either is missing.

**Files:**
- Modify: `pyproject.toml` (add `"kaggle"` and `"python-dotenv"` to `dev`), `.gitignore` (add `kaggle/build/`, `results/kaggle/`)
- Create: `scripts/kaggle_sync_data.py`, `kaggle/job/job.yaml`, `kaggle/job/kernel-metadata.json`, `kaggle/job/transit_hunter_job.ipynb`, `scripts/kaggle_run.py`

**Interfaces:**
- Consumes: Task 6 functions; Kaggle username from `kaggle.api` after `authenticate()` (`api.get_config_value("username")`), never from the file.
- Produces:
  - Kaggle dataset `<user>/transit-hunter-data` (private): `transit_hunter-*.whl` (built with `uv build --wheel` into `kaggle/build/`), `lc.zip` of `data/processed/lc`, `catalogs/` CSVs. `kaggle_sync_data.py` creates it with `api.dataset_create_new(..., public=False, dir_mode="zip")` the first time, then `dataset_create_version` only if `fingerprint` of the upload folder changed (stored in `kaggle/build/data_fingerprint.txt`).
  - `kernel-metadata.json`: `id <user>/transit-hunter-job`, `kernel_type "notebook"`, `is_private true`, `enable_gpu true`, `enable_internet true`, `dataset_sources ["<user>/transit-hunter-data"]`. Generated by `kaggle_run.py` with the real username.
  - `job.yaml`: `job: smoke`, `time_limit_h: 1`.
  - Notebook (`job: smoke`): print `torch.cuda.get_device_name(0)`; `pip install` the wheel from `/kaggle/input/transit-hunter-data/`; run `pytest -q` from the wheel's tests if bundled, otherwise import every module; time 50 forward+backward passes of a tiny 1D CNN (3 conv layers, batch 256, length 1024) on GPU and CPU; write `/kaggle/working/outputs/summary.json` with `gpu, torch_version, tests_ok, gpu_ms_per_step, cpu_ms_per_step, job`. Unknown `job` value → write `summary.json` with `error` and exit.
  - `scripts/kaggle_run.py [--force]`: reads `HOURS_LOG`; `fp = fingerprint(kaggle/job/* + dataset fingerprint)`; `decide(...)`; if skip, append nothing, print the reason, exit 0. Else `kernels_push`, poll `kernels_status` every 2 min until `complete`/`error`/`cancelAcknowledged` or `time_limit_h + 0.5 h`, `kernels_output` into `results/kaggle/<YYYY-MM-DD>/`, append a row to `HOURS_LOG` (hours = wall time from push to end, status from Kaggle or `timeout`), print `summary.json`. Exit code 0 on complete, 1 otherwise.

- [ ] **Step 1:** Precondition check; `uv pip install --python .venv/Scripts/python.exe -e ".[dev]"`; run a one-line check that calls `load_dotenv()` and then `KaggleApi().authenticate()`; expected: `ok`.
- [ ] **Step 2:** Write `kaggle_sync_data.py`; run it. Expected: dataset created, private. Confirm with `kaggle datasets list --mine`.
- [ ] **Step 3:** Write the notebook, `job.yaml`, `kaggle_run.py`. Run `kaggle_run.py`. Expected: status `complete`, `summary.json` shows a GPU name (T4 or P100) and `gpu_ms_per_step < cpu_ms_per_step`; one row in `gpu_hours.csv`.
- [ ] **Step 4:** Run `kaggle_run.py` again. Expected: `nothing new`, no push, no new row.
- [ ] **Step 5: Checkpoint.**

### Task 8: Daily scheduled task and docs

**Files:**
- Modify: `docs/AI_USAGE.md`, `CLAUDE.md`, `docs/PLAN.md`, `README.md` (how to run 04/05/06/kaggle scripts)

**Interfaces:**
- Consumes: `scripts/kaggle_run.py` exit codes and `results/kaggle/<date>/summary.json`.
- Produces: Claude Code desktop scheduled task `kaggle-daily-gpu` (`mcp__scheduled-tasks__create_scheduled_task`), cron `0 9 * * *`, working folder the project root. Its prompt, verbatim:

  > Run `.venv/Scripts/python.exe scripts/kaggle_run.py` in C:\Users\Adir\Desktop\Coding\Dev\exoplanet-hunter and wait for it to finish (it can take over an hour; run it in the background and wait for the notification). Then write `results/kaggle/<today YYYY-MM-DD>/report.md` in plain English: whether it ran or was skipped and why, wall time, GPU hours used this week from `results/kaggle/gpu_hours.csv`, the key numbers in `summary.json`, and any error text. Do not edit code, change job.yaml, commit, push, or start another run. Never open the .env file or any kaggle.json.

- [ ] **Step 1:** Create the task. Then trigger one run with `run_scheduled_task`; expected: a `report.md` saying "skipped: nothing new" (Task 7 already ran this job).
- [ ] **Step 2:** Update docs: `AI_USAGE.md` row for 25 Nov (what Claude built; Adir's decisions: Kaggle, M dwarfs sectors 99-108, per-star injection, 09:00); `CLAUDE.md` "What exists", "Open decisions" (1 is decided), "Environment" (Kaggle in use, scheduled task, PC must be on at 09:00); `PLAN.md` statuses.
- [ ] **Step 3: Final checkpoint:** full test suite passes; list all changed and new files; report baseline numbers, download size, dip-screen fraction and the Kaggle smoke-test result to Adir. Ask whether to commit.
