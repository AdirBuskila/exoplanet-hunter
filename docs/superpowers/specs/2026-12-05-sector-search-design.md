# Whole-sector search with cross-fitted models: design

Date: 5 Dec 2026. AI-assisted (Claude), written from a conversation with Adir. Adir decided the
approach (cross-fitting, option B below); every other choice is marked **(Claude's call)** and is open
to Adir's correction.

## Why

The detector (TransitUNet, `detach_locator: true`, 5-seed ensemble) has only been tested on 7-day
windows with one synthetic transit injected. To find real single and duo transits, it has to scan every
light curve in our M-dwarf sample and turn its per-time-step scores into a ranked list of events. That
list feeds vetting (next design) and, after vetting, the ExoFOP submission. For the course it is the
"does it work on real data" result: recovery of known planet candidates (TOIs) and the size of the
candidate list.

## Goals
1. Every light curve in the sample (17,284 light curves of 10,743 M dwarfs, sectors 99-108, 2-min SPOC)
   is searched by models that never trained on that star.
2. Output: one table of events (time, duration, depth, scores, physics estimates, flags) and one per-star
   summary, enough to start vetting.
3. Measured, not assumed: how many events to expect from noise alone (false-alarm rate), what fraction of
   real transits the whole search recovers (completeness vs SNR), and how many known TOIs it finds.
4. Cross-validated detection metrics for the cross-fitted models (a bonus result for the report).

## Non-goals
- Vetting (odd/even, secondary, centroid, Gaia, TRICERATOPS, EB catalogues): next design.
- Period search for duo transits: events of one star are grouped and flagged, nothing more.
- FFI (30-min / 200-s) data, sectors outside 99-108, stars outside the M-dwarf cut.
- Submitting anything anywhere.

## Anti-goals (a failure even if it runs)
- **Leakage:** a clean star searched by a model that trained on it. The search must refuse to run if this
  can happen (assert on fold membership).
- **A candidate list in the public repo.** Event and candidate tables only go to the git-ignored
  `results/candidates/`. Committed files hold only aggregate numbers and known-TOI results.
- Calling anything a discovery. Wording stays "events" and "candidates".

## Constraints
- GPU: Kaggle T4, 25 h/week self-imposed cap (30 h quota); this week 0 h used. Your PC has no GPU.
- Kaggle runs go through `scripts/kaggle_run.py` + `kaggle/job/job.yaml` + `job_notebook.py`; new code
  reaches Kaggle only through `scripts/kaggle_sync_data.py` (wheel + tests + catalogs + lc.zip).
- Pipeline settings stay as in training (`PipelineConfig`): 10-min cadence, 1024-point windows (7.1 d),
  1-day pad each side for detrending, 2-day running-median detrend, gaps up to 1 h filled.
- AI policy: code marked `# AI-assisted (Claude): ...`; Adir must be able to explain it.

## Approaches considered (Adir chose B)
- **A. Search only stars the current models never trained on** (test split 2,119 light curves, the 1,414
  deep-dip stars, the 155 known-object stars). Free, but skips ~6,400 clean stars (~70%).
- **B. Cross-fitting (chosen).** Split the clean stars into 5 groups ("folds"); for each fold train models
  on the other 4. Every clean star is searched only by models that never saw it. ~4.5 GPU hours.
  Unbiased for all stars and defensible in an oral exam.
- **C. Search everything with the current models.** Cheapest, but training labelled every real dip in the
  training stars "no transit", so sensitivity on 70% of the sample is reduced by an unknown amount.

## Design

### 1. Folds (Claude's call on the details)
- Clean stars (9,174, same `clean_paths` rule as training) are shuffled with a fixed seed and cut into
  5 folds by star (`dataset.crossfit_folds`). The fold table (tic -> fold) is written to
  `data/catalogs/crossfit_folds.csv` and synced with the catalogs, so Kaggle and local code agree.
- Model for fold k: trains on folds != k. Of those stars, 15% (fixed seed) are its validation set
  (checkpoint choice and temperature fit). Fold k is its held-out test set, with deterministic injections
  like today's test split.
- 3 seeds per fold (0-2) -> 15 models. Same training settings as `unet_detloc_s*` (30 epochs,
  `detach_locator: true`, 0.6 h budget each). Run names `cf_f{k}_s{seed}`.
- Stars that never enter training (deep-dip flagged, known objects, and the one star with no file) are
  searched by all 15 models.
- Bonus: the 5 held-out folds give cross-validated findable R@1% over all clean stars.

### 2. Getting models to the search job (Claude's call)
Two Kaggle jobs, not one, so a bug in the search does not cost the 4.5 h of training:
1. `job: train` with the 15 `cf_*` runs (time limit ~5.5 h).
2. After it finishes, `kaggle_sync_data.py` gains an option to include checkpoints: it copies
   `model.pt` + `config.json` + `metrics.json` (temperature) of the named runs into `models/` in the
   dataset (~90 MB). Then `job: search` runs.

### 3. Scanning one light curve (Claude's call)
- Load and bin as in training (`load_binned`), then slide 1024-point windows with **stride 256**
  (every time step is seen by up to 4 windows; ~10 windows per sector, ~175,000 in total). Same
  detrending and normalisation per window as `InjectionDataset`.
- Windows with more than **25%** missing points are skipped. **(Adir's choice, 5 Dec, after the build
  found it.)** The newest sectors have 1-2 h gaps every day, so with the 5% limit used until now only 52%
  of the real data could be searched (S106 19%, S107 12%, S108 0%) and training never saw those sectors.
  At 25%, 86% is searched. The cross-fit models are trained with the same 25% limit (`pipeline:
  {max_nan_frac: 0.25}`), and the search reads the limit from the models' `config.json`. Long gaps still
  leave blind spots; each light curve records its **searched fraction** so completeness can account for it.
- Per window and per model: calibrated window probability `sigmoid(logit / T)` (T from that model's
  validation fit), per-step transit probability `sigmoid(seg)`, and the physics estimates.
- Ensemble: mean over the models allowed for that star (3 for clean stars, 15 otherwise). The spread
  (std) across models is kept as an uncertainty.
- Stitching: the per-step probability of a time step is the mean over the windows that cover it,
  weighted so the outer 64 steps of each window count half (edges have less context).

### 4. From scores to events (Claude's call; thresholds tuned on injections, see 6)
The Kaggle job does NOT extract events. It saves, per light curve and per run variant (real, inverted,
injected), the stitched per-step probability (float16), the per-window ensemble probabilities, spread and
physics estimates. Event extraction below runs locally on CPU in `scripts/10_search_report.py`, so
thresholds can be re-tuned without another GPU job. **(Claude's call, after the builder check.)**
- An event is a run of time steps with stitched per-step probability > 0.5; runs closer than 1 h are
  merged; runs shorter than 30 min are dropped.
- Per event: start/end/mid time (BTJD), duration, depth and SNR measured directly on the detrended flux,
  peak per-step probability, **event score** = highest ensemble window probability among windows that
  contain the whole event, model spread, physics estimates (Rp/Rs, b, duration, t0) from that window.
- Flags: matches a known TOI transit (`catalog.known_transit_mask`), star is a known EB, star is
  deep-dip flagged, event near a data gap (within 0.5 d), searched by 3 or 15 models.
- Events with event score >= 0.1 are kept in the table (low on purpose); the cut for vetting is chosen
  afterwards from the measured false-alarm rate.
- Threshold tuning (0.5 / 1 h / 30 min above are starting values) uses ONLY the injections into fold 0
  and into the 15-model stars' tuning half; every reported completeness number comes from the other
  folds/half, so tuning and reporting never share data. **(Claude's call.)**

### 5. Duo transits
Events are grouped per star across sectors. A star with 2+ events of similar depth (within a factor of
2) and duration (within 30%) is flagged `duo`. No period fitting here.

### 6. Measuring the search itself (run in the same `search` job)
- **Inverted light curves (false alarms from noise):** flip every light curve upside down (dips become
  bumps, real transits disappear, noise and systematics stay), run the identical search, count events
  per light curve above each score. This gives the expected number of noise events at any threshold.
  **Where the flip happens (Adir's choice, 5 Dec): after cleaning.** The light curve goes through the
  same `load_binned` step as the real search (`clean()` has clipped flare peaks above 5 sigma, then
  binning and gap filling), and only then is the flux flipped around its median (2*median - flux),
  before windowing and detrending. Binning is an average, so flipping before or after it gives the same
  result. Leftover flare tails become
  shallow dips, so the count is slightly too high (on the safe side). No extra clipping of downward
  spikes in the flipped run. In the report: "the same data the search saw, upside down".
- **Injection-recovery on full sectors:** for the held-out light curves of each fold, and for the stars
  scored by all 15 models (split in half by star: tuning / reporting), inject one batman
  transit per light curve (same per-star parameter ranges as training, fixed seed), run the whole search,
  and count a recovery when an event overlaps the injected mid-time. Completeness vs SNR and depth, for
  the full pipeline including stitching and gaps.
- **Reported per group (Claude's call):** false-alarm curve, completeness and the suggested cut are given
  separately for clean stars (3 models) and the deep-dip/known stars (15 models), since averaging more
  models changes the score distribution and those stars are noisier.
- **Known TOI recovery:** for the stars with TOIs, the fraction of predicted TOI transits (from ExoFOP
  epoch and period, inside searched data) that become events, by TOI depth/SNR.

### 7. Outputs
- Git-ignored `results/candidates/search_<date>/`: `events.csv`, `stars.csv`, `inverted_events.csv`,
  plots of the top 200 events (light curve around the event with the per-step probability below).
- Committed `results/search_<date>.md`: aggregate numbers only (events per threshold, false-alarm curve,
  completeness table, TOI recovery, cross-validated metrics). No TIC numbers of new events.

### 8. Code
- `src/transit_hunter/search.py`: windowing, ensemble scoring, stitching, event extraction, flags, duo
  grouping, injection and inversion helpers. Pure functions where possible so they test on CPU.
- `dataset.crossfit_folds`, the fold table writer, the leakage assert.
- `job_notebook.py`: new `job: search` (loads models from the dataset, writes the outputs above).
- `scripts/09_crossfit_folds.py` (writes the fold table), `scripts/10_search_report.py` (turns the
  downloaded outputs into the committed report and the private tables).
- Tests (CPU, tiny): fold table has no star in two folds; a star is never scored by a model of its own
  fold; stitching of overlapping windows; event merge/drop rules on a synthetic score curve; an injected
  deep box transit in a synthetic light curve comes out as one event at the right time; inversion keeps
  noise but removes dips.

## Left to the builder
Batching and data loading on Kaggle, file formats inside the job, plot styling, exact CLI flags, how the
report script lays out tables, smoke-test sizes.

## Open for Adir later (not blocking)
- The vetting threshold (after seeing the false-alarm curve).
- Whether the cross-fitted ensemble also replaces the current 5-seed ensemble as the reported detector.
