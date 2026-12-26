# Project diary, 29 Nov - 17 Dec 2026 (AI-assisted, Claude)

Moved here word for word from `CLAUDE.md` on 17 Dec 2026, because the hand-over had grown to 52 kB and every session has to read it. Nothing was
deleted. `CLAUDE.md` holds the current state; look here for the details of a run, a script's options or why something was done. New diary entries go
at the end of this file. Decisions with their reasons: `docs/AUTO_DECISIONS.md`.

- First results (29 Nov, `results/model_results_2026-11-29.md`): ensemble of 5 TransitUNets on the test
  split: AUC 0.654, R@1% 0.217 (box search 0.609 / 0.13); findable (SNR >= 7) AUC 0.986, R@1% 0.876;
  recovered 0.87 at SNR 10-15 (box 0.11). Ablation: WITHOUT the physics head findable R@1% is 0.912 (better
  than all 5 full-model seeds), so the physics head hurts detection; it is useful for duration/t0.
  Synthetic flares made no difference to flare false alarms (0.6%). One seed per ablation so far.
  AstroNet baseline (30 Nov, fp32, 1 seed, 20 epochs, best epoch 19): AUC 0.608, R@1% 0.169, findable
  AUC 0.930, findable R@1% 0.693 (`results/kaggle/2026-11-30/run4/`). It dies in fp16; keep `amp: false`.
- 30 Nov: Adir chose "more seeds first" for the physics head. Run 5 (`unet_no_physics` seeds 1-4) is in:
  5 vs 5 seeds, findable R@1% 0.908 (0.900-0.916) without the head vs 0.868 (0.854-0.872) with it, every
  no-physics seed above every full seed (Welch p = 0.00003). Confirmed: joint training with the physics
  head costs detection. Next decision for Adir: detach it (`detach_locator: true`), two-stage training,
  or drop it from the detector. Details in the results file ("Update 30 Nov").
- 2 Dec: Adir chose to try detaching the head. `detach_locator` only stops gradients into the seg logits;
  the physics loss still trains the shared encoder/transformer/decoder. New switch `detach_trunk` (model.py)
  stops it reaching any shared layer. Run 6 (`kaggle/job/job.yaml`, started 2 Dec by hand): 5 seeds each
  of `unet_detloc_s*` and `unet_dettrunk_s*`, plus `astronet_fp32_e40_s*` (40 epochs, 5 seeds). ~5 h GPU.
  Compare findable R@1% with no-physics (0.908) and full (0.868), and the duration/t0 errors of the head.
- 2 Dec, run 6: `detach_locator` (5 seeds) gives findable R@1% 0.906, same as no head (0.908, p = 0.74),
  and BETTER physics estimates than joint training (duration error 6.9% vs 9.3%, t0 6.2 vs 7.4 min).
  Chosen detector: TransitUNet + `detach_locator: true`. AstroNet fp32 40 epochs x 5 seeds: 0.867 (it was
  under-trained before), so our real lead is ~4 points. `detach_trunk` runs crashed (Kaggle attached the
  previous dataset version, 1.5 min after the upload); rerun as run 6b. Fix: `data_version.txt` stamp in
  the dataset, the notebook checks it before installing, `kaggle_run.py` retries up to 3x (10 min apart).
- 4 Dec, run 6b: `detach_trunk` (physics loss trains only the head) detects the same (0.907) but its
  physics estimates are worse (duration 9.6% vs 6.9%, t0 9.0 vs 6.2 min, all p < 0.01). Settled:
  `detach_locator: true` is the detector; the physics loss helps the shared layers, only the path into
  the seg logits hurt. Next: ensemble of the detloc variant, whole-sector search, TOI recovery, vetting.
- 5 Dec: whole-sector search designed with Adir (`docs/superpowers/specs/2026-12-05-sector-search-design.md`,
  plan `docs/superpowers/plans/2026-12-05-sector-search.md`) and built on branch `feature/sector-search`
  (uncommitted). Adir chose CROSS-FITTING: clean stars in 5 folds (`data/catalogs/crossfit_folds.csv`, written once
  by `scripts/09_crossfit_folds.py`; never rewrite it after training), 15 models `cf_f{k}_s{seed}` (3 seeds/fold,
  detach_locator), each clean star scored only by its own fold's models (leakage guard in `search.allowed_members`);
  deep-dip/known stars by all 15. Flip light curves AFTER cleaning for the false-alarm test (Adir). Found while
  building: with the 5% missing-data limit only 52% of the data is searchable (S106-108 have 1-2 h gaps every day);
  Adir chose max_nan_frac 0.25 for the cf models AND the search (`TrainConfig.pipeline`; the search reads it from the
  models' config.json). Run 7 = the 15 cf models (~4.5 GPU h, started 5 Dec). Then: `kaggle_sync_data.py --models
  results/kaggle/<date>/outputs/cf_f*_s*`, `job: search` (writes real/inverted/injected step probabilities), then
  locally `scripts/10_search_report.py --outputs .../search --date <date> --runs ".../cf_f*_s*"` -> private
  `results/candidates/search_<date>/` + committed `results/search_<date>.md`. Vetting threshold = Adir's call
  after seeing the false-alarm curve.
  Run 7's models predate the fold-table record in config.json, so the search `job.yaml` must carry
  `fold_sha256: 9df074d19c1ab4cc824a5a5eb85aa51e28039f015603d3703a24087b85011e9b` (the table they trained with); the
  search refuses any other table. `kaggle_sync_data.py` refuses to sync without `--models` while job.yaml says search.
- 6 Dec: run 7 hit its 5.5 h limit after 8 of 15 cf models (each takes 0.64 h, not 0.3 h; ~1.2 min/epoch x 30).
  Finished models in `results/kaggle/2026-12-06/run7/outputs/` (held-out findable R@1% 0.911-0.940); the cut-off
  cf_f3_s1 is in `run7/cf_f3_s1_cut_off` (do not use). Run 7b (the 7 missing models, same old wheel, no re-sync)
  pushed 6 Dec ~08:15 and finished 10:31 UTC (4.5 GPU h, all 7 complete, held-out findable R@1% 0.913-0.942;
  outputs in `run7b/outputs/`). All 15 cf models exist. Search 1 (`job: search`, time limit 5 h, fold_sha256 set)
  pushed 6 Dec after `kaggle_sync_data.py --models` with both folders' cf_f*_s* dirs.
- 7 Dec (Adir): the daily task ends each run with a progress image: it updates the road map `docs/progress.yaml`
  (stages done / now / todo + a short detail line), runs `scripts/progress_image.py --date <date>` ->
  `results/daily/<date>_progress.png`, and puts it inline at the top of its email and daily report.
- The daily task only pushes when `kaggle/job/*` or the synced data changed: when a run is finished, the
  next one must be written into job.yaml or nothing trains (this is why nothing ran on 1-2 Dec).
- `kaggle_run.py` (30 Nov): the wait limit now counts from the first "running" (max 4 h in the queue);
  before, a 2 h 22 min queue made it give up on a job that then finished fine. Not yet tested on a real run.
- 7 Dec (daily task): search 1 stopped after 1 s on Kaggle (stale dataset) and the timed-out wait logged it as
  23.2 GPU h. Fixed: `gpu_hours` trusts the notebook's started/finished even after a timeout, else counts from the
  first "running"; a waited-for job that hit a stale dataset is pushed again. That log row was corrected to 0.084 h
  (backup `results/kaggle/gpu_hours_before_fix_2026-12-07.csv`). Search 1 pushed again 7 Dec ~10:10 UTC.
  Same day, chat session (Adir: "do it all"): Kaggle's status API said "queued" for 13 h after that job had run,
  so `kaggle_run.py` now also downloads only summary.json every 20 min (a finished one for this run ends the wait),
  waits up to 30 min for the dataset to be "ready" before a push, and a watcher attaching to an already queued job
  takes the last logged run's END as the earliest push time (`kaggle_ops.attached_job_since`; before, it would have
  taken yesterday's failed summary as the new job's result and pushed a third time). Merged with the daily task's
  PR into master the same day.
- Vetting of candidates: odd/even, secondary eclipse, centroid shift, Gaia neighbours, duration vs
  stellar density, TRICERATOPS, eclipsing-binary catalogues, ExoFOP cross-match.
  8 Dec (daily task): first part built, `src/transit_hunter/vetting.py` + `scripts/11_vet_events.py`: local
  quadratic detrend + local SNR, trapezoid V-shape, implied radius (> 22 R_earth), minimum period from duration
  and TIC density (> 3650 d), flux step / asymmetry (errors x red-noise beta), duo depth agreement. Flags only,
  thresholds in `VetThresholds` (Claude's values, to review). `--events <events.csv>` writes private
  `vetted.csv`; `--injection-test N` measured 92.8% of 2000 injected planets passing (76.6% at SNR 7-10),
  `results/vetting_injection_2026-12-08.md`. Still to build: secondary eclipse / odd-even at duo periods,
  centroid (needs target pixel files), Gaia neighbours, EB catalogues, ExoFOP, TRICERATOPS.
  9 Dec (daily task): `--known-objects` control on real signals (`results/vetting_known_2026-12-09.md`):
  confirmed-planet transits with local SNR >= 5 pass 95-99%; the checks catch only 24 of 48 eclipsing-binary
  dips (the missed ones look like giant planets: probably blends -> centroid / Gaia neighbours matter most).
  The duo depth check now uses red-noise errors; as duos (consecutive transits of one planet) 2.0% of 392
  pairs are wrongly flagged.
- 8 Dec: search 1 vanished from Kaggle's queue without output after ~21 h; re-pushed 07:09 UTC unchanged.
- 9 Dec (daily task): that push DID run (8 Dec 16:43 UTC, after its watcher had stopped) but stopped in the test
  health check: tests importing `scripts/*.py` fail on Kaggle (the dataset ships only tests + package). Tests now
  load scripts through `conftest.load_script`, which skips when the script is absent. `kaggle_run.py` now collects
  a job that finished after a `queue_timeout` row instead of pushing over it. Notebook slug kept (it ran).
  Dataset re-synced, search pushed a 4th time 9 Dec (watcher log `results/kaggle/kaggle_run_2026-12-09.log`).
  Then: `10_search_report.py`, `11_vet_events.py --events`.
- 9-10 Dec: search 1 COMPLETE (31 GPU min, all 17,284 light curves, 86% of data searched; outputs
  `results/kaggle/2026-12-09/outputs/search`, report `results/search_2026-12-09.md`, private events in
  `results/candidates/search_2026-12-09/`). Injection completeness (clean, SNR >= 7) 0.90-0.98. Problem: flipped
  light curves give 3,230 events at score >= 0.9 vs 174 real, so no cut reaches 0.01 noise events/light curve
  (not flares, not variability; likely the models never saw flipped data). Known TOIs: 50-60% recovered for
  P > 3 d, 3-13% for P < 3 d (short transits are out of scope by design). OPEN for Adir: which noise model
  (flipped = conservative / other null / train with flipped negatives) and the vetting cut.
- 13 Dec (daily task): the flipped-noise excess is in the models: on held-out noise windows (same data upright vs
  flipped, `scripts/12_inverted_window_fpr.py`, `results/flipped_noise_2026-12-13.md`) 10.7% (9.1-13.0%) of flipped
  windows pass the 1%-of-upright threshold, 3.4% at 0.1%; all 15 models. New OFF-by-default switch
  `PipelineConfig.p_neg_invert` (flipped non-injected training windows labelled negative) + metric
  `inverted_windows_false_positive_rate` in train.py. Run 8 (job.yaml, ~2 GPU h, pushed 13 Dec, dataset re-synced):
  `cf_inv_f0_s{0,1,2}` = cf_f0_s* + p_neg_invert 0.25, a paired trial of option (c). Compare with
  `12_inverted_window_fpr.py` on both sets (cf_f0 now: 9.8% / 5.2%) and findable R@1% (cf_f0: 0.912). Noise-test choice
  is still Adir's. NOTE: the dataset no longer holds the 15 cf models; a new search needs `kaggle_sync_data.py --models`.
- 13 Dec (chat, Adir: "do all, pick the best choices"): PRs 2-6 merged into master. Noise test DECIDED as a rule on
  run 8's result (daily task applies it when run 8 is collected; compare `12_inverted_window_fpr.py` on cf_inv_f0_s* vs
  cf_f0_s*, same 3,000 windows, and findable R@1% from metrics.json):
  * PASS = mean flipped pass rate at the 1% threshold <= 2% (cf_f0: 9.8%) AND mean held-out findable R@1% >= 0.90
    (cf_f0: 0.912) -> option (c): train the other 12 `cf_inv_f{1-4}_s{0,1,2}` (same settings, p_neg_invert 0.25) in
    two jobs of 6 (each ~4 GPU h, time limit 5 h; ordered seed then fold), then `kaggle_sync_data.py --models` with
    all 15 cf_inv dirs, search 2 (job: search, same fold_sha256 if the configs lack it), then the report; the cut =
    lowest score with <= 0.01 flipped noise events per light curve.
  * Flipped rate drops but recall < 0.90 -> one more 3-model trial at p_neg_invert 0.1, same rule.
  * Flipped rate stays > 2% -> option (b): keep the current models and search 1; noise ceiling = every real event
    counted as noise (0.012 events/light curve at score >= 0.9, clean stars); vet events at score >= 0.9.
  In every case vetting (`11_vet_events.py --events`) runs on the events above the cut.
- 13 Dec 21:30 (daily task): vetting gained `secondary_dip` (other dip >= 10 sigma with a different depth, same
  detrend for both; 1.1% of injected planets flagged, 4/48 EB dips caught) and `duo_aliases` -> `duo_no_period` +
  `duo_*` columns (periods P = gap/n >= 1 d that survive all sectors; predicted epochs stacked, timing window grows
  with orbits; true period lost for 1.3% of 392 known-planet pairs). Run 8 was running on Kaggle (started ~20:50).
- 13 Dec evening (chat): run 8 COLLECTED (2.1 GPU h). cf_inv_f0_s*: flipped pass rate 2.3% at the 1% threshold
  (cf_f0: 9.8%), 0.8% at 0.1% (5.2%); findable R@1% 0.907 (0.913). Narrow miss of the 2% rule -> NOT applied
  automatically; Adir is asked: (c) train the 12 other cf_inv models anyway, or (b) as the rule says. Until he answers,
  the daily task does not start either branch (`results/flipped_noise_2026-12-13.md`). Also fixed: TrainConfig.from_dict
  refused saved config.json files (fold_sha256); it now skips record-only keys.
  ANSWERED ~23:00: Adir chose (c). Run 9a queued (cf_inv_f{1-4}_s0, cf_inv_f{1,2}_s1, ~4 GPU h); next 9b =
  cf_inv_f{3,4}_s1 + cf_inv_f{1-4}_s2 (same settings), then `kaggle_sync_data.py --models` with all 15 cf_inv dirs
  (run 8's are in results/kaggle/2026-12-13/outputs), search 2 (cf_inv configs carry fold_sha256), report,
  cut = lowest score with <= 0.01 flipped noise events per light curve.
- 14 Dec 01:30 (daily task): run 9a training on Kaggle (pushed 13 Dec 21:13 UTC); run 9b (cf_inv_f{3,4}_s1,
  cf_inv_f{1-4}_s2) already written into job.yaml, pushed by the first run after 9a is collected. New vetting step:
  nearby-star (blend) check, `neighbours.py` + `scripts/13_neighbour_check.py` (TIC neighbours via MAST, cache
  `results/candidates/tic_neighbours.csv`; needed eclipse depth D = depth / flux ratio). Informational, NOT a flag: a
  neighbour could make 95% of known-planet transits (shallow) vs 67% of EB dips; only 1 of the 18 EB dips missed by
  the other checks could be a 2-px blend, so missed EBs are mostly on-target (`results/neighbours_known_2026-12-14.md`).
  Still to build: odd/even for duos, TRICERATOPS (ExoFOP match, the joined candidate table and the centroid
  test: done 14 Dec).
- 14 Dec (daily task): 01:30 nearby-star blend check (`neighbours.py`, `scripts/13_neighbour_check.py`): information
  only, it cannot reject shallow dips; the EB dips that pass our checks are mostly NOT blends. 05:30: run 9a COLLECTED
  (3.9 GPU h, `results/kaggle/2026-12-14/outputs/`, 6 cf_inv models): flipped pass rate 2.3% at the 1% threshold (old
  models, same fold/seed: 10.6%), 0.27% at 0.1% (2.6%), findable R@1% 0.917 (0.926); all 9 cf_inv so far: 2.3%, 0.914.
  Run 9b (last 6) pushed 05:31 local. After it: `kaggle_sync_data.py --models` with all 15 cf_inv dirs (2026-12-13,
  2026-12-14 and 9b's folder), `job: search` (search 2), `10_search_report.py`, then `11_vet_events.py --events`,
  `13_neighbour_check.py --events`, `14_exofop_crossmatch.py --events`.
  ExoFOP cross-match built (`exofop.py`, `scripts/14_exofop_crossmatch.py`, `results/exofop_crossmatch_2026-12-14.md`):
  today's TOI + CTOI tables (dated copies in data/catalogs; never overwrite `exofop_toi.csv`, the trained models'
  masks depend on it); status per event incl. `toi_similar` (same depth/duration within x2 as the star's TOI but off
  the predicted time = drifted ephemeris, treated as known). Search 1, score >= 0.9: 637 events, 115 known, 519 on
  stars with no TOI/CTOI. Vetting still to build: TRICERATOPS (centroid: done 14 Dec 13:30).
- 14 Dec 09:30 (daily task): `scripts/15_candidate_table.py --events <events.csv> --min-score <cut> --date <d>
  --symmetry results/candidates/dip_bump_symmetry_2026-12-14.csv` = the whole vetting chain in one command (checks
  of 11, neighbours of 13, ExoFOP of 14) -> private `vetted.csv`, `candidates.csv` (tier + cautions per event),
  `candidate_stars.csv`, `vetted_flipped.csv`; committed counts `results/candidates_<search>_<date>.md`. Tiers in
  `candidates.py`: known -> eclipsing_binary -> failed_vetting -> candidate_on_known_star -> candidate. It also vets
  the flipped-run events on the flipped light curves (`vet_events(flipped=True)`) = noise AFTER vetting.
  Search 1 at score >= 0.9: 182 real events pass, but so do 1,827 of 3,897 flipped ones (clean stars: 1,590 vs 111),
  so search 1's list is NOT a candidate list (decided; wait for search 2). Model-free check
  (`scripts/16_dip_bump_symmetry.py`, `results/dip_bump_symmetry_2026-12-14.md`): the light curves have 1.4-1.5x more
  upward bumps than dips at box SNR >= 10-15, and "clean" stars were screened for dips only (0 with a dip >= 15,
  1,550 with a bump >= 15 = 26% of the flipped clean events). Old models are still the main cause (13x at equal
  box strength). The noise table has a like-with-like row "clean, no strong bump"; use it for search 2.
  Run 9b (pushed 03:31 UTC) was still in Kaggle's queue at 09:50 local (6.3 h; run 8 waited ~8 h and ran). If it is
  still queued after ~12 h, suspect the notebook slug (see Environment).
- 14 Dec 13:30 (daily task): run 9b COLLECTED (3.9 GPU h): all 15 `cf_inv` models exist (run 8's in
  `results/kaggle/2026-12-13/outputs`, the other 12 in `results/kaggle/2026-12-14/outputs`). All 15 vs the old 15:
  flipped windows passing the 1% threshold 10.7% -> 2.1%, at 0.1% 3.4% -> 0.40%; held-out findable R@1% 0.925 ->
  0.916 (`results/flipped_noise_2026-12-13.md`). SEARCH 2 pushed 14:29 local (job.yaml: search, fold_sha256; dataset
  synced with the 15 cf_inv models). When it is collected: `scripts/10_search_report.py --outputs
  results/kaggle/<date>/outputs/search --date <date> --runs "results/kaggle/2026-12-1[34]/outputs/cf_inv_f*_s*"`,
  the cut = lowest score with <= 0.01 flipped events per light curve (Adir's rule), then
  `scripts/15_candidate_table.py --events .../events.csv --min-score <cut> --date <d> --symmetry
  results/candidates/dip_bump_symmetry_2026-12-14.csv --centroid`.
  Centroid test built: `src/transit_hunter/centroid.py` + `scripts/17_centroid_check.py` (difference image of the
  target pixel file; pixel files from MAST by URL -> `data/processed/tpf/*.npz`, ~6 MB each, 1.5 GB so far). The
  star's position = catalogue position + proper motion through the file's WCS (NOT the brightest pixel: that called
  6% of confirmed-planet transits off target). Thresholds (`CentroidThresholds`): spot >= 5 sigma to be measured;
  off target = > 3 error bars AND > 1 pixel, error-bar floor 0.15 pixel. On known objects
  (`results/centroid_known_2026-12-14.md`): 0 of 220 planet transits off target, only 16% of dips measurable, the 20
  measurable EB dips are all on target (those binaries are the M dwarf itself). In the candidate table:
  `--centroid` tests the events that pass everything else; off_target -> flag `centroid_off_target` ->
  failed_vetting; weak/no_data -> caution `centroid_unmeasured`; on target but a stronger spot elsewhere in the
  stamp -> on_target + caution `centroid_other_source`. Dry run on search 1's 182 passing events (private
  `results/candidates/search_2026-12-09/centroid_dryrun.csv`): 77 measurable, 45 off target (many at the stamp
  edge), 32 on target. Next for vetting: plots of a few off-target cases by eye, TRICERATOPS, odd/even for duos.
- 14 Dec 17:30 (daily task): search 2 still in Kaggle's queue (pushed 14:29 local; watcher from 13:30 attached).
  Vetting sheets built: `src/transit_hunter/vetting_sheet.py` + `scripts/18_vetting_sheets.py --events <csv> --out-dir
  <private dir> [--status off_target]` (one PNG per dip: aperture light curve, star field, difference image, difference
  / noise; uses the pixel files already in data/processed/tpf). Search 1's 45 off-target dips: 17 have their spot within 1 px
  of the stamp edge, median offset 2.8 px; 9 dips (5 stars) are borderline at 1.0-1.4 px; 5 sheets looked at by eye
  (edge star / background change / compact spot just beside the star). Rule unchanged; for search 2, make sheets for every candidate
  AND for off-target dips with offset < 1.5 px, and look at them before the list is final.
- 14 Dec 21:30 (daily task): course notebook part 1, `notebooks/transit_hunter.ipynb`, GENERATED by
  `scripts/19_build_notebook.py` (edit the cell list there, rerun; a test fails if the .ipynb is stale), helpers in
  `src/transit_hunter/demo.py`. Demo scale: 600 M dwarfs of sector 108 downloaded from MAST, box search, TransitUNet
  (detach_locator) + AstroNet trained 8 epochs with `train.run`, demo vs full-scale table. Text cells = DRAFT for
  Adir. Ran end to end at tiny scale on CPU only; still to do: a real GPU run, then parts on search/vetting.
- 15 Dec 09:10 (daily task): SEARCH 2 COLLECTED (26 GPU min; it had stopped on 14 Dec because the notebook only knew the
  folder name cf_f0_s0). `results/search_2026-12-15.md`, outputs `results/kaggle/2026-12-15/outputs/search`, private events
  `results/candidates/search_2026-12-15/`. Clean stars, score >= 0.9: flipped events 3,230 -> 314, completeness unchanged.
  Cut by Adir's rule = 0.96 -> 173 events -> 25 candidates on 23 stars (`results/candidates_search_2026-12-15_2026-12-15.md`).
  Flipped events that pass the checks still outnumber real ones (92 vs 40): the group is NOT a detection.
  New checks: `bursts.py` (many stars dip at once = spacecraft), `exofop.nearby_known` (a known planet on a star within 126":
  two repeating "new planets" were TOI-277.01 and TOI-815.01 next door), `repeats.py` + `scripts/21_repeat_check.py`
  (information only). By-eye notes: `by_eye_2026-12-15.csv` (private; 9 of 23 stars judged: 1 keep, 2 unclear,
  6 reject). NEXT: read the sheets of the other 14 stars (`sheets_candidates/`); make centroid.py look for the spot in the noise-scaled
  image (a varying edge pixel now hides real off-target spots as "weak"); script the Gaia DR3 eclipsing-binary check
  (ESA TAP `gaiadr3.vari_eclipsing_binary` works; VizieR was down); TRICERATOPS only for what survives.
  `scripts/20_search_local.py` = the search on the CPU (~3 h estimated, never run to the end).
  Run 10 (job.yaml, ~4.5 GPU h): ablations of TransitUNet + detach_locator: `unet_detloc_{notrans,norecon}_s0-4`, `_noaug_s0-3`,
  `_ctrl_s0`; compare with unet_detloc_s0-4 (findable R@1% 0.906).
  Notebook part 2 done (search, TOI-672 b, vetting), ran at real demo scale on the CPU; not yet on Colab/Kaggle.
- 15 Dec 12:00 (daily task): centroid test finds the spot in the noise-scaled image (`centroid.find_spot`) and calls a place known to
  worse than 1 pixel "weak". New `source_star.py` + `scripts/22_source_star.py` (runs inside `15_candidate_table.py --centroid`):
  spot -> sky position (WCS from the last 60 kB of the pixel file, cache `data/processed/tpf_wcs`) -> which Gaia DR3 stars fit
  (cache `results/candidates/gaia_neighbours.csv`, incl. Gaia eclipsing binaries and each star's shortest period for the dip's
  duration). Flag `source_other_star` (0 of 315 confirmed-planet dips), cautions `source_ambiguous`, `gaia_eb_possible`.
  ESA TAP: never JOIN in the cone query (minutes); query the cone, then the other tables by source_id (seconds).
  Search 2: 18 candidate dips on 17 stars; after a look by eye AND `scripts/23_other_sectors.py` (full-frame light curves of other
  sectors, QLP or TARS, cache `data/processed/lc_qlp`): 1 keep, 4 unclear, 19 rejected (`by_eye_2026-12-15.csv`, private). Two
  stars that looked perfect (one with two matching dips 28.36 d apart) dim irregularly by 10-60% in other sectors: probably
  dippers (young stars with dust). ALWAYS run script 23 and look at its pictures before believing a candidate.
  NEXT for vetting: the kept star's similar dip in S95 (pixels: TESScut), the 4 unclear ones, a "dipper" check from the other
  sectors' scatter for all candidates, TRICERATOPS only for what survives, VSX when VizieR is back. Then consider a lower
  score cut (one real-looking second dip had score 0.956): needs Adir's rule or a logged decision.
  Run 10 stopped twice before training (old dataset copy; a test that needs results/). `skip_tests` in job.yaml leaves a test out;
  `kaggle_sync_data.py` now runs the packaged tests outside the repo before uploading. Run 10 pushed again 12:30.
- 15 Dec 13:30 (daily task): `scripts/24_cutout_dip.py` = pixel test for a dip in a sector without 2-minute data (TESScut cutout, ~5 min
  per sector, cache `data/processed/tpf_cutout`). The kept star's second dip is on target with the same missing light as the first, but the same test
  at all other times gives 7 more on-target spots in ~375 windows: chance not excluded, still "keep" only. New `dippers.py` +
  `scripts/25_dipper_check.py` (runs inside `15_candidate_table.py --centroid`): flag `dipper_star`, limit 5% fading (0 of 52 planet stars; at
  3% it was 4 of 52). Search 2's automatic list: 14 dips on 13 stars; `candidates.csv` was updated by applying `add_dipper` to the
  existing table, the committed `results/candidates_search_2026-12-15_2026-12-15.md` still shows the counts before it (18 on 17).
  When run 10 arrives: `scripts/26_compare_runs.py --group "detloc=results/kaggle/2026-12-02/outputs/unet_detloc_s*" --group ...`.
  Run 11 (job.yaml, ~3 GPU h, no sync needed): detector and AstroNet, 5 seeds each, both with p_neg_invert 0.25.
- 15 Dec 16:35 (daily task): run 10 COLLECTED (4.1 GPU h), run 11 pushed. Findable R@1% vs the chosen detector (0.906): no transformer 0.886
  (p = 0.010 over seeds, but -3.9 to +0.2 points when the test stars are drawn again; Dice clearly worse, 0.892 vs 0.931; also a third
  fewer parameters), no redraw loss 0.913 (no benefit shown), no flares/spots/time reversal 0.905 (no benefit shown). Detector unchanged.
  New `scripts/27_star_bootstrap.py` (star + seed resampling, seconds per model on CPU): use it next to `26_compare_runs.py`. AstroNet's gap
  holds over stars (-6.6 to -0.7). When run 11 arrives: both scripts + inverted_windows_false_positive_rate. Idea for the next run: a
  wider plain U-Net with ~1.6 M parameters (attention or just size?). The notebook does not show these ablations yet.
- 15 Dec 17:30 (daily task): TRICERATOPS built: `fpp.py` + `scripts/28_triceratops.py` (+ `triceratops_worker.py`), in its own environment
  `.venv_tri/v` of the auto worktree (git-ignored; setup in the script's header). INFORMATION ONLY, never a filter: on one dip of each of 28 confirmed
  planets the median FPP is 0.24, and 7 of 10 giant planets get > 0.5 (`results/triceratops_known_2026-12-15.md`). Kept star: planet on it 22%, on
  its companion 74%, if the dip is real. Automatic counts of search 2 in the committed table now include the dipper check (14 dips, 13 stars).
  Run 12 (job.yaml, ~1.8 GPU h, no sync): `unet_detloc_notrans_wide_s0-4`, plain U-Net of the full model's size; goes out after run 11 is
  collected. Compare with detloc (0.906) and notrans (0.886), scripts 26 + 27. Notebook shows run 10's ablations (`demo.ABLATIONS`).
  `docs/AI_APPENDIX_DRAFT.md` = draft for Adir to rewrite. Still open in vetting: the measured chance of a matching second dip; VSX.
- 15 Dec 19:45 (daily task): run 11 COLLECTED (3.0 GPU h), run 12 pushed (running since 19:47). Both trained with flipped noise: findable R@1% detector 0.897,
  AstroNet 0.851 (+2.5 to +7.1 points over stars). Flipped windows that pass: detector 11.2% -> 2.1%, AstroNet 8.8% -> 2.9%: that gain is the DATA, not
  the architecture. Price: flare false alarms 0.88% -> 1.32%. New `scripts/29_flipped_windows_groups.py`. Not yet in the notebook.
- 15 Dec 21:15 (daily task): run 12 COLLECTED (1.5 GPU h). Plain U-Net of the full model's size: findable R@1% 0.888, Dice 0.891, same as the small one (0.886,
  0.892), full model 0.906 / 0.931: the transformer's gain is not size. Over stars still -3.8 to +0.5 points, so "probably" for detection, "clearly" for
  locating. job.yaml still holds run 12: NOTHING new is queued. Runs 11 and 12 are not yet in the notebook (`demo.ABLATIONS`).
- 15 Dec 21:30 (daily task): notebook shows runs 11 and 12 (`demo.ABLATIONS`, `demo.EQUAL_TERMS`). New Kaggle `job: notebook` (job.yaml: `repo`, optional `replace`)
  runs the PUBLIC MASTER's notebook in an empty folder, so merge before pushing it; output `outputs/notebook/executed.ipynb`. Run 13: all cells ran, 8 min. Run 14:
  40 epochs x 8,000 windows, 7 min, findable R@1% AstroNet 0.50, ours 0.64, box 0.14; now the notebook's setting. Run 15b (public version, same seed):
  all cells ran, ours 0.64, but AstroNet 0.07: at demo scale it is luck whether AstroNet leaves the 0.693 plateau. Run 16 (job.yaml) tries lr 1e-3
  vs 3e-4, 4 seeds each (metrics_Astro_lr*_s*.json): if 3e-4 learns more often, use it for AstroNet in `19_build_notebook.py` and fix the two text cells. Not yet tried on Colab. `second_dip.py` + `scripts/30_second_dip_chance.py`: noise alone gives a star a matching second dip in 17-42% of
  cases (`results/second_dip_chance_2026-12-15.md`), so the kept star's second dip is NOT evidence. Open in vetting: VSX; a pixel test on the control
  matches. Job fingerprints ignore line ends now.
- 16 Dec 01:30 (daily task): run 16 COLLECTED: a lower learning rate does not help AstroNet (1 of 4 learned with either). Cause: with PyTorch's standard
  starting weights the signal shrinks to ~1e-5 through the untrained network. New switches `model_kw: {init: he}` / `{norm: true}` (off by default, old
  checkpoints still load); CPU trial `scripts/31_astronet_start.py`: both cures start every time. The notebook uses He weights.
  RUN 17 (running since 02:32 local; pushed after a data sync): `astronet_{he,norm}_inv_s0-4` at full scale. When collected: scripts 26 + 27 against
  `astronet_inv_s0-4` (findable R@1% 0.851) and `unet_detloc_inv_s0-4` (0.897); the BEST AstroNet becomes the report's baseline (update
  `demo.FULL_SCALE` / `EQUAL_TERMS` and the notebook text). RUN 18 (already in job.yaml) = the public notebook with 4 He seeds, goes out after it.
  Vetting: VSX check (`vsx.py`, `scripts/32_vsx_check.py`, inside `15_candidate_table.py`; Harvard's VizieR mirror works): only an eclipsing type on our own star
  rejects; 0 of 52 planet stars, 5 of 27 EBs; search 2's list unchanged (14 dips, 13 stars).
  EXPECTED YIELD (`yields.py`, `scripts/33_expected_yield.py`, `results/expected_yield_2026-12-16.md`): search 2 should find ~3.9 planets (<= 4 R_earth) with one
  or two transits at the 0.96 cut, 2 of the found ones are already known; at 0.9: 5.8 expected, 5 known. So don't lower the cut; more light curves help.
  SECTOR 109 (new at MAST; S110 not yet): `scripts/34_new_sector.py --sector N` puts a sector in `data/catalogs_sNNN` + `data/processed/lc_sNNN` (the main list
  and folds never change); searched on the CPU (`20_search_local.py --lc-dir --catalog-dir`, 5 min; models in `data/processed/models_cf_inv`), then
  `10_search_report.py --rules 0.5 45 --lc-dir --catalog-dir --md --private`, `15_candidate_table.py --lc-dir --targets`: 0 new candidates of 404 stars.
  SECTORS 89-98: download started 16 Dec ~02:20, one sector after the other (`results/daily/older_sectors_2026-12-16_0335.log`; S97 and S98 complete); it may stop when the run ends.
  Run `--sector N` again for each until `data/catalogs_sNNN/complete.txt` exists, then
  `34_new_sector.py --merge 98 ... 89 --name older`, search on the CPU (~3-4 h, background), report and vet as for S109 with the cut 0.96.
  The dipper check and script 23 look for the 2-minute data only in the main folder; harmless, they also use the full-frame light curves.
- 16 Dec 05:30 (daily task): run 17 COLLECTED (3.1 GPU h, `results/kaggle/2026-12-16/outputs/`). AstroNet with flipped noise, findable R@1% test / validation: standard
  0.851 / 0.873, He 0.854 / 0.872, batch norm 0.862 / 0.866 (not distinguishable). The report's baseline = batch norm (best test score, hardest on us): the detector (0.897) leads by
  3.6 points (1.4 to 5.7 over stars), NOT 4.6. Correction: no advantage in flipped noise (2.1% vs 1.9-2.1%) or flares. The lead sits at SNR 6-8 (62% vs 45%).
  Notebook: `demo.EQUAL_TERMS` (3 AstroNets), `demo.RECOVERY_BY_SNR` + figure, draft sections 11 (challenges) and 12 (future work). RUN 18 = that public notebook, 4 He seeds: COLLECTED
  (all cells ran, AstroNet learned 4 of 4). job.yaml still holds run 18: nothing new is queued.
  GPU: about 24.2 of 25 h used; new week Sat 19 Dec 00:00 UTC.
  SECTORS 89-98: all downloaded and merged (`data/catalogs_older`, `data/processed/lc_older`: 14,811 light curves, 9,125 stars). CPU search started 05:40 (~4 h, log
  `results/daily/search_older_2026-12-16.log`, out `results/kaggle/2026-12-16/local_search_older`). If `summary_local.json` is missing and no python is running it, start the same
  command again (finished variants are kept): `20_search_local.py --models data/processed/models_cf_inv --catalog-dir data/catalogs_older --lc-dir data/processed/lc_older
  --fold-sha256 9df0...11e9b --out <out>`. Then `10_search_report.py --outputs <out> --rules 0.5 45 --lc-dir --catalog-dir --md results/search_<d>_older.md --private
  results/candidates/search_<d>_older`, `15_candidate_table.py --events ... --min-score 0.96 --lc-dir --targets data/catalogs_older/mdwarf_targets.csv --centroid`,
  `33_expected_yield.py` (new: `--lc-dir --targets --md`), and `35_weak_pairs.py` with BOTH searches (two `--search`).
  Pairs of matching weaker dips (`pairs.py`, `scripts/35_weak_pairs.py`, `results/weak_pairs_2026-12-16.md`): not useful on search 2 (4 real stars vs 14 flipped).
  Scripts 23 and 25 now read 2-minute data of every sector we have (`download.star_light_curves`); the 5 open candidate stars have none in 89-98.
- 16 Dec 09:30 (daily task): BACKGROUND JUMPS (asteroids): `background.py` + `scripts/36_background_check.py` (inside `15_candidate_table.py --centroid`), flag `background_jump` =
  at least half of the dip is also missing in the empty pixels around the star. 0 of 1,191 confirmed-planet dips, 22 of 35 in S89-98, 7 of 40 in search 2; the stars lie near the ecliptic
  (`scripts/37_background_ecliptic.py`, `results/background_ecliptic_2026-12-16.md`). Flipped light curves CANNOT show this noise. Search 2 now: 11 dips on 10 stars; the open stars (1 keep, 4 unclear) unchanged.
  SECTORS 89-98 VETTED: cut 0.97 by Adir's 0.01 rule (0.96 gives 0.014 flipped events per light curve), 153 dips -> 8 pass -> by eye 7 reject, 1 unclear, 0 keep
  (private `results/candidates/search_2026-12-16_older/`, `by_eye_2026-12-16.csv`; counts `results/candidates_search_2026-12-16_older_2026-12-16.md`). One of the 8 is a listed single-transit CTOI that is
  really an eclipsing binary (P = 138.2 d): Adir decides about telling ExoFOP. Weak pairs on both searches: dropped.
  S89-98 REPORT DONE (16 Dec ~11:30, `results/search_2026-12-16_older.md`, `results/expected_yield_2026-12-16_older.md`; event list identical to the vetted one): flipped events at 0.97 = 133 in
  14,811 light curves (0.009); injected planets with SNR 7-10 become events in 89-90% (any score >= 0.1). Expected planets with 1-2 transits at 0.97: 6.6 (5.8-7.5); 3 already known ones are found. Cut
  kept at 0.97: at 0.9 there are 565 real against 551 flipped events. Nothing is left to do for S89-98. Both searches together: ~10.5 expected (2,287 shared stars counted twice), 5 known + 1 good + 5 unclear.
  `docs/VIDEO_SCRIPT_DRAFT.md` = draft for Adir. Always look at a star in ALL its sectors (2-minute data of both searches + full-frame) before believing a dip.
- 16 Dec 13:30 (daily task): REAL KNOWN SINGLE TRANSITS: `known_transits.py` + `scripts/38_known_single_transits.py` (`--download` first; data in `data/processed/known_transits`, TOI table of 16 Dec),
  `results/known_single_transits_2026-12-16.md`. 272 clear transits of TOIs with one transit or P >= 27 d, mostly Sun-like stars. Up to 9.2 h: TransitUNet 79.5%, AstroNet batch norm 83.3%, box 36.4%
  (threshold = 1% of flipped windows): NO measurable lead over AstroNet (-11 to +6 points); longer than 9.2 h: 17% / 28% / 45%. The 3.6-point lead holds only for injected transits on M dwarfs: say both.
  The "empty" windows of these stars are contaminated by unlisted dips (private note `results/candidates/known_toi_notes_2026-12-16.md`).
  RUN 19 (in job.yaml; the budget lets it out Sat 19 Dec, ~3.2 GPU h; dataset synced 16 Dec ~14:45): new switch `p_wide_rho` 0.3 (longer training transits), `unet_detloc_wide_s0-4` + `astronet_norm_wide_s0-4`.
  When collected: script 38 with `--detector`/`--astronet` on the new runs and `--md` to a new file, scripts 26 + 27 against `unet_detloc_inv` (0.897) and `astronet_norm_inv` (0.862); rule in job.yaml. Note that the
  M dwarf thresholds in script 38 come from `--mdwarf-scores` (old models): pass a cache of the new models with the same group names, or ignore that table.
- 16 Dec 17:30 (daily task): SECOND, COARSER LOOK for long transits: `two_scales.py` + `scripts/39_two_scales.py` (CPU, ~12 min, scores cached in `data/processed/known_transits/two_scales_*.npz`),
  `results/two_scales_2026-12-16.md`. Points averaged in pairs (20 min, 14-day window), same trained networks, half the false-alarm budget per look. Real transits > 9.2 h: 17% -> 50% (+16 to +49 points),
  but M dwarfs lose 2.9 points: by the rule fixed beforehand NOT used for the M dwarf search; useful for bigger stars. Compare run 19 with it. TransitUNet + AstroNet together: no gain.
  DRAFT DECK of the final video: `presentation/video_DRAFT.html`, GENERATED by `presentation/make_video_deck.py` (15 slides; notes = paragraphs of `docs/VIDEO_SCRIPT_DRAFT.md`; rerun it after editing either, a
  test fails if it is stale; the paragraph numbers in `script_notes` depend on the script's paragraph order). README rewritten (results, layout, steps). Nothing new for the GPU: run 19 goes out Sat 19 Dec.
- 16 Dec 21:30 (daily task): ENSEMBLE + CALIBRATION of the final networks: `calibration.py` + `scripts/40_calibration.py` (scores cached in `data/processed/calibration_scores.npz`, ~5 min on the CPU),
  `results/calibration_2026-12-16.md` (its "Reading" part is written by hand: rerunning the script with the same --md deletes it). Five TransitUNets together = one (0.0 points), five AstroNets +1.4: lead 2.2 points
  (0.2 to 4.6) between groups of five; the headline stays 3.6 (one against one), always name both. Probabilities nearly honest (ECE 0.024, luck <= 0.021). Score 0.96 is NOT 96% planet: at the real rate (~0.6% of windows)
  ~13%, and noise alone explains the number of events >= 0.96 on clean stars. Sector 110 is not at MAST yet (checked 16 Dec).
  ExoFOP and the eclipsing binary of S89-98: Adir decided to report it himself around Feb 2027; remind him early February, send nothing.
- 17 Dec 01:30 (daily task): CONTEXT TEST: `context_use.py` + `scripts/41_context_use.py` (~45 min on the CPU the first time, scores cached in `data/processed/context_use.npz`),
  `results/context_use_2026-12-17.md` (its "Reading" part is written by hand: rerunning with the same --md deletes it). Far light curve (> 12 h from the dip) in random order against only reversed (control):
  TransitUNet loses 10.3 points more (3.8 to 19.2; final training 23.2), the same size without transformer -0.3, AstroNet +2.2: only the transformer network uses the order of the far light curve. Never
  quote the raw losses (16-36 points): most of that is the cut itself. 51 of 501 findable dips missed, 48 of them by AstroNet too: bad luck (noise left 80% of the depth; more missing points). Our 2-day
  detrend removes only 4% of a dip (8% of the missed ones), 3-4 days would give back 1-4 points: not worth retraining. Sector 110 still not at MAST (17 Dec). GPU: run 19 goes out Sat 19 Dec.
- 17 Dec 05:30 (daily task): PHYSICS HEAD CHECKED ON REAL TRANSITS: `physics_check.py` + `scripts/42_physics_head_check.py` (cache `data/processed/physics_check.npz`), `results/physics_head_2026-12-17.md`. Duration (6.9%
  artificial, 9.8% real) and mid-time (6-7 min) are right; its DEPTH / Rp/Rs IS USELESS (real dips 5.5x too deep): the input is divided by the noise and the head never sees the noise. Never use the column `rp` of old search
  outputs (nothing does: vetting sizes come from the trapezoid fit). A simple box + trapezoid fit is as good on real transits (duration 7.2%). Cure: `model_kw: {depth_in_noise: true}` (off by default;
  `model(x, sigma)`, rp = NaN without sigma); with only the head trained again (`scripts/43_physics_head_repair.py`, `results/physics_head_repair_2026-12-17.md`): depth error 46% -> 10.5%, real 14.5%. Both "Reading" parts are
  written by hand. RUN 20 (full training with the cure, with and without redraw loss, 5 seeds each, ~3 GPU h) is prepared as a comment in job.yaml with its rule: write it in when run 19 is running or collected.
- 17 Dec 09:30 (daily task): PERIOD FROM ONE DIP: `single_period.py` + `scripts/44_period_from_one_dip.py`, `results/period_from_one_dip_2026-12-17.md`. First test against the listed periods failed (45% in the 68% range)
  because the catalogue lists "the gap between two sightings" as the period for 11 of 69 planets (2-58x too long); second test with published periods (64 planets, added AFTER the first result, the report says so):
  68% range holds 73%, 95% range 95%, period error a factor 1.25 (constant guess 1.53), Rp/Rs 6.8%. Private fact sheets per open star (`45_candidate_facts.py`, `results/candidates/facts/`). Sectors 79-88 added,
  reported apart from the main sample 99-108. The diary moved out of CLAUDE.md into this file (word for word).
- 17 Dec 13:30 (daily task): `docs/MODEL_EXPLAINED.md` (the network step by step, seven questions; transformer attention to light > 12 h from the dip: 86% first layer, 61% last, 75-80% in empty windows).
  Sectors 85-88 searched on the CPU (6,972 light curves, `results/search_2026-12-17_s85_88.md`): 118 dips above the 0.93 cut on 82 stars, 8 pass all automatic checks, by eye 0 good / 2 unclear / 6 rejected.
  A clean-looking 5% dip was stray light after a data gap: new caution `uneven_sky` (`background.py`; flags 1 of 1,234 dips of confirmed planets), a warning, not a rejection. The CPU search can stop and resume.
- 17 Dec 17:30 (daily task): FULL CHAIN: injected planets through every automatic check incl. pixels (`47_full_chain_injection.py`, `results/full_chain_2026-12-17.md`): pass 80% (SNR < 7), 89% (7-10), 91-92% (> 10).
  So the checks are not why we find too few. 28% of the dips are too weak to place in the pixels: "no clear spot" alone must not reject a weak dip. `48_blind_look.py` written, not run.
  18:50: ADIR PAUSED HEAVY WORK ON THE PC (PAUSE block in CLAUDE.md). The search of sectors 79-84 stopped two thirds done ("injected" from 300 of 6,452).
- 17 Dec 21:30 (daily task): KNOWN-PLANET YIELD (`49_known_planet_yield.py`, `results/known_planet_yield_2026-12-17.md`): 1-2 transits: 8.4 expected (5-12), 7 found (the rule written beforehand holds);
  3+ transits: 20.2 expected, 10 found, because no dip of 1-1.5 h was found (0 of 119): the yield now counts dips < 1.5 h as not findable (limit chosen after seeing the numbers). New estimate with all checks:
  16.0 planets with 1-2 transits; found 7 known + 1 good new: so few by chance 2-3.5%. Open: is the look by eye too strict (blind test, script 48)?
- 18 Dec (daily task, pause): text only. Video script draft part 7, AI appendix draft (choices and five corrected AI mistakes since 15 Dec), notebook sections 11-12 and README brought to the 17 Dec yield numbers.
  Branch `auto/2026-12-18` (PR 44) based on the unmerged `auto/2026-12-17` (PR 43).
- 19 Dec (daily task, pause): RUN 19 pushed at the GPU-week reset (00:01 UTC), collected 03:00 (2.99 GPU h): longer training transits (`p_wide_rho` 0.3) cost the detector 1.04 points (0.897 -> 0.887) and AstroNet 2.0
  (0.862 -> 0.842) on M dwarfs: by the rule (at most 1 point) the NORMAL training stays (`results/wide_transits_2026-12-19.md`). RUN 20 pushed 05:41, collected 06:22 UTC (2.76 GPU h): `depth_in_noise`
  recall 0.897 (same), Rp/Rs error 28.2% -> 6.4% (all 10 models, p = 1e-8), b 0.165 -> 0.178, duration and t0 unchanged; redraw loss not useful by its rule (t0 only 0.4 min better)
  (`results/physics_head_run20_2026-12-19.md`). `depth_in_noise` recommended; searches not repeated. Runs 19-20 written into README, MODEL_EXPLAINED, the drafts and the notebook. Week: 5.7 of 25 GPU h.
  Still to run when the PC is free: full tests and merge of PRs 43-45, script 38 on run 19, scripts 27 + 42 on run 20, search of sectors 79-84, `48_blind_look.py --make`.
- 21 Dec (daily task): PERIOD AND SIZE FIT over all sectors (`period_fit.py`, scripts 50-51, `results/period_fit_check_2026-12-21.md`: size within 10% for 22 of 24 confirmed planets). The periodic keep of 79-84: real 10.7 d
  signal, but grazing and at least ~15 Earth radii: downgraded, probably a small star or brown dwarf. Course notebook on `depth_in_noise`; run 21 (0.19 GPU h): all cells run in 6 minutes; size error 25% at that scale
  (old head 19%, 44 dips): the repair shows only with the full training. Week: 5.9 of 25 GPU h.
- 21 Dec 13:30 (daily task): star-noise test of the unclear dips (`variability.py`, script 52, `results/star_noise_2026-12-21.md`): AUC 0.55, no verdict changed. Expected yield with sectors 79-84: 19.1 planets, 8 found
  (chance 0.4-0.9%). README, notebook text, video draft and PLAN updated. No GPU job.
- 21 Dec 17:30 (daily task): final figures (`scripts/53_report_figures.py`, data `results/figures_data.json`, pictures `docs/img/results/`), in README and notebook; stale planet slide (~4 -> 19 expected) and physics-head slide
  (15% -> 12%) of the video draft corrected. Run 22 (notebook with the pictures): 17 of 17 cells ran, 9 minutes; AstroNet 57% (66% in run 21) at that small scale: luck.
- 21 Dec 21:30 (daily task): 1,084 community entries of ExoFOP give the transit length in days under "hrs" (`exofop.durations_in_days`, script 54, `results/exofop_units_2026-12-21.md`). All searches matched again: one unclear dip of
  79-84 is a listed CTOI (17.8 d); unclear dips 9 -> 8. No GPU job; sector 110 not out yet.
- 23 Dec 13:30 (daily task): sectors 25-27 searched (`results/sectors_25_30_2026-12-23.md`): 1 good dip that repeats every ~18 days, 4 unclear. Period-fit bug fixed (trial periods too coarse). The expected numbers fail the known-planet check
  (14.8 expected, 9 found). No GPU job.

## Moved word for word from CLAUDE.md on 24 Dec 2026 (runs of 19 Dec - 23 Dec 05:30; their totals are superseded)
- 19 Dec 00:01 UTC: run 19 (wide transits) pushed to Kaggle as soon as the GPU week reset; collected 03:00 UTC. By its fixed rule the NORMAL training stays (detector -1.04 points on M dwarfs, AstroNet -2.0;
  `results/wide_transits_2026-12-19.md`). Still to run when the PC is free: script 38 with `unet_detloc_wide_s*` / `astronet_norm_wide_s*` (results/kaggle/2026-12-19/outputs) on the real transits, as information.
- 19 Dec 05:41: run 20 (repaired physics head, 10 models, ~3 GPU h) collected 06:22 UTC (2.76 GPU h). PASSES its rule: recall 0.897 = 0.897, Rp/Rs error 28.2% -> 6.4%
  (`results/physics_head_run20_2026-12-19.md`). Redraw loss not useful by its rule (only t0 0.4 min better). Searches not repeated. No GPU job queued after it
  (nothing useful is ready without a data sync, avoided during the pause). Still to run when the PC is free: scripts 27 and 42 with `unet_detloc_noise_s*`.

- 20 Dec 17:30 run: pause block removed, full test suite 359 passed on `auto/2026-12-20` (after rebuilding `presentation/video_DRAFT.html`), PRs 43-46 merged.
  The search of sectors 79-84 was restarted (same command; "injected" goes on from the saved parts): `20_search_local.py --models data/processed/models_cf_inv
  --catalog-dir data/catalogs_s79_84 --lc-dir data/processed/lc_s79_84 --out results/kaggle/2026-12-17/local_search_s79_84`. Then its report and cut, as for 85-88.
- Done in the same run: script 38 with run 19's wide models (long real transits 17% -> 61%; run 19 decision stands, `results/known_single_transits_wide_2026-12-20.md`;
  script 38 overwrites `data/processed/known_transits/scores.npz`: final detectors' scores restored from `run17_backup/`), script 42 `--models` on run 20 (real depth error 445% -> 12.0%,
  `results/physics_head_noise_2026-12-20.md`), blind look judged by a fresh agent (planets 9 keep / 11 unclear / 0 reject, noise 4 / 6 / 10, `results/blind_look_2026-12-20.md`).
- 20 Dec 21:30 run: 79-84 search DONE (6,452 light curves). Cut 0.97 by Adir's rule (0.96 gives 0.0107 flipped events per light curve); 126 dips on 58 stars, 6 pass all checks;
  by eye 1 keep (a dip that repeats every ~10.7 d over 2 years: periodic, outside the single-transit niche), 2 unclear (stars with a listed object), 3 rejected; private
  `results/candidates/search_2026-12-20_s79_84/` (by_eye_2026-12-20.csv). Expected yield at 0.97 only 3.1 planets with 1-2 transits (6.5 at 0.9): noisier sectors, cut costs more.
  Script 27 on runs 19-20: depth_in_noise -0.1 point (95% -1.3 to +1.3) over stars; wide -1.0 (-2.6 to +0.5). Decisions stand.
- 21 Dec 09:30 run: PERIOD FIT (`period_fit.py`, `50_period_fit.py --star R M`; tested on 24 confirmed planets, script 51, `results/period_fit_check_2026-12-21.md`: size within 10% for 22). The periodic keep of 79-84 is
  a real 10.7 d signal but grazing and at least ~15 Earth radii: downgraded to "probably a small star or brown dwarf" (private note in `results/candidates/period_fit/`). So 79-84 has 0 keeps.
  The course notebook now trains with `depth_in_noise` (sections 5-7; `plot_steps` did not hand over the noise level: fixed); run 21 = that notebook on a Kaggle GPU: every cell ran (6 min); at that scale the size error is no better than the old head's (25% vs 19%, 44 dips), and the notebook says so.
- 21 Dec 13:30 run: STAR-NOISE TEST (`variability.py`, script 52, `results/star_noise_2026-12-21.md`): a noise model of each star does NOT separate planets from noise that passed the checks (AUC 0.55 at equal
  strength, 257 + 257 dips). No verdict changed; don't try more light-curve-only tests on the unclear dips, they need new data or pixels. Expected yield with 79-84: 19.1 planets with 1-2 transits, found 7 known + 1 good
  (chance 0.4-0.9%). README, notebook text, video draft, PLAN updated. Full tests fastest as 5 parallel pytest processes over the test files (~1 min).
- 21 Dec 17:30 run: FINAL FIGURES: `53_report_figures.py` draws five pictures (`docs/img/results/`) from `results/figures_data.json`; `--collect` rebuilds that file from the raw runs (only on Adir's PC). After a new search or
  yield table: add it to `YIELDS` there, run `--collect`, then `presentation/make_video_deck.py` (its planet slide reads the same file) and `19_build_notebook.py`. Run 22 = the notebook with these pictures: every cell ran (21 Dec, 0.2 GPU h).
- 21 Dec 21:30 run: UNIT MISTAKE IN EXOFOP'S CTOI TABLE: 1,084 community entries (almost all user "montalto", also "cloutier") list the transit length in DAYS under "hrs"; `exofop.durations_in_days` repairs it, `54_recheck_exofop.py`
  matched all six searches again (`results/exofop_units_2026-12-21.md`): one unclear dip of 79-84 is a listed CTOI (P 17.8 d, confirmed by `50_period_fit.py`). Unclear dips now 8 (4 in 99-108, 4 in 79-98). The other one of 79-84 sits on a
  star with a single-transit TOI; whether both dips are one planet stays open (depths 2 sigma apart; periods of 167 d and more have no data at the other times). Sector 110 is not out yet (21 Dec).
- 22 Dec 09:30 run: PRIVACY CHECK `55_public_check.py` (`--history` for all commits): fails when a public file singles out a star that was judged by eye; `tests/test_public_check.py` runs it in every full test run.
  History is clean; five untracked logs in `results/daily/` named private stars, so `results/daily/*.log` is now git-ignored. SHORT DIPS (`results/short_dips_2026-12-22.md`): retraining for dips < 1.5 h would add at most ~1 planet
  with 1-2 transits (19.1 -> 20.0): not done, don't propose it again. A fresh clone set up as the README says passes all tests. Sector 110 is still not out (22 Dec).
- 22 Dec 13:30 run (the PC slept 15:06-19:04, finished ~20:20): SECTORS 73-78 SEARCHED in two halves (`results/sectors_73_78_2026-12-22.md`; private `results/candidates/search_2026-12-22_s76_78/`, `_s73_75/`): cuts 0.91 / 0.96, 0 keep, 1 unclear,
  2 rejected (many stars had weak events at that moment). TOTAL NOW: 20.7 planets with 1-2 transits expected, 10 found = 9 known + 1 keep (chance 0.7-1.6%); the 9 are 8 different planets (TOI-198.01 was found in two searches). Unclear dips 9 (4 in 99-108,
  5 in 73-98). These numbers replace "19.1 / 7 known / 0.4-0.9%" below. (73-78 have few, faint M dwarfs; sectors 1-60 do not, see the next entry.) FASTER SEARCH: `20_search_local.py --variant real|inverted|injected --threads 5` as three
  processes, then once without `--variant` (~20 min for 2,200 light curves). README, notebook, figures, video draft updated; notebook text changed only, so it was not run again on Kaggle.
- 22 Dec 21:30 run: SECTOR RANKING from star lists alone (`56_sector_ranking.py`, `results/sector_ranking_2026-12-22.md`): sectors 1-60 are rich (~119 planets with 1-2 transits expected in 1-72; factor 2 uncertain per block), 70-78 the poor exception.
  NEXT: SEARCH 25-30 (rules fixed in AUTO_DECISIONS, 22 Dec 21:30). Download started: run `34_new_sector.py --sector N` for N = 30 29 28 27 26 25 until each has `data/catalogs_s0NN/complete.txt`; then `--merge 28 29 30 --name s28_30` and
  `--merge 25 26 27 --name s25_27`, search with `--variant` x 3, then as for 73-78. Then add the yields to script 53. Most finds there will be known objects.
- 23 Dec 01:30 run: ONE COMMAND PER BLOCK, `57_sector_block.py --sectors 28 29 30 --name s28_30 --date 2026-12-23 [--wait]`: merge, search (3 processes), report, cut by Adir's rule, vetting, yield; finished steps are skipped, so the same
  command WITH THE SAME DATE continues after a stop. The cut it computes equals the one used in all six earlier searches. It was left running in the background for s28_30, then s25_27 (logs `results/daily/block_*_main.log`), waiting for the downloads
  (~640 light curves/h per process, two at a time: about 10 h for all). `download_retry.log` = helper that fetches the few failed files. If these processes are gone: finish the downloads (`34_new_sector.py --sector N`, 25-30), then start the two
  commands again. What stays by hand: the look by eye, the result page, YIELDS in script 53.
- 23 Dec 05:30 run: script 57 now also draws the pictures for the look by eye (sheets + other sectors, private `sheets_candidates/`, `other_sectors/`). The s28_30 process started before this change: when it has finished, start its command
  once more (it only adds the pictures); s25_27 gets them by itself. Script 53 now prints the chance of finding so few planets (Poisson, 14% log-normal error of the frequencies; gives the published 0.7% / 1.6%): use it for the new total.
  Sector 27 is partly fetched early by a helper (`download_s27_early.log`) that stops when the older loop reaches 27.

## Moved from CLAUDE.md on 26 Dec 2026 (word for word): runs of 23 Dec 09:30 - 24 Dec 13:30
- 23 Dec 09:30 run: SECTORS 28-30 SEARCHED (6,512 light curves, cut 0.97, 32 dips, 0 pass all checks, so nothing to look at; page `results/sectors_25_30_2026-12-23.md`, its 25-27 column is empty). Totals so far: 25.9 expected, 10 found (0.03% / 0.2%).
  README, figures, notebook and video still show the totals of 22 Dec (20.7): update them ONCE, when 25-27 is in (add BOTH blocks to `YIELDS`, then script 53 `--collect`, `make_video_deck.py`, `19_build_notebook.py`). REAL vs ARTIFICIAL transits
  (`58_real_vs_injected.py`): average rank of real ones 0.43 (0.34-0.51), no proven difference; for 1-2 transits 22% above the cut against 33% of equal artificial ones, so the expected numbers may be up to a third too high. Always say this next to the
  shortage. Script 49 rerun with all searches (12.4 known expected, 9 found, passes); add new blocks to its `SEARCHES`. TOI-785.01 has a wrong length (30 h) in the catalogue.
- 23 Dec 13:30 run: SECTORS 25-27 SEARCHED (7,415 light curves, cut 0.92, 19 dips pass the checks; by eye 1 keep, 4 unclear, 14 rejected; private `results/candidates/search_2026-12-23_s25_27/`). The keep is PERIODIC (~18 d, five dips over six years, not on
  ExoFOP 23 Dec; private `results/candidates/period_fit/note_2026-12-23.md`). TOTALS NOW: 37.4 planets with 1-2 transits expected, 11 found = 9 known + 2 keeps; unclear dips 13. These replace all older totals; README, notebook text, figures, video draft are updated.
  OUR ESTIMATE FAILS ITS CHECK: known planets with 1-2 transits 14.8 expected, 9 found (10-20); sectors 25-30 alone 5.4 and 0. Never say again that the estimate holds on known planets or that the shortage is a fact about the stars. BUG fixed in
  `period_fit.frequency_periods` (trial periods too coarse; only scripts 50/51 used it, `repeats.py` is right); script 50 has `--mask START END` and `--edge-d`.
  NEXT (after the 17:30 run below): the new keep: papers (not on ExoFOP nor in NASA's ps table, 23 Dec; whole tables only, never send its number), finer size fit (grid starts at Rp/Rs 0.05), TRICERATOPS.
- 23 Dec 17:30 run: CAUSE FOUND why known planets are missed (`results/second_dip_2026-12-23.md`, scripts 59 + 60, each run as 4 `--part i/4` processes, then once without): the networks were trained with at most ONE transit per 7-day window; a second equal dip
  1-3 days away lowers the share above the cut from 61% to 39% (paired, -28 to -17 points). Not the cause: brightness, slow noise, wrong catalogue depths. Known planets with 1-2 transits: no other known transit within 7 d 8.4 expected, 9 found; with one 6.4 and 0 (split made
  afterwards). So the estimate holds for LONE planets (this replaces "never say that it holds"); 37.4 is too high by an unknown amount, and this effect alone does not close the gap to 11.
  DONE 21:30 (next entry): search the 1,314 light curves of known planet hosts again with their catalogued transits taken out (`take_out` in script 60, `catalogued_transits` in 59; ~15 min in 4 processes). Rules fixed in AUTO_DECISIONS (23 Dec 17:30).
- 23 Dec 21:30 run: KNOWN HOSTS SEARCHED AGAIN without their known dips (`61_known_hosts_again.py`, `results/known_hosts_again_2026-12-23.md`): 1,255 light curves, 4 new dips, 0 left. Totals unchanged (37.4 expected, 11 found, 13 unclear). Don't propose it again; no
  retraining with two transits per window for now. Catalogue periods drift: for ~1 in 10 known planets the predicted time is off by half a transit or more (the check of the estimate is not affected). Script 15 has `--pool` (all events of the search, for the
  many-stars test), script 28 `--period` and finds light curves of every block. The 18-day keep: FPP 6%, NFPP 1.5% (likely, NOT validated), 2.1-2.3 Earth radii (private note). NEXT: its literature check (whole tables only, never send its number),
  then the course deliverables: read notebook, video draft and README once from start to end for consistency.
- 24 Dec 09:20 run (the 05:30 one, started late): LITERATURE CHECK (`62_literature_check.py --fetch` / `--date`, `results/literature_2026-12-24.md`): all 134 SPOC TCE files (`data/raw/tce_tables`) and 12 papers (`data/raw/papers`), compared on this PC.
  One unclear dip of 79-84 is SOLVED (a listed object, P 65.46 d; `KNOWN_LATER` in script 53). TOTALS NOW: 37.4 expected, 12 found = 10 known (9 different) + 2 keeps; unclear 12 (4 in 99-108, 4 in 79-98, 4 in 25-27). These replace "11 found / 13 unclear".
  The 18-day keep: no paper names it; SPOC found its first dip with a wrong period (private note; paired with the sector's end). Stays keep. RUN SCRIPT 62 for every new keep or unclear dip. Open: the full tables of T16 (arXiv:2604.18579), RAVEN (2603.22597), ExoMiner++ are not
  in the arXiv files; VizieR (Strasbourg) was down. Video draft: 1,700 words (its header had said 1,350), part 7 shortened. NEXT: those tables if they are public as whole files; then the notebook text read once more by a fresh eye.
- 24 Dec 09:30 run: LONG TABLES DONE (Zenodo files `data/raw/papers/zenodo*`, script 62 reads them; T16 by position): no new hit, totals unchanged. Never write an exact period of a private dip in a public file (script 55 now checks). Searched in all: 64,211 light curves.
  RUN 23 (`unet_detloc_noise_two_s0-4` = run 20's detector + `p_second_transit: 0.3`, two transits in one training window; outputs `results/kaggle/2026-12-24/outputs`): WORKS, NOT FREE. With an equal neighbour 0.23 -> 0.67 found, alone 0.65 both;
  findable R@1% 0.878 against 0.897 (limit 0.887; star bootstrap -0.045 to +0.003). Not adopted; run 24 replaced it (`results/two_transit_training_2026-12-24.md`). Told in notebook section 11, README, video draft.
  RUN 24 (`unet_detloc_noise_two10_s0-4`, `p_second_transit: 0.1`, same outputs folder): WORKS AND FREE by the rule, narrowly. Neighbour 0.23 -> 0.58, alone 0.66, findable R@1% 0.888 (0.870-0.906; bootstrap -0.027 to +0.008). RECOMMENDED TRAINING NOW = run 24's settings
  (code default still 0; the 15 search networks are older; no search repeated). Page `results/two_transit_training_2026-12-24-dose10.md`. Say "no clear loss", never "no loss". No more doses. NEXT GPU run: nothing planned; job.yaml still holds run 24 (its "finished" note goes in with the next run).
- 24 Dec 13:30 run: REAL NEIGHBOURS (`64_real_neighbours.py`, `results/real_neighbours_2026-12-24.md`): run 24's training also works on 154 REAL transits of known planets (mostly Sun-like stars): next to its nearest neighbour 0.39 -> 0.67 found,
  alone 0.69 -> 0.71, nothing taken out 0.09 -> 0.42. Light curves in `data/processed/real_neighbours`. Still no new search (see AUTO_DECISIONS). The notebook says it was tested on Kaggle only, not on Colab.

## Moved from CLAUDE.md on 26 Dec 2026, 15:30 (word for word)
- 26 Dec, midday: runs 25c, 26, 27 and the last search (31-36) are DONE; new totals in `results/daily/2026-12-26.md`. OPEN: put them into README, notebook (section 6 tuning, section 8), video draft, slides, this file, the logs, and the POSTER
  (`poster/build_poster.py`: rows "Search new sectors" and "New candidates"; build command in its first lines, if `uv` fails on a locked file use a temporary venv with python-pptx and segno; look at the PDF, a line too many touches the next title).
- STATE 24 DEC: 64,211 light curves searched (sectors 25-30, 73-109). 37.4 planets with 1-2 transits expected, 12 found = 10 known (9 different) + 2 keeps; 12 unclear. Every other total in this file or in HISTORY is older.
- Still valid from the moved entries: one command per block of sectors `57_sector_block.py --sectors ... --name ... --date ... [--wait]` (same command WITH THE SAME DATE continues after a stop; by hand: look by eye, result page, `YIELDS` in script 53);
  after new totals run script 53 `--collect`, `make_video_deck.py`, `19_build_notebook.py`. Periods and sizes: script 50. ExoFOP's CTOI durations are partly in days (`exofop.durations_in_days`). Privacy check `55_public_check.py` runs in every full test.
  Don't propose again: retraining for dips < 1.5 h, more light-curve-only tests of the unclear dips, lowering the cut. Full tests fastest as 5 parallel pytest processes (~40 s).
- Also still valid (details in HISTORY): the search networks were trained with at most one transit per 7-day window, so a second dip nearby hides the first (61% -> 39% found); the cure is `p_second_transit: 0.1` (run 24, the
  RECOMMENDED TRAINING with `depth_in_noise`; say "no clear loss", never "no loss"). The expected number (37.4) holds for lone known planets (8.4 expected, 9 found) and is too high in total by an unknown amount.
  Known hosts were searched again without their known dips: nothing. Run script 62 (literature) for every new keep or unclear dip. Never write an exact period of a private dip in a public file.
- 24 Dec 17:30 run: NEW SKY + NEW NETWORKS. (1) Sectors 31-36 are being downloaded (`34_new_sector.py --sector 31..36`, logs `results/daily/dl_s3N.log`; three side by side, 31+34, 32+35, 33+36, ~16 h at the evening speed; check for running `34_new_sector` processes before starting a sector again). (2) RUN 25: 15 cross-fitted networks with run 24's training,
  `cf_two10_f{0-4}_s{0-2}` (cf_inv settings + depth_in_noise + p_second_transit 0.1). 25a (f0-4 s0, f0 s1) is pushed; 25b = f1-4 s1 + f0,f1 s2; 25c = f2-4 s2 (one job of 6 is ~4 GPU h, no sync needed).
  RULE fixed before training (job.yaml): over all 15, mean held-out findable R@1% >= 0.906 (cf_inv: 0.916) AND mean `inverted_windows_false_positive_rate` <= 3% (cf_inv: 2.1%) -> sectors 31-36 are searched with them; otherwise with cf_inv. Only ONE set makes the list.
  THEN: copy the 15 run folders to `data/processed/models_cf_two10`, `57_sector_block.py --sectors 31 32 33 34 35 36 --name s31_36 --date <d> --models data/processed/models_cf_two10`, look by eye, script 62, `YIELDS`. No older search is repeated.
  PUBLIC HISTORY WAS REWRITTEN on 24 Dec with Adir's approval (a private dip's period was in it): never push the older 24 Dec commits again; the question "clean the history?" is closed.
- 25 Dec 21:30 run: RUN 25a COLLECTED (6 of 15 networks, 4.1 GPU h, `results/kaggle/2026-12-25/outputs`): mean findable recall 0.9063 (cf_inv, same folds and seeds: 0.9150), upside-down false alarms 1.9% (2.2%). No decision before all 15 exist.
  RUN 25b pushed 21:41 (f1-4 s1, f0-1 s2); then write 25c (f2-4 s2, ~2 GPU h) into job.yaml. With all 15: `65_search_set_rule.py --new "results/kaggle/*/outputs/cf_two10_f*_s*"` applies the rule; `--copy-to data/processed/models_cf_two10` after a pass.
  THE PC CRASHES: 21 unclean shutdowns 3 Nov - 25 Dec, two with a hardware error stop code (0x124: 23 Nov, 25 Dec 17:37, one minute after three downloads started). It cut off the runs of 24 and 25 Dec 17:30. Adir was told by email. Until he answers: ONE heavy job at a time, commit early.
  Downloads of 31-36 now run one sector after another (`--threads 16`, same command continues after a stop).
- 26 Dec 01:30 run (started 02:24): RUN 25b COLLECTED (12 of 15 networks, `results/kaggle/2026-12-25` and `2026-12-26/outputs`): mean findable recall 0.9127 (cf_inv, same folds and seeds: 0.9128), upside-down false alarms 1.9% (2.1%). Still no decision before all 15 exist.
  RUN 25c (f2-4 s2, ~2 GPU h) pushed 02:28. The whole-light-curve search was tried with the 12 networks on 24 light curves of the OLD sectors: runs, no missing values, similar noise. Copy `metrics.json` too (script 65 `--copy-to` does).
  RUN 26 (in job.yaml since 02:35; a watcher pushes it after 25c is collected): AstroNet (batch norm) with `p_second_transit: 0.1`, `astronet_norm_two10_s0-4`, ~1.5 GPU h. Then scripts 26 + 27 against `unet_detloc_noise_two10_s?`; a second pair next to the main table, no decision hangs on it.
  Sectors 31 and 32 are downloaded, 33 is running, 34-36 follow by themselves. The PC sleeps when it runs on battery (22:18-02:22 last night), which stops the downloads.
