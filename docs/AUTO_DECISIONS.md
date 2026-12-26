# Decisions log (for Adir to review)

AI-assisted (Claude). Since 2 Dec 2026 a daily scheduled task works on this project on its own
(Adir chose full autonomy). Every decision it takes is written here, so Adir can check it, change it,
and explain it if the lecturer asks. To overrule a decision: write it in a PR comment or edit
the entry ("Adir: ...") and the next daily run will follow it.

Format: date, decision, alternatives, why (with numbers), what to review.

## 2026-12-02: physics head, run 6 (taken in a chat with Adir, not by the daily task)
- **Decision:** test whether detaching the physics head removes its detection cost, before dropping it.
  Two variants, 5 seeds each: `detach_locator` (stops physics gradients into the per-step transit
  logits only) and `detach_trunk` (new: stops them reaching every shared layer).
- **Alternatives:** two-stage training; dropping the head from the detector.
- **Why:** joint training costs findable recall at 1% false-positive rate: 0.868 with the head vs 0.908
  without (5 vs 5 seeds, p = 0.00003). If `detach_trunk` matches 0.908 we keep the head's duration/t0
  estimates for free; `detach_locator` tells us whether the harm comes through the locator or the
  shared features.
- **Also:** AstroNet baseline rerun for 40 epochs with 5 seeds (it was still improving at epoch 19/20).
- **To review:** why gradients from a second head can hurt the first (shared features pulled toward
  fitting the transit shape rather than separating transits from noise).

## 2026-12-02: keep the physics head, detached at the locator (from run 6; in a chat with Adir)
- **Decision:** the detector is TransitUNet with `detach_locator: true`.
- **Alternatives:** no physics head (same detection, but no duration/t0 estimates); joint training
  (−0.04 findable recall); `detach_trunk` (run 6b pending, will be compared).
- **Why:** findable R@1% 0.906 vs 0.908 without the head (p = 0.74) and the head's estimates improve
  (duration error 6.9% vs 9.3%). Details: `results/model_results_2026-11-29.md`, "Update 2 Dec".
- **To review:** be able to explain why stopping gradients through the soft-argmax locator helps both
  the detector and the physics head. Also note honestly that the AstroNet baseline, trained properly,
  is only ~4 points behind.

## 2026-12-04: `detach_trunk` result; keep `detach_locator` (Claude, in Adir's session)
- Run 6b (5 seeds of `detach_trunk`) finished. Detection equal to `detach_locator` and to no head
  (findable R@1% 0.907 vs 0.906 / 0.908); physics errors clearly worse (duration 9.6% vs 6.9%,
  t0 9.0 vs 6.2 min, all p < 0.01). Decision stays: `detach_locator: true`. Details in
  `results/model_results_2026-11-29.md` ("Update 4 Dec").
- The old Kaggle notebook `transit-hunter-job` sat queued for ~30 h (quota and dataset fine, no other
  session). Jobs now go to a new notebook, `transit-hunter-job-v2` (Adir's choice); it started after 80 min.

## 2026-12-07: GPU-hour log fixed; search 1 pushed again (daily task)
- **What happened:** search 1 (pushed 6 Dec 10:46 UTC) waited ~10 h in Kaggle's queue, then stopped after
  1 second at 20:58 because Kaggle attached the previous dataset version ("stale dataset"). The
  `kaggle_run.py` that was waiting for it never saw the end (status checks kept failing or the PC slept;
  no log of that call exists) and timed out on 7 Dec 09:58. It then logged **23.2 GPU hours**: after a
  timeout, `gpu_hours` ignored the notebook's own start/finish times and counted the wall time since the
  push, queue included. That put the week at 33.3 h of 25, so every job would have been refused until
  Saturday.
- **Decision 1 (code):** the notebook's `started`/`finished` times now win even after a timeout; without
  them, a timeout counts from the first "running" we saw (not from the push), and at least the time limit.
  Also: when `kaggle_run.py` waits for a job that was already on Kaggle and that job stops on a stale
  dataset, it now pushes it again (with the usual 3 retries); before, only freshly pushed jobs were retried.
  New test `test_timeout_with_finished_summary_counts_session_time`; 117 tests pass.
- **Decision 2 (log):** corrected that one row of `results/kaggle/gpu_hours.csv` to 0.084 h, status
  `job_error` (1 s of notebook + the usual 5-min start-up margin), computed with the fixed function from the
  downloaded `summary.json`. The original file is kept as `results/kaggle/gpu_hours_before_fix_2026-12-07.csv`.
  Week now: 10.2 of 25 h.
- **Alternatives:** leave the row (no GPU until Saturday 12 Dec, 5 idle days, search and vetting delayed);
  delete the row (loses the record).
- **Decision 3:** pushed search 1 again, unchanged (same models, fold_sha256, 5 h limit). The dataset status
  is now "ready" at the expected version 5e849aa5ae15, so the stale-version problem should not repeat.
  The `job.yaml` is the same as the uncommitted one in Adir's folder (written in his 6 Dec chat session).
- **To review:** check that the corrected row matches what Kaggle shows for that session (a few seconds).
  Be able to explain why queue time costs no GPU quota and why the notebook's own clock is the honest count.

## 2026-12-08: search 1 pushed a third time (daily task)
- **What happened:** the search job pushed on 7 Dec 10:01 UTC sat in Kaggle's queue; the watcher attached at
  14:04 stopped logging at 16:40 UTC (the PC probably slept). This morning Kaggle no longer listed it as
  queued or running and it left no output (no summary.json), so `kaggle_run.py` pushed it again at
  07:09 UTC. Nothing changed in the job (same models, fold_sha256, 5 h limit). Queued again at the time of writing.
- **Alternatives:** a fresh notebook slug (as on 4 Dec). Not yet: this notebook ran run 7/7b fine on 5-6 Dec,
  and the job disappeared rather than hanging, which looks like Kaggle dropping a long-queued job.
- **To review:** if the search still has not run by 9 Dec, switch to a new notebook slug.

## 2026-12-08: first vetting checks built while the search waits (daily task)
- **Decision:** build the vetting checks that need only our light curves and TIC star values
  (`src/transit_hunter/vetting.py`, `scripts/11_vet_events.py`): a second, local detrend (quadratic around
  the event) with a local SNR; a trapezoid fit (V shape = grazing eclipsing binary); implied companion
  radius (> 22 Earth radii = a star); minimum period from duration and stellar density (Kepler's third law;
  > 10 years = too long for this star, likely a blend or systematic); flux step across the dip and
  lopsidedness inside it (systematics, flares); depth agreement between events of the same star (duos).
- **Alternatives:** wait for the search output (the GPU queue made that uncertain); start with centroid /
  Gaia / TRICERATOPS checks (they need new downloads: target pixel files, Gaia queries).
- **Why:** these checks are needed on every event anyway, they are cheap, and they can be measured now on
  injected planets. Measured on 2000 fake planets in real clean light curves (SNR >= 7): **92.8% pass all
  checks** (76.6% at SNR 7-10, 98-99.5% above 15). Main cost: `vanishes_local_detrend` 5.9% at low SNR.
- **Decision 2 (red noise):** the step and asymmetry checks use error bars inflated by the red-noise factor
  beta (Pont et al. 2006), measured per light curve. With white-noise errors they wrongly flagged 6.3% of
  the planets; with beta 0.8% (median beta 1.34).
- **Thresholds are Claude's starting values** (`VetThresholds`): radius 22 R_earth, minimum period 3650 d,
  V shape 0.9 (only at local SNR >= 10), step/asymmetry 0.5 x depth and 3 sigma, duo depth 3 sigma,
  local SNR 5. Flags never delete events; `vetted.csv` keeps everything.
- **To review:** Adir should be able to explain each check in one sentence (what false positive it
  catches), the formula P_min = (pi * 4.2075 * T * rho^(1/3) / (1+k))^3 (b = 0, circular; Earth check:
  13 h -> 365 d), and why red noise makes error bars bigger. Decide whether local SNR 5 is too strict.

## 2026-12-09: search 1 ran but stopped in the health check; fixed and pushed a 4th time (daily task)
- **What happened:** Kaggle finally ran the 3rd push on 8 Dec at 16:43 UTC (9.5 h after the push), after the
  second watcher had stopped (PC asleep). The notebook stopped after 2 minutes: its test health check failed
  (2 of 115). `test_search_report.py` imports `scripts/10_search_report.py`, and the Kaggle dataset carries only
  the tests and the package, not `scripts/`. Reproduced locally by running the tests from a folder without
  `scripts/`. 0.09 GPU h used.
- **Decision 1:** tests that load a script use a new helper `conftest.load_script`, which SKIPS the test when the
  script is not there (4 files: search report, progress image, kaggle_run, vetting script). Checked: all tests
  pass in the repo (138) and, run from a copy without `scripts/`, 128 pass and 9 skip.
- **Alternative:** ship `scripts/` in the dataset. Rejected: the health check is meant to test the installed
  package on Kaggle's Python (3.13 there, 3.12 here), not our local scripts.
- **Decision 2:** `kaggle_run.py` now collects a job we gave up on in the queue if its summary.json says it has
  finished, instead of pushing a new one. Today Kaggle said "complete" for that run, and the old code would have
  pushed again, replacing the finished run's outputs. (This morning I collected it by hand with the script's
  own collect function; the new code does the same.) 1 test.
- **Decision 3:** the notebook slug was NOT switched (planned yesterday if the job had not run): it did run, so
  the notebook is fine; the queue is just slow. Dataset re-synced (same 15 models, same fold table) and the
  search pushed again (5 h limit; budget 10.3 of 25 h before the push).
- **To review:** nothing to decide; know why a health check that fails on missing files is better than one that
  silently tests less.

## 2026-12-09: vetting control on known objects; duo depth check per planet with red-noise errors (daily task)
- **Decision:** measure the vetting checks on REAL signals in our own light curves (`11_vet_events.py
  --known-objects`, `results/vetting_known_2026-12-09.md`): transits of confirmed/known planets (52 stars,
  1260 transits), the deepest >= 7 sigma dip of catalogued eclipsing binaries (27 stars, 48 dips), FP/FA TOIs
  and open TOIs. Only aggregates are committed (public repo).
- **Results:** real planet transits that are visible on their own (local SNR >= 5) pass all single-event checks
  95-99% in every SNR bin. The checks catch **half** (24 of 48) of the eclipsing-binary dips; the ones they miss
  look like giant planets (median depth 4%, U-shaped, ~10 Earth radii): probably diluted eclipses (blends).
- **Decision 2:** the duo depth check now uses red-noise (beta) errors, like the step/asymmetry checks. The first
  run flagged 7% of planet transits as `depth_mismatch` because it compared ALL pairs of a star's events (two
  planets of one star, or one planet's 30 transits = 435 pairs, always contain a > 3 sigma pair). Compared as
  duos (consecutive transits of one planet): 8 of 392 pairs (2.0%) wrongly flagged (2.3% with white noise).
- **Alternatives:** build the next checks first (secondary eclipse / odd-even, centroid, Gaia). Chose to measure
  first: the EB result shows which of them matter most (blends -> centroid and Gaia neighbours).
- **TOI times:** ephemerides from earlier years are off by a median 7 min (90th percentile 33 min) by sectors
  99-108; each predicted transit is re-centred on the deepest box within one transit duration.
- **To review:** the difference between a positive control (EBs: should be caught) and a negative control
  (planets: should pass), and why single-event shape checks cannot catch a diluted eclipse.

## 2026-12-10: search 1 collected and analysed (daily task)
- **Done:** `10_search_report.py` on the finished search (public aggregates `results/search_2026-12-09.md`,
  private events in `results/candidates/search_2026-12-09/`). Event rules tuned on the tuning stars: step
  probability > 0.5, gaps < 1 h merged, events >= 45 min.
- **Finding 1:** the flipped (inverted) light curves give 18x more score >= 0.9 events than the real ones, so
  no score gives <= 0.01 noise events per light curve. Checked and ruled out: flipped flares (median 1.8 sigma
  upward excursion inside the events) and star variability (same flux range with and without events).
  Most likely: the models never saw flipped data. **Not decided:** which noise model to use; this is Adir's
  call (options in the report's Notes). No GPU job queued for it.
- **Finding 2:** known-TOI recovery is 50-60% for P > 3 d and 3-13% for P < 3 d. Expected: short transits
  (< 1-2 h) are outside what the detector was trained on (3-15 h) and events < 45 min are dropped.
- **Alternatives:** run `11_vet_events.py --events` on all 17,494 events now. Not done: with the noise level
  unknown, vetting thousands of mostly-noise events says little; the noise model comes first.
- **To review:** why flipping is a fair noise test for a box search but may not be for a learned detector.

## 2026-12-13: measured the flipped-noise problem per window; queued a small trial of option (c) (daily task)
- **Context:** no reply from Adir on the noise test since 10 Dec; no daily runs on 11-12 Dec; GPU idle since 9 Dec
  (0 of 25 h used this week, which started Sat 12 Dec).
- **Decision 1:** measure, per window, how differently the models treat the same noise upright and flipped
  (`scripts/12_inverted_window_fpr.py`, `results/flipped_noise_2026-12-13.md`). Result on all 15 cross-fit
  models (3,000 held-out noise windows each): at the threshold that passes 1% of upright noise windows,
  **10.7% (9.1-13.0%)** of the flipped ones pass; at 0.1%, **3.4% (0.8-6.6%)**. Every model shows it. So the
  asymmetry is in the models themselves, not in the event rules: the flipped curves overstate the real
  false-alarm rate ~10-30x and are not a usable noise estimate for this detector as trained.
- **Decision 2:** build option (c) as an OFF-by-default switch, `PipelineConfig.p_neg_invert` (fraction of the
  non-injected training windows flipped upside down and labelled "no transit"), and the matching test metric
  `inverted_windows_false_positive_rate` in `train.py` metrics.json. With p_neg_invert = 0 nothing changes
  (no extra random draw, so older configs see identical windows; tested). 4 tests.
- **Decision 3:** queue run 8, a SMALL trial (~2 GPU h): `cf_inv_f0_s{0,1,2}` = `cf_f0_s{0,1,2}` with
  p_neg_invert 0.25, same seeds and held-out fold, so it is a paired 3 vs 3 comparison of flipped-window pass
  rate and held-out findable recall. Not a choice of the final noise test: that stays Adir's call; this gives
  numbers for option (c) at 1/5 of its cost.
- **Alternatives:** wait for Adir (GPU idle another day, and option (c) would then start from zero); retrain all
  15 models with flipped negatives now (~10 GPU h, commits to option (c) without his choice); option (b)
  (time-shifted or injected-variant curves: they still contain the real dips, so they bound noise from above
  only by counting every real event as noise, which is the real-run count: 174 events / 14,437 light curves at
  score >= 0.9, i.e. 0.012 per light curve; recorded here as that bound).
- **A caveat to know:** if the final models are trained with flipped negatives, the flipped search is still a
  fair noise test only if the flipped TEST stars were never seen flipped in training. Cross-fitting already
  guarantees that (each star is scored only by models that never trained on it).
- **To review:** why a learned detector need not be symmetric while a box search is; what "paired comparison"
  buys here; whether to pick (a) flipped as a conservative bound, (b) the real-event bound, or (c) retrain all
  15 with flipped negatives, once run 8 is back.

## 2026-12-13 (chat): noise-test choice, delegated by Adir ("do all, pick the best choices")
- **Decision:** option (c), retrain with flipped negatives, IF run 8 shows it works; otherwise option (b). The rule:
  PASS = mean flipped-window pass rate at the 1%-of-upright threshold <= 2% (now 9.8% on fold 0) AND mean held-out
  findable recall at 1% FPR >= 0.90 (now 0.912). PASS -> train the other 12 cf_inv models (~8 GPU h in two jobs),
  re-sync with the models, search 2, cut at <= 0.01 flipped noise events per light curve. Recall drop only -> one
  more trial at p_neg_invert 0.1. No drop in the flipped rate -> option (b): current models, noise ceiling from
  counting every real event as noise (0.012 per light curve at score >= 0.9), vet events at score >= 0.9.
- **Why (c) first:** it is the only option that gives a noise estimate that is both independent of the real events
  and fair to a learned detector; (a) throws away most faint candidates because the bound is ~10-30x too high;
  (b) is honest but a ceiling only (it counts real planets as noise), so it cannot show we are below 1 false alarm
  per 100 light curves at lower scores. Cost of (c), ~10 GPU h, fits in one week's 25 h budget.
- **Why these thresholds:** 2% leaves room for the residual noise of 3,000 windows (the 1% level itself has a
  standard error of ~0.2%) while still being a 5x improvement; 0.90 keeps recall within ~1 point of the current
  models (0.912), the size of the seed-to-seed spread.
- **Also done:** PRs 2-6 merged into master by Claude at Adir's request.
- **To review:** be able to say why (c) is the fairest of the three and what the PASS rule protects against.

## 2026-12-13 (chat): faster, more autonomous scheduled task (Adir: "do all, full autonomy ... speed things up")
- **Decision:** the task runs every 4 hours instead of once a day, merges its own PRs after tests pass, decides open
  questions itself (logged with "to review"), emails once a day plus when Kaggle results arrive.
- **Why every 4 h:** the slow part is the wait between steps, not GPU time: a finished Kaggle job used to sit up to
  24 h before anyone collected it and queued the next one. Six runs a day cut that to at most 4 h.
- **Colab:** not used. Free Colab needs an open browser tab and a person at the keyboard, and has no supported way
  to start a notebook from a script; a second Kaggle account would break Kaggle's terms. Speed comes from fewer
  idle hours, running small evaluations on the local 16-thread CPU, and doing CPU work while the GPU job runs.
- **Safety added (tested, 3 tests):** a heartbeat lock so only one Kaggle watcher runs at a time (two would log the
  same job's GPU hours twice), and a "pushed job" marker so a job that finishes while no watcher runs is collected
  instead of being pushed over (that would replace its outputs). A one-run-at-a-time lock in the worktree.
- **Kept:** course-facing writing in Adir's voice only as marked drafts (course integrity rule); no external
  submissions; candidate IDs never in the public repo; 25 GPU-h weekly cap.
- **To review:** Adir no longer reviews PRs before they land; he should skim the daily email and this log, and can
  revert any merge. Be able to explain why the waiting, not the GPU, set the pace.

## 2026-12-13 (daily task, run 21:30): two more vetting checks while run 8 trains
- **Decision:** build the next vetting step from the plan, the checks that need only light curves we already have:
  (1) `secondary_dip`: the strongest OTHER dip of the event's length in the light curve; flagged when it is
  >= 10 sigma (red-noise errors) and its depth differs from the event's by > 3 sigma (eclipsing binary: primary +
  secondary eclipse). (2) `duo_aliases` / `duo_no_period`: for a star with two real dips a gap G apart, which periods
  P = G/n (P >= 1 d) survive all our sectors of that star; flagged when none does.
- **Alternatives:** centroid / Gaia neighbours (catch more blends, but need target pixel files or Gaia queries:
  next); waiting for run 8 doing nothing (GPU-bound, ~2 h).
- **Evidence and calibration (each fix found by a control, not assumed):**
  * secondary_dip at 7 sigma wrongly flagged 7.5% of 2,000 injected planets (noise peaks; the maximum over a whole
    light curve) and the event/second-dip depths came from two different detrends (biased). Fixed: both depths on
    the same running-median detrend, threshold 10 sigma -> 1.1% of injected planets flagged, catches 4 of 48
    eclipsing-binary dips. Modest gain, small cost.
  * duo period test, first version ruled out the TRUE period for 82% of 392 consecutive-transit pairs of known
    planets. Two causes found: timing (dip times uncertain by minutes -> predicted times off by hours after many
    orbits; now a window that grows with the number of orbits, 10 min per dip) and one bad epoch deciding alone
    (gap edges; now all predicted epochs are stacked, and the stack must be below half the depth AND 3 sigma
    shallower). After the fixes: true period lost for 1.3% of pairs (0% for planets with median transit SNR >= 7).
  * Final control numbers: `results/vetting_injection_2026-12-13.md`, `results/vetting_known_2026-12-13.md`.
- **To review:** be able to explain why a significant second dip of a DIFFERENT depth suggests an eclipsing binary,
  why stacking epochs is more robust than "any epoch", and why timing errors grow with the number of orbits. The
  duo check mainly narrows the possible periods (useful for follow-up observers); it rarely rejects.

## 2026-12-13 (chat, ~23:00): run 8 result and the noise-test choice
- **Result:** flipped negatives (p_neg_invert 0.25) cut flipped false alarms from 9.8% to 2.3% at the 1% threshold
  (5.2% -> 0.8% at 0.1%), every seed better; findable recall 0.912 -> 0.907. Numbers in
  `results/flipped_noise_2026-12-13.md`.
- **Rule outcome:** borderline FAIL on the flipped rate (2.3% > 2%), recall PASS. Literally the rule gives option (b).
- **Decision (Adir, asked in chat):** option (c) anyway. Claude recommended it: a 4x fix without a recall cost, and
  the remaining ~2x excess makes the flipped noise test pessimistic (safe), not wrong. Alternatives offered: (b) as
  the rule says; one more trial at p_neg_invert 0.5 (~2 GPU h, a day later).
- **Next:** run 9a (6 models, ~4 GPU h) queued now, then 9b (6 models), sync with the 15 cf_inv models, search 2,
  cut = lowest score with <= 0.01 flipped noise events per light curve.
- **Also:** run 8 was measured in parallel by a chat session (commit 82a06b3: same numbers, the `from_dict` fix for
  the `fold_sha256` record, `results/inverted_window_fpr_run8_2026-12-13.csv`), which left this choice to Adir.
- **To review:** why a remaining 2x excess is acceptable (it only makes our false-alarm estimate too high), and that
  the 2% line was set before the data, so crossing it was a conscious choice.

## 2026-12-14 (daily task, run 01:30): queue run 9b while run 9a still trains
- **Decision:** write run 9b (the last 6 cf_inv models: cf_inv_f{3,4}_s1, cf_inv_f{1-4}_s2, same settings) into
  `kaggle/job/job.yaml` now, so the first run after run 9a is collected pushes it at once.
- **Alternatives:** wait until 9a's results are in and check them first (costs up to 4 h of idle GPU).
- **Why:** the 9b settings were fixed by Adir's choice of (c) on 13 Dec and do not depend on 9a's numbers; the
  watcher never pushes over a running job, and the 9a watcher keeps the job it pushed in memory. GPU this week
  after 9a + 9b: ~10 of 25 h.
- **To review:** nothing to decide; if 9a shows a problem (e.g. recall < 0.90), 9b should be stopped before search 2.

## 2026-12-14 (daily task, run 01:30): nearby-star (blend) check is information, not a rejection flag
- **Built:** `src/transit_hunter/neighbours.py` + `scripts/13_neighbour_check.py`. For each event: TIC neighbours
  (MAST, cached privately) within N TESS pixels; a neighbour could have made a dip of depth d only if it dimmed by
  D = d / (its flux / target flux) <= 1 (SPOC light curves are already corrected for the neighbours' light, so the
  measured depth is relative to the target alone). 5 tests.
- **Control result** (`results/neighbours_known_2026-12-14.md`, same real events as the 13 Dec vetting control):
  at 3 px and D <= 1, a neighbour COULD be the source for 95% of known-planet transits, 67% of eclipsing-binary dips
  and 99% of TFOPWG false positives. Planets are shallow (median 0.32%) and EB dips deep (6%), so shallow dips can
  almost always be blamed on some faint star.
- **Decision:** do not add it as a rejection flag (it would throw away 95% of real planets); keep its columns
  (`nb_n_possible`, `nb_best_needed_depth`, ...) for the candidate list: "no possible neighbour" = the dip is on the
  target star; "possible" = needs the centroid test or follow-up imaging.
- **Finding that changes the plan:** of the 18 EB dips that passed all our other checks, only 1 (6%) could come from a
  neighbour within 2 px at D <= 0.5 (median needed eclipse depth 77%). So the 9 Dec guess "the missed EBs are
  probably blends" is mostly wrong: they are mostly on the target star (grazing or similar-size companions). The
  centroid test (pixel data) is still needed for real candidates but will not catch most of these; EB catalogues
  (already used: `is_eb`) and odd/even + secondary checks matter more.
- **Alternatives:** Gaia DR3 directly (TIC v8 is built on Gaia DR2 and already gives TESS magnitudes, so no colour
  conversion is needed); a flag at a stricter setting (1 px, D <= 0.5) - still 30% of planets would be lost.
- **To review:** be able to explain D = depth / flux ratio, why the test can only rule neighbours out, and why the
  planet share is higher than the EB share (depth, not nature).

## 2026-12-14 (daily task, run 05:30): run 9a is fine, run 9b goes ahead
- **Result:** run 9a (6 cf_inv models, 3.9 GPU h) collected. Flipped windows passing the 1% threshold: 2.3% (1.7-2.9%)
  vs 10.6% for the old models of the same fold and seed; at 0.1%: 0.27% vs 2.6%. Held-out findable R@1% 0.917
  (0.894-0.933) vs 0.926; over all 9 cf_inv models the paired change is -0.008 (`results/flipped_noise_2026-12-13.md`).
- **Decision:** let run 9b run (pushed 05:31 local, before these numbers were in; it was queued at 01:30) and go on to
  search 2 with all 15 cf_inv models as planned.
- **Alternatives:** stop 9b and retrain `cf_inv_f1_s0` (the one model below 0.90, at 0.894) with another seed; a
  lower p_neg_invert. Not done: one model of 15 at 0.894 does not change an ensemble of 3 per fold, and the mean
  (0.914) is above the 0.90 line set on 13 Dec.
- **To review:** the trade is 0.8 points of recall for ~4.5x fewer flipped false alarms; be able to say why the
  flipped test matters (it is our only noise estimate that contains no real transits).

## 2026-12-14 (daily task, run 05:30): ExoFOP cross-match; a look-alike dip on a TOI star counts as known
- **Built:** `src/transit_hunter/exofop.py` + `scripts/14_exofop_crossmatch.py` (7 tests). It downloads today's TOI
  table AND the community-TOI (CTOI) table (the search only used the 22 Nov TOI table for timing) and gives each
  event a status: on a predicted transit of a TOI / CTOI, similar to one, star has one, or not on ExoFOP. The timing
  window grows with the orbits since the catalogue epoch (epoch error + orbits x period error).
- **Result on search 1, score >= 0.9** (`results/exofop_crossmatch_2026-12-14.md`): 637 events; 94 on a TOI transit,
  1 on a CTOI transit, 519 on stars with no TOI or CTOI (174 of them also not flagged as EB / deep-dip / known planet
  - not a candidate count, they are not vetted). No new TOI appeared on our stars since 22 Nov.
- **Finding:** 21 events were on TOI stars but NOT at a predicted transit time. Looked at each: on 4 stars they sit at
  one constant phase of the catalogued period (0.21, -0.12, -0.04 of an orbit) with the catalogued depth and duration,
  i.e. the same object with an ephemeris that drifted far beyond its quoted error; the 5th star's TOI has a nonsense
  period (1462 d for a single transit).
- **Decision:** new status `toi_similar` / `ctoi_similar` = not at a predicted time, but depth AND duration within a
  factor 2 of the star's TOI / CTOI; treated as known, never as a new candidate. 20 of the 21 events fall here.
- **Alternatives:** time match only (would have listed known planets as "new"); drop every event on a star with any
  TOI (would lose a second, longer-period planet in a known system, the most interesting case).
- **To review:** the factor 2 is Claude's value; be able to explain why old ephemerides drift (period error x number
  of orbits) and why "not on ExoFOP as of 14 Dec 2026" needs both lists.

## 2026-12-14 (daily task, run 09:30): one candidate table; tiers are tested in a fixed order
- **Built:** `src/transit_hunter/candidates.py` + `scripts/15_candidate_table.py` (7 tests). One command runs the
  light-curve checks, the nearby-star check and the ExoFOP match on the events above a score cut and gives each
  event a tier: `known` (on or similar to a TOI/CTOI) -> `eclipsing_binary` (star in the EB catalogue) ->
  `failed_vetting` (any flag) -> `candidate_on_known_star` -> `candidate`. The first that applies wins. `cautions`
  (near a data gap, a neighbour could be the source, deep-dip star) inform but do not reject.
- **Result on search 1, score >= 0.9** (`results/candidates_search_2026-12-09_2026-12-14.md`): 637 events ->
  115 known, 87 on EB stars, 253 failed vetting, 182 pass (181 + 1 on a star with a known object), on 151 stars.
- **Alternatives:** a numeric "planet probability" per event (no calibration data for it yet); rejecting on cautions
  (near_gap alone would drop a third of the passing events; the blend caution 97%).
- **To review:** the order of the tiers and that an event that was never vetted can not be a candidate.

## 2026-12-14 (daily task, run 09:30): search 1's passing events are NOT a candidate list; noise is measured after vetting
- **New measurement:** the flipped-run events (no real transits in them) go through the same light-curve checks on
  the flipped light curve (`vet_events(..., flipped=True)`). Search 1, score >= 0.9: 3,897 flipped events, 1,827
  (47%) pass every check, against 182 real events that pass. On clean stars 1,590 flipped vs 111 real: noise is
  ~14x the candidates. The checks do not tell flipped noise from dips (local SNR median 9.8 vs 9.0).
- **Decision:** do not look at, rank or report search 1's 182 passing events as candidates. The candidate list
  waits for search 2 (the 15 flipped-negatives models). Every candidate table now carries this noise table, and the
  list is only called a candidate list for a star group where flipped survivors are well below the real ones.
- **Alternatives:** raise the cut on search 1 until the ratio drops (at score >= 0.995 it is still 194 vs 9 on clean
  stars); option (b) of 13 Dec (count every real event as noise) - both give no usable list.
- **To review:** Adir's cut rule for search 2 (lowest score with <= 0.01 flipped events per light curve) is kept
  as it is and is counted BEFORE vetting; the after-vetting ratio is reported next to it. If the two disagree, that
  is his call.

## 2026-12-14 (daily task, run 09:30): the data are lopsided too; "clean" is compared like with like
- **Measurement (no neural network):** `scripts/16_dip_bump_symmetry.py`, the box search on every light curve for
  its strongest dip AND strongest upward bump (`results/dip_bump_symmetry_2026-12-14.md`). All 17,284 light curves:
  bumps outnumber dips 1.39x at box SNR >= 10 (8,147 vs 5,872) and 1.50x at >= 15 (2,788 vs 1,864); the bump is the
  stronger of the two in 59%. Transits and eclipses can only add dips, so the excess of bumps is real upward
  structure (flare leftovers after the upward-only 5-sigma clip, or instrument effects; not identified here).
- **Second effect, by construction:** "clean" stars were picked as stars with no dip above SNR 15. So 0 clean light
  curves have a strong dip but 1,550 (10.7%) have a bump that strong; flipped, those are strong dips the real clean
  set cannot contain. They carry 850 of search 1's 3,230 flipped clean events (26%).
- **What it changes:** the 13 Dec conclusion "the excess is in the models" stays the main cause for the OLD models
  (at equal box strength 7-10 they fire on 0.15 flipped events per light curve vs 0.012 real, 13x), but ~a quarter
  of the flipped excess is the star selection. After the flipped-negatives training shrinks the model part ~4.5x,
  the selection part will matter more.
- **Decision:** the noise table gets a row "clean, no strong bump" (clean light curves whose strongest bump is also
  below 15; `15_candidate_table.py --symmetry`), the only like-with-like comparison; search 2's report will use it
  next to the plain clean row. Search 1: 2,380 flipped / 150 real events there (ratio still 12.6 after vetting).
- **Alternatives:** flip before cleaning (changes Adir's 5 Dec choice and what the models were trained on); clip
  symmetric outliers (would clip deep transits).
- **To review:** be able to explain why a dip-only screen biases a flipped test, and that the cause of the extra
  bumps is not yet identified.

## 2026-12-14 (daily task, run 13:30): run 9b is fine; search 2 pushed with all 15 flipped-negatives models
- **Result** (`results/flipped_noise_2026-12-13.md`, "Run 9b"): the last 6 models repeat the earlier 9. All 15
  `cf_inv` models against the 15 old ones, same fold and seed, same 3,000 held-out noise windows each: flipped
  windows passing the 1% threshold 10.7% -> 2.1% (1.3-2.9%), at 0.1% 3.4% -> 0.40%; held-out findable R@1%
  0.925 -> 0.916 (14 of 15 pairs lower, paired t-test p = 0.005).
- **Decision:** follow Adir's 13 Dec choice (c) to the end: search 2 = the same whole-sector search with the 15
  `cf_inv` models (`kaggle/job/job.yaml`, pushed 14:29 local after syncing the models). All 15 are used, including
  `cf_inv_f1_s0` (0.894, the only one below 0.90): the search averages the three models of a fold, and dropping one
  would make that fold different from the others.
- **Alternatives:** retrain `cf_inv_f1_s0` with another seed (0.65 GPU h; no evidence that it would help the
  3-model average); a lower p_neg_invert to win back recall (the 13 Dec rule asks for that only when recall falls
  below 0.90 on average; it is 0.916).
- **To review:** be able to say what was traded: 5x fewer flipped false alarms for about 1 clear transit in 100.

## 2026-12-14 (daily task, run 13:30): centroid test on pixel data; the star's catalogue position is the reference
- **Built:** `src/transit_hunter/centroid.py` + `scripts/17_centroid_check.py` (15 tests). For a dip it averages the
  pixel images before/after and during the dip and subtracts them (difference image); the bright spot left over is
  where light went missing. Its position is compared with our star's. The error bar comes from 40 "control"
  difference images made at other times of the same sector (noise only), each added to the real one. Pixel files
  come from MAST by direct URL (45 MB each, stored as 6 MB .npz in `data/processed/tpf`, FITS deleted).
- **First version was wrong, found on known planets:** I took "our star" = the brightest pixel next to the catalogue
  position. 14 of 220 transits of confirmed planets came out off target (6.4%). The images showed why: our M dwarfs
  are faint and often sit on the wing of a brighter neighbour, so the brightest pixel is the neighbour, while the
  difference spot sat exactly on the catalogue position. **Decision:** the reference is the catalogue position
  (sky coordinates in the file header, moved by the star's proper motion from 2000 to the sector date, converted to
  pixels with the file's sky map). Check: over 410 measured dips the mean offset is +0.00 / -0.05 pixel.
- **Thresholds (from the 220 planet transits on 32 stars, `results/centroid_known_2026-12-14.md`):** measured only
  if the spot is >= 5 sigma; off target = offset > 3 error bars AND > 1.0 pixel (21 arcsec); every error bar gets a
  floor of 0.15 pixel in quadrature (the noise-only bar put 30% of the planets beyond 3 sigma: a 3x3-pixel centroid
  is itself only good to ~0.2 pixel). Result: 0 of 220 planet transits off target (largest offset 1.01 pixel at
  2.4 sigma), 0 of 65 false-positive TOI dips, 0 of 20 eclipsing-binary dips, 0 of 105 candidate-TOI dips.
- **What it can and cannot do:** only 16% of the known-object dips are strong enough in single pixels to be measured
  (410 of 2,553). No measurable dip in our sample is known to come from a neighbour, so sensitivity is shown two
  ways: synthetic movies (tests) and real dips with the reference moved sideways: a source 1.25 pixel away would be
  called off target in 93% of measured dips, 1.5 pixel 98%, 1.0 pixel 51%. The 20 measurable EB dips are all on
  target: those binaries are the M dwarf itself (or closer than a pixel), as the 14 Dec neighbour check suggested.
- **Alternatives:** fit the instrument's point-spread function instead of a 3x3 centroid (better than 0.1 pixel, much
  more code; the standard in the SPOC pipeline); a 0.5-pixel threshold (calls 2.7% of real planets off target);
  the SPOC data-validation centroids (exist only for dips SPOC itself found, i.e. not for single transits).
- **To review:** be able to explain a difference image and why "brightest pixel" failed; the 1-pixel threshold is
  chosen so that no known planet is lost, with the planets themselves as the calibration set (no held-out set).

## 2026-12-14 (daily task, run 13:30): an off-target dip fails vetting; an unmeasurable one is only a caution
- **Decision:** `15_candidate_table.py --centroid` runs the pixel test on the events that passed every other check
  (not on all: each needs a 45 MB download). `off_target` adds the flag `centroid_off_target` -> tier
  `failed_vetting`. `weak` / `no_data` add the caution `centroid_unmeasured` and reject nothing
  (`candidates.add_centroid`, 1 test).
- **Why:** a dip whose missing light is a full pixel away from our star is not a planet of our star, whatever its
  shape. But "could not be measured" will be the usual answer for shallow dips (84% of known-object dips), and
  rejecting those would empty the list for a reason that says nothing about the dip.
- **Alternatives:** keep it informational like the neighbour check (that one cannot exclude anything; this one can);
  require on_target to be a candidate (drops most shallow events).
- **To review:** agree that "centroid_unmeasured" candidates stay in the list, marked.

## 2026-12-14 (daily task, run 13:30): centroid dry run on search 1; a stronger spot elsewhere does not reject a dip on our star
- **Dry run** (search 1's 182 events that pass every other check; not a candidate list, see 09:30): 77 could be
  measured (82 too weak, 23 without data on one side of the dip, all next to gaps). Of the 77, **45 are off
  target** (median 2.8 pixels away, many at the very edge of the pixel stamp or on a brighter star) and 32 on
  target. So more than half of the measurable "passing" dips of search 1 are not dips of our star: instrument
  effects or other stars. This agrees with the 09:30 result that search 1's list is mostly noise, and it is the
  first check that removes a large part of it. 160 more pixel files downloaded (2.6 GB kept in total).
- **Safeguard added after looking at these:** the test takes the strongest spot of the difference image. If our
  star dims while something stronger happens elsewhere in the stamp, the verdict would be "off target" and a real
  transit would be lost. Now: if our star's own pixel is a separate peak (brighter than its 8 neighbours), >= 5
  sigma by itself and within 1 pixel of the catalogue position, the verdict is on_target and the other spot's
  distance is kept (`cen_other_spot_pix`, caution `centroid_other_source`). A neighbour 1-3 pixels away does not
  pass (its light makes no separate peak on our star; tested). Effect: 5 of the 50 off-target dips of the dry run
  became on target with the caution; nothing changed on the known objects (0 of 410).
- **Alternatives:** judge only our star's own pixels (then a neighbour's wing counts as "on target" and the test
  loses the near neighbours, its main purpose); leave it (risk of dropping a real planet during an instrument event).
- **To review:** the 45 off-target dips were not looked at one by one; a few plots by eye would confirm the
  "edge of the stamp" pattern. Whether an on-target dip with `centroid_other_source` should count as a candidate
  is open (now: yes, marked).

## 2026-12-14 (daily task, run 17:30): a picture per dip from the pixel data; the off-target rule stays
- **Built:** `src/transit_hunter/vetting_sheet.py` + `scripts/18_vetting_sheets.py` (5 tests). One PNG per dip:
  the light curve summed over SPOC's aperture (in-dip and comparison stretches shaded), the star field with our
  star's catalogue position, the difference image with the spot the centroid test measured, and the difference
  image divided pixel by pixel by its scatter in 40 control images. Private output (candidate stars).
- **Looked at search 1's dry-run dips** (77 measured; sheets in `results/candidates/search_2026-12-09/sheets_*`):
  of the 45 off target, 17 have the spot within 1 pixel of the stamp edge, median offset 2.8 pixels. By eye
  (5 sheets): a whole-stamp brightness change plus a spot at the corner (background / scattered light), a bright
  star at the stamp edge with a + / - pattern (it moved), and compact spots 1.1-1.3 pixel beside the star.
  9 dips on 5 stars are in that borderline 1.0-1.4 pixel range; one star has 3 dips all ~1.3 pixel in the same
  direction (a neighbour, or a small error in that star's reference position; the sheet cannot tell). The
  on-target example looked right (spot on the +).
- **Decision:** keep the rule (off target = > 3 error bars and > 1 pixel; calibrated so no known planet is lost).
  For search 2, draw sheets for every candidate and for every off-target dip under 1.5 pixels, and look at them
  before the list is final.
- **Alternatives:** a "near target" tier for 1.0-1.5 pixels (more rules from 9 dips of a noise-dominated list);
  automatic pattern flags (edge / dipole / background) - tried a quick version, the "dipole" flag also fired on
  13 of 32 on-target dips, so it is not reliable without more work.
- **To review:** be able to read a sheet (what each panel shows, what a neighbour looks like); whether the 1-pixel
  limit is too strict for stars like the one with 3 dips at 1.3 pixel.

## 2026-12-14 (daily task, run 21:30): the course notebook starts as a demo-scale rerun, generated from a script
- **Built:** `notebooks/transit_hunter.ipynb` part 1 (17 cells), written by `scripts/19_build_notebook.py` from a
  cell list kept in git; helpers in `src/transit_hunter/demo.py`; 9 tests (`tests/test_notebook.py`: every code
  cell parses, every project name it imports exists, the committed notebook matches the builder, the full-scale
  numbers match the results files). Sections: setup (clone + `pip install -e`), M dwarfs of one sector (TIC
  lookup in batches of 500 random targets until enough are found), download by direct MAST URL, preprocessing +
  an injected transit plotted, box-search baseline, both networks (shapes, parameter counts), a short training run
  of TransitUNet (`detach_locator`) and the AstroNet CNN with the project's own `train.run`, and a table of demo
  numbers next to the full-scale results (run 6 table, 5 seeds each).
- **Checked:** the whole notebook ran locally end to end at tiny scale (12 real light curves downloaded from MAST,
  1 epoch of 128 windows, CPU). Not yet run at its real demo scale (600 light curves, 8 epochs) on a GPU.
- **Decisions:** (1) demo scale that one person can rerun on a free GPU (sector 108, 600 stars, 8 epochs) instead of
  shipping the 3 GB dataset; (2) `max_nan_frac` 0.25 as the project's search models (sector 108 has daily gaps);
  (3) the notebook is generated by a script so it can be tested and diffed; (4) its markdown text is marked as a
  DRAFT for Adir to rewrite.
- **Alternatives:** a notebook that loads the private Kaggle dataset (not public, so a grader cannot run it);
  hand-written .ipynb (hard to review in git, no tests); a smaller sample of 300 (only ~70 empty test windows).
- **To review:** whether the course wants the network code itself inside the notebook (now it is imported from
  the package and printed); rewrite the text cells in your own words; the demo numbers will be noisy, the full
  table is the evidence.

## 2026-12-15 (daily task, run 09:10): why search 2 stopped, and what was changed
- **What happened:** search 2 (pushed 14 Dec 14:29 local) first met an old dataset version (20:04 UTC, 1 s), was
  pushed again, ran at 21:40 UTC and stopped after 80 s: "models.zip not found". Kaggle had unzipped the models
  correctly; the notebook's `find_models_dir` looked for a folder called exactly `cf_f0_s0`, and the new models are
  called `cf_inv_f0_s0` ... That name was written into the notebook when only the old models existed.
- **Fix:** it now takes any `<folder>/<run name>/model.pt` and refuses if it finds two model folders. Before pushing
  again, the real notebook code was run on this PC on 150 light curves with the uploaded models (all 15 loaded, all
  three variants searched). New tests for both names. 0.19 GPU h were lost in the two stopped runs, and ~19 h of time.
- **Same mistake found in two more places:** the check "run name and config.json agree on the fold" silently skipped
  `cf_inv` names (the leakage guard itself uses config.json, and all 15 folds were checked by hand: they agree), and
  the search report would have put all 15 models in one fold called "inv". Both fixed, with tests.
- **Also:** the report's score grid stopped at 0.95, so a cut above that would have been reported as "none"; it now
  goes to 0.999. `scripts/20_search_local.py` runs the same search on the CPU (estimated ~3 h from 150 light curves;
  a full run was started as insurance and stopped when Kaggle finished first, so it has never run to the end).
- **To review:** be able to explain the leakage guard: a clean star is only scored by the 3 models that never
  trained on it.

## 2026-12-15 (daily task, run 09:10): course notebook part 2 (search, a known planet, vetting)
- **Built:** sections 8-11 of `notebooks/transit_hunter.ipynb`: search whole test light curves (as observed, flipped,
  with one injected transit), the confirmed planet TOI-672 b, light-curve vetting, limits. Helpers in `demo.py`.
- **Checked at real demo scale on this PC's CPU** (505 light curves; about 10 minutes of training): TransitUNet finds
  0.667 of the findable test transits at 1% false alarms, the box search 0.357; whole-light-curve search recovers 29 of
  34 injected transits with SNR >= 7; 27 of those 29 pass vetting, against 60 of 272 flipped false alarms; 5 dips of
  TOI-672 b found without knowing the period (6 transits fall on data). One run, one seed, 76 test stars: noisy.
  Not yet run on Colab / Kaggle by a person.
- **Honest limit, written in the notebook:** the AstroNet CNN hardly learns in 8 demo epochs (findable recall 0.048), so
  the demo must not be used to compare the networks; at full scale it is only ~4 points behind (0.867 vs 0.906).
- **Fix:** the star picker stopped after 20 catalogue queries with 505 of the 600 stars; it may now use 40.
- **To review:** rewrite the text cells in your own words; try the notebook once in Colab.

## 2026-12-15 (daily task, run 09:10): search 2 result; score cut 0.96
- **Result** (`results/search_2026-12-15.md`; 26 GPU min, all 17,284 light curves): on clean stars, flipped (noise)
  events at score >= 0.9 fell from 3,230 (search 1) to 314; real events 174 -> 130. Injected planets recovered
  (clean, SNR 7-10 / 10-15 / 15-25 / > 25): 0.899 / 0.959 / 0.942 / 0.973, practically as before.
- **Decision:** cut = 0.96 for all stars. It is Adir's rule (lowest score with <= 0.01 flipped events per light curve):
  0.96 on clean stars, 0.95 on the others; the stricter one is used for both. Price: at that cut 0.67 of the findable
  injected planets on clean stars keep a high enough score (0.71 on the others).
- **Honest reading:** after the light-curve checks, 92 flipped events still pass against 40 real ones (2.3x; 2.7x on clean
  stars with no strong bump). So as a GROUP the surviving events are not a detection; each one has to be proven alone.
- **Alternatives:** a lower cut (more planets, far more noise); a stricter one (0.97+: fewer of both).
- **To review:** why a cut that keeps noise at 1% of light curves still leaves more noise than candidates (17,284 light
  curves x 0.008 = 140 noise events; new planets are rarer than that).

## 2026-12-15 (daily task, run 09:10): three new vetting checks, each found by looking at the dips
- **1. Many stars at once** (`bursts.py`, flag `many_stars_at_once`): five candidates on different stars of one sector dipped
  within hours of each other. Up to 82 of 2,422 stars dip at the same moment (usual: 11): the spacecraft, not planets.
  Flag = at least 10 other stars and 4x the sector's usual number. The threshold was set after seeing that the
  candidates split into two groups (<= 2.8x and >= 5.2x). Cost: 1.6% of recovered injected planets.
- **2. Known planet next door** (`exofop.py`, flag `blend_of_known_object`): two stars showed dips that repeat, a textbook
  "new planet". Both were known planets on a NEIGHBOURING star (TOI-277.01 at 17 arcseconds, TOI-815.01 at 6), whose
  light falls in the same pixels. The old ExoFOP check only looked at the star itself, and the centroid test cannot
  separate stars closer than one pixel (21 arcseconds). Now all catalogued stars within 126 arcseconds are checked.
- **3. Does the dip repeat?** (`repeats.py`, `scripts/21_repeat_check.py`, `results/repeats_search_2026-12-15_2026-12-15.md`):
  tries every period and compares with random start times on the same star. Controls: 10 of 17 known planets repeat at
  p <= 0.01, but so do 3 of 92 flipped noise events (1 expected), so it supports a case, it does not prove one.
  Information only, not a flag. 1 of the 25 candidates passes p <= 0.01: no more than the noise rate.
- **Result:** 173 events above the cut -> 39 known, 29 on eclipsing binaries, 80 failed a check, **25 candidates on 23 stars**.
- **Looked at by eye:** light curves of all; 9 stars judged so far (8 pixel sheets, 1 from its light curve): 1 keep (a clean single dip, on its star), 2 unclear,
  6 rejected (background changes, a saturated neighbour, an uncatalogued eclipsing binary, one dip clearly on another
  star). Notes: `by_eye_2026-12-15.csv` (private). The other 14 stars still need their sheets read.
- **Weakness found:** the centroid test says "too weak to measure" when a bright pixel at the edge of the stamp varies more than
  the real spot, even when the spot is 30 sigma in the noise-scaled image. To fix next: search in the noise-scaled image.
- **To review:** be able to explain blending (one TESS pixel = 21 arcseconds) and why a repeating dip is not yet a planet.

## 2026-12-15 (daily task, run 09:10): run 10 = ablations of the chosen detector, with several seeds
- **Decision:** 15 short trainings (~4.5 GPU h): no transformer (5 seeds), no redraw-the-dip loss (5), no synthetic flares / spots /
  time reversal (4), and the chosen detector once more with today's code (1), against `unet_detloc_s0-4` (0.906).
- **Why:** the first ablations had one seed each and used the old model; the spread between seeds is ~0.02, as big as the
  effects. The transformer, the main custom part of the architecture, was never tested alone.
- **Code:** `n_layers: 0` now means "no transformer" (it crashed before).
- **Alternatives:** an idle GPU; more search variants (not useful before the candidates are read).
- **To review:** if the plain U-Net does as well, the report must say so.

## 2026-12-15 (daily task, run 12:00): centroid test looks for the spot in the noise-scaled image
- **Decision:** the place of the missing light is now the spot that stands out most from ITS OWN noise (3x3 box / scatter of
  the same box in 40 control images), not the brightest pixel. Also: a place known to worse than 1 pixel is "weak", not
  "on target" (an asteroid crossing a stamp had been called on target with a 1.5 pixel error bar).
- **Why:** a flickering bright star at the stamp edge won over real spots (found by eye this morning).
- **Evidence** (`results/centroid_known_2026-12-15.md`, 2,553 dips of known objects): no earlier verdict changed, 19 more dips can
  be measured; confirmed planets 228 on target, 1 wrongly off target (0.4%; before 0 of 220). At random times without a
  known dip, 2.3% of 976 tests gave a verdict and 1.5% said "off target" (before the 1-pixel limit).
- **To review:** why looking for the maximum over 121 pixels makes noise peaks more likely, and why 5 sigma is still fine.

## 2026-12-15 (daily task, run 12:00): name the star that made the dip (Gaia)
- **Decision:** new step `source_star.py` + `scripts/22_source_star.py`, part of `15_candidate_table.py --centroid`. It turns the
  spot into a sky position and compares it with every Gaia star nearby (moved by its proper motion). New flag
  `source_other_star`: our star is more than 3 error bars away AND another star fits in place and brightness -> rejected.
  Cautions only: `source_ambiguous` (our star and another both fit), `gaia_eb_possible` (a fitting star is in Gaia's
  eclipsing-binary catalogue).
- **Evidence** (`results/source_star_known_2026-12-15.md`): of 315 confirmed-planet dips none was given to another star; our
  star was accepted in 98.1%. Caution: those planets sit in emptier sky than many candidates, so in crowded fields
  up to ~2% could be lost.
- **Honest note:** the flag was built after seeing the candidates; its limit (3 error bars) is the one the centroid test already
  had, and it was accepted on the planets, not on the candidates.
- **Alternatives:** lowering the centroid test's 1-pixel limit (would cost planets); TRICERATOPS (a probability model; still
  planned, only for what survives).
- **Result:** candidates 25 dips on 23 stars -> **18 dips on 17 stars**.
- **To review:** a TESS pixel is 21 arcseconds, the error bar here ~4; stars closer than ~12 cannot be separated by TESS.

## 2026-12-15 (daily task, run 12:00): all 24 candidate stars judged by eye; the other sectors decide
- **Result: 1 keep, 4 unclear, 19 rejected** (private: `by_eye_2026-12-15.csv`; 24 = this morning's 23 + 1 that came back).
  Claude's judgement, not a measurement: Adir should look at the 5 remaining stars himself.
- **After the pixel images alone it was 3 keep.** Then `scripts/23_other_sectors.py` fetched light curves made from TESS's
  full-frame images (QLP, or TARS where QLP has none) of other sectors, back to 2018. Two of the three fell at once: both
  stars dim irregularly by 10-60% in other sectors. Probably "dippers": young stars whose own dust disc passes in front.
- **The lesson worth telling in the report:** one of the two looked perfect. The same 6-7% dip twice, 28.36 days apart, right
  size for a Jupiter, on the right star both times, no other stars dipping with it. The period predicted a dip in
  sector 38 (2021); there the star was dimming by up to 60% every few days. One sector is not enough to know a star.
- **Another one:** the same dip three times, every 20.26 days. But it lasts 5-6 hours, and at that period a star of 0.17 solar
  radii is crossed in ~2 hours. Two Sun-like background stars 4 and 8 arcseconds away fit: probably an eclipsing binary.
- **The one kept is not a discovery.** Noise still gives more passing dips (92 flipped) than real ones (40), and the star has a
  companion star 7.6 arcseconds away; either could be the source. Sector 95 has a similar dip (5.9 sigma) to check next.
- **Limit of the repeat test:** one single other dip can be paired with any start time, so its p-value only means something for
  two or more other dips; and dips at the edges of data gaps fooled it once (p = 0.01). Look at the pictures.
- **To review:** Kepler's third law argument (duration + star density -> shortest possible period); what a dipper is. Idea for the
  search itself: our training stars were only checked in sectors 99-108, so dippers are in the "clean" set.

## 2026-12-15 (daily task, run 12:00): run 10 stopped twice before training; fixed
- **What happened:** first on Kaggle's old copy of the dataset, then in the health check: a notebook test reads a file in results/
  that is not shipped to Kaggle (the same kind of mistake as on 8 Dec).
- **Decision:** leave that one test out of this job (`skip_tests` in job.yaml) instead of a second 3 GB upload today. For good:
  the test skips when the file is missing, `kaggle_sync_data.py` runs the packaged tests outside the repo BEFORE uploading
  and refuses to upload if they fail, and the notebook reports the names of failing tests.
- **To review:** nothing; run 10's plan is unchanged.

## 2026-12-15 (daily task, run 13:30): "dipper" check on every candidate, limit 5%
- **Decision:** new flag `dipper_star` (`dippers.py`, `scripts/25_dipper_check.py`, part of `15_candidate_table.py --centroid`): the star
  fades by 5% or more for 2% of the time in some TESS sector, loses light more than it gains (asymmetry M > 0.25, Cody et al. 2014)
  and fades at least twice as much as it brightens. Such a star's dips fail vetting.
- **Evidence:** control = 52 stars with confirmed planets, 328 sectors. My first limit was 3%: it flagged 4 of the 52, because giant
  planets with short periods dim a small star often. At 5%: 0 of 52. On the 24 stars already judged by eye it flags 5, all 5 rejected by
  eye before, including both dippers of this morning; the kept star and the 4 unclear ones pass.
- **Honest note:** the check was built after seeing those two dippers, and the limit was set on the same 52 planet stars that gave the
  "0 of 52". Neither number is an independent test.
- **Result:** search 2's candidates 18 dips on 17 stars -> **14 dips on 13 stars** (automatic list; by eye still 1 keep, 4 unclear).
- **To review:** why spots on a rotating star give M near 0 and dust gives a large M.

## 2026-12-15 (daily task, run 13:30): the kept candidate's second dip is on the star, but chance is not excluded
- **Done:** `scripts/24_cutout_dip.py` cuts the star out of TESS's full-frame images (MAST's TESScut service), so a dip in a sector
  without 2-minute data gets the same pixel test.
- **For the candidate:** the second dip is on the star (6.8 sigma, 0.21 +- 0.28 pixel away) and removes the same amount of light as
  the first (6.0 +- 0.9 and 7.3 +- 1.3 electrons per second). Several long periods fit all the data.
- **Against:** the same test at every other time of the two sectors finds 7 more spots on the star in about 375 windows, mostly near data
  gaps. With that many, a second dip can be chance. The companion star still fits too.
- **Decision:** it stays "keep", not more. The private notes have the numbers.
- **To review:** why the scan over all times matters more than the 6.8 sigma.

## 2026-12-15 (daily task, run 13:30): run 11 = the baseline gets the flipped-noise training too
- **Decision:** 5 seeds each of the detector and AstroNet, both with `p_neg_invert 0.25`, standard split (~3 GPU h). Written into job.yaml
  now; pushed after run 10 is collected.
- **Why:** only our model was trained with flipped noise, so comparing false alarms with the baseline would be unfair.
- **Alternatives:** another search variant (no open question it would answer yet); an idle GPU.
- **To review:** if AstroNet gains as much as our model, the improvement comes from the training data, not the architecture.

## 2026-12-15 (daily task, run 16:35): run 10's result, the chosen detector stays as it is
- **Decision:** keep TransitUNet + `detach_locator` unchanged, and say plainly in the report which parts are shown to help.
- **Evidence** (`results/model_results_2026-11-29.md`, "Update 15 Dec"; findable recall at 1% false alarms, reference 0.906): no transformer 0.886
  (seeds p = 0.010; drawing the test stars again -3.9 to +0.2 points), no redraw loss 0.913 (p = 0.25), no flares / spots / time reversal
  0.905 (p = 0.87). AstroNet's gap holds over test stars (-6.6 to -0.7 points).
- **Why not drop the redraw loss now:** nothing gained in detection, and all 15 search models and run 11 were trained with it. A change
  would mean training and searching again.
- **Alternatives:** retrain without the redraw loss (simpler, ~8 GPU h plus a new search); a wider plain U-Net with 1.6 M parameters, to
  separate attention from size (~1.4 GPU h, a good next run).
- **To review:** the proposal sells the physics decoder; be ready to explain that the redraw loss did not measurably help, and why a t-test over
  seeds and a draw over stars can disagree.

## 2026-12-15 (daily task, run 16:35): differences are also tested over the test stars
- **Decision:** `scripts/27_star_bootstrap.py` draws whole stars (and seeds) again; important model comparisons get this interval too.
- **Why:** every seed sees the same 1,184 test stars, so a seed test alone makes a difference look more certain than it is.
- **To review:** why whole stars are drawn and not single windows (windows of one star share its noise).

## 2026-12-15 (daily task, run 17:30): TRICERATOPS is information, not a filter
- **Decision:** new step `fpp.py` + `scripts/28_triceratops.py` (false-positive probability, FPP; Giacalone et al. 2021). Its result goes into the private
  notes. It never rejects or promotes a candidate.
- **Evidence** (`results/triceratops_known_2026-12-15.md`): one dip of each of 28 confirmed planets, period not given. Median FPP 0.24; only 1 of 28
  would count as validated, and 7 of the 10 planets bigger than 7 Earth radii get an FPP above 0.5. With one dip the tool cannot tell a giant
  planet from a small star. For binaries the control is weak: only 8 stars, and for 5 of them the star varies more than the dip is deep.
- **For the one kept star** (1 million draws, 5 repeats): planet on our star 22%, planet on its companion star 74%, planet on either 98.7-99.2%.
  This holds only IF the dip is real: noise is not one of the tool's explanations, and noise is our main worry.
- **Our limit:** its period statistics stop at 50 days; we allow up to 400, so long periods get the 50-day value.
- **Alternatives:** the paper's limits as a filter (would throw away real giant planets); not using the tool.
- **To review:** why FPP can be 0.76 although "it is a planet" is 99% likely (a planet on the OTHER star counts as false).

## 2026-12-15 (daily task, run 17:30): run 12 = attention or just size?
- **Decision:** 5 seeds of a plain U-Net without transformer but with wider channels, 1.571 M parameters against 1.586 M (~1.8 GPU h). Pushed by the first
  run after run 11 is collected.
- **Why:** without the transformer the detector lost about 2 points, but it was also a third smaller. The lecturer can ask which of the two it was.
- **Alternatives:** a dilated-convolution bottleneck (needs new code and an upload); more seeds of run 10 (does not answer the question).
- **To review:** about 0.906 means size explains it; about 0.886 means the transformer does. In between: say so.

## 2026-12-15 (daily task, run 19:45): run 11's result, flipped training is credited to the data, not the architecture
- **Decision:** the report compares the detector and AstroNet both trained with flipped noise (0.897 vs 0.851), and says that the drop in flipped false
  alarms comes from the training data. The search models stay as they are.
- **Evidence:** +4.6 points (over stars +2.5 to +7.1). Flipped noise that passes: detector 11.2% -> 2.1%, AstroNet 8.8% -> 2.9%.
- **Side effect found:** flare false alarms rise with flipped training (0.88% -> 1.32% of flare windows). The search's vetting has its own flare-shape
  checks, so nothing is changed now.
- **Alternatives:** a smaller share of flipped windows (0.1) to lower the price; not worth a new search now.
- **To review:** why a fair comparison needs the same training data for both, and why a better training set is a contribution of its own.

## 2026-12-15 (daily task, run 21:15): run 12's result, the transformer stays
- **Decision:** the transformer stays in the detector, and the report may say that its gain does not come from a bigger network.
- **Evidence:** plain U-Net of the same size 0.888, small plain U-Net 0.886, full model 0.906 (findable recall at 1% false alarms); overlap score
  0.891 / 0.892 / 0.931. Over test stars the 2-point detection gain is -3.8 to +0.5 for the same-size network, so write "probably" for detection.
- **Alternatives:** more seeds; they would not help much, because the uncertainty now comes mostly from the 501 clear dips in the test set.
- **To review:** be able to explain what attention does here (each of the 64 time pieces can look at all the others) and why the same-size test was needed.

## 2026-12-15 (daily task, run 21:30): the matching second dip of the kept candidate is not evidence
- **Decision:** the kept star stays "keep, to check" because of its first dip only. Its second dip, and the orbital periods worked out from the
  pair, are no longer used as an argument. Any future "duo" needs this chance number next to it.
- **Evidence** (`results/second_dip_chance_2026-12-15.md`): 199 ordinary stars of similar brightness got an imaginary first dip of the same length and
  strength. With 5 other sectors, 33% of stars show a "matching" dip by chance, 17% one as strong as the candidate's (counted per
  star); spreading the matches over all sectors gives 42% and 24%.
- **Limits:** the control dips had no pixel test (the candidate's passed one), so the true chance is somewhat lower. The rule (5 sigma, 2 errors)
  was written after seeing the candidate's dip. 90 sector downloads timed out.
- **Alternatives:** run the pixel test on the ~100 control matches (5 minutes each, about 9 hours); drop the star now.
- **To review:** why "6.8 sigma and on the star" can still be chance: there are hundreds of places to look, and TESS noise is not random hiss.

## 2026-12-15 (daily task, run 21:30): course notebook checked on a real GPU, 40 epochs instead of 8
- **Decision:** new Kaggle job `notebook`: only the .ipynb in an empty folder; the notebook clones, installs, downloads and trains by itself.
  The public notebook now trains 40 epochs of 8,000 windows.
- **Evidence:** run 13 (8 epochs): all 15 code cells ran, 8 minutes, but AstroNet stayed at chance level (loss 0.693, findable recall 0.00). Run 14 (40
  epochs): 7 minutes, AstroNet 0.50, our detector 0.64, box search 0.14. Run 15b (the public version, same settings and seed): all cells ran, detector
  0.64 again, but AstroNet only 0.07: it stayed at chance level. So 40 epochs do NOT make the baseline learn reliably; whether it starts is luck
  (GPU arithmetic differs slightly each time). The notebook now says so. At full scale all 5 seeds learned, so the main comparison is not affected.
- **Next test (run 16):** AstroNet in the notebook with learning rate 0.001 and 0.0003, 4 seeds each; take 0.0003 if it learns more often.
- **Honest note:** one training each and 84 test stars; the notebook says that the gap between the two networks is not reliable at this size.
- **Alternatives:** more stars (longer download); keeping 8 epochs with an excuse in the text.
- **To review:** open the notebook on Colab yourself once; so far only Kaggle was tested.

## 2026-12-15 (daily task, run 21:30): line ends no longer change a job's fingerprint
- **What I saw:** git on Windows rewrites line ends when it checks files out. The fingerprint that decides "is this job new?" counted those bytes, so
  an unchanged job could have been pushed and paid for again. It has not happened as far as I can see. Fixed, with a test.

## 2026-12-16 (daily task, run 01:30): why AstroNet gets stuck, and a stronger baseline test (run 17)
- **What I found:** run 16 says a lower learning rate does not help: 1 of 4 trainings learned at 0.001 and 1 of 4 at 0.0003 (one of those two only
  weakly, 0.25 on the test stars). The cause is the start: with PyTorch's standard starting weights the difference between two windows shrinks to about
  0.00001 on its way through the untrained network, so it gives every window the same answer.
- **Decision 1:** two OFF-by-default switches in `AstroNetCNN`: He starting weights (`init="he"`) and batch normalization (`norm=True`). The course notebook
  uses He weights, because they leave the network itself as published.
- **Evidence** (`scripts/31_astronet_start.py`, 457 light curves of sector 108, CPU, 40 epochs): training leaves the coin-toss loss after 4-8 epochs or never (1 of 4) with
  the standard start, after 2-3 with He, after 1-2 with batch normalization. Findable recall on 23 test dips: standard
  0.61 / 0.00 / 0.74 / 0.48, He 0.61 / 0.57 / 0.61 / 0.61, normalization 0.61 / 0.70 / 0.52 / 0.57. So they make the start reliable; they do not clearly make the result better.
- **Decision 2 (run 17, ~3 GPU h):** both variants at full scale, 5 seeds each, same training as run 11. If one is better than 0.851, it becomes the baseline
  of the report, also if our lead of 4.6 points shrinks. **Run 18** then tests the notebook on the GPU with 4 seeds.
- **Alternatives:** only fix the notebook and keep the old baseline; that would leave the question "was your baseline weak?" open.
- **To review:** why a signal can vanish in a deep network, and why comparing with the strongest baseline is the honest choice.

## 2026-12-16 (daily task, run 01:30): VSX, the list of known variable stars, is part of the vetting
- **Decision:** a star that VSX lists as an eclipsing binary is rejected (flag `vsx_eclipsing`). A listed young star, or an eclipsing binary within
  3 TESS pixels, is only a caution.
- **Evidence:** 0 of 52 stars with confirmed planets are rejected; 5 of 27 known eclipsing binaries are in VSX as such (`results/vsx_known_2026-12-16.md`). On
  search 2 nothing changes: still 14 dips on 13 stars. One of the two "dippers" found on 15 Dec is listed as a young star, which supports that reading. The
  eclipsing neighbour of one unclear star is the same Gaia entry we already knew, so it is not new evidence.
- **To review:** why "not in VSX" proves nothing.

## 2026-12-16 (daily task, run 01:30): how many planets should we have found? Keep the 0.96 cut, search more sectors
- **Evidence** (`results/expected_yield_2026-12-16.md`): with planets as common as around Kepler's M dwarfs, search 2 should find 3.9 (3.4-4.4) planets up to
  4 Earth radii that crossed their star once or twice, at the 0.96 cut. 2 already known planets or candidates are among the ones it found, so about 2 new ones were possible; we have one
  star that looks good and 4 unclear. At a cut of 0.9: 5.8 expected, 5 known. So a lower cut mainly brings back planets that are already known, plus noise.
- **Decision 1:** the cut stays at 0.96.
- **Decision 2:** the way to more candidates is more light curves. I started to download the M dwarfs of sectors 89-98 (the ten sectors before ours; about 1,600-2,500
  stars each) into folders of their own. The trained models, folds and star list do not change. This widens the sample Adir chose on 25 Nov (99-108); the main
  results of the report stay on 99-108.
- **Limits:** bigger planets and periods above 200 days are not counted; the known planets are a lucky sample, because TESS often watches a star *because* a planet is
  suspected; the numbers are small (2 against 3.9).
- **Alternatives:** stop searching and write; lower the cut.
- **To review:** Adir may prefer to keep the sample at 99-108 only: say so and the older sectors are dropped. Be able to explain the three factors
  (how common, does it cross while we watch, do we find it).

## 2026-12-16 (daily task, run 01:30): sector 109 searched
- Sector 109 was published after our star list was made. 404 M dwarfs, searched on the CPU in 5 minutes with search 2's models, rules and cut. 19 events: 7 known
  planets or candidates, 9 on known eclipsing binaries, 3 fail a check, **0 new candidates** (about 0.1 expected).

## 2026-12-16 (daily task, run 01:30): the Kaggle watcher notices a job that stops at once
- Run 17 stopped after 2 seconds because Kaggle still gave it the old copy of the dataset. The watcher saw "complete" but waited 20 minutes, because that word can
  also belong to the previous job. It now asks the job's own summary straight away (1 test).

## 2026-12-16 (daily task, run 05:30): run 17's result, the report's baseline is AstroNet with batch normalization
- **Decision:** the report's headline comparison is our detector (0.897) against the strongest AstroNet, the one with batch normalization (0.862): a lead of **3.6 points** (1.4 to
  5.7 when the test stars are drawn again), not 4.6.
- **Evidence** (5 seeds each, flipped noise in training): findable recall on the test stars 0.851 standard, 0.854 He weights, 0.862 batch norm. On the validation stars the order is the
  other way round (0.873, 0.872, 0.866), so the three are equal within the noise. The baseline was not weak because of its start.
- **Why batch norm then:** picking the rival with the best *test* score is the choice that is hardest on ourselves. For our own model this would be cheating; for the rival it only makes our claim
  more careful.
- **Correction:** on 15 Dec I wrote that our detector rejects flipped noise slightly better. The cured AstroNets reach the same level (1.9-2.1%) and pass slightly fewer flares.
  Our advantage is finding faint dips (SNR 6-8: 62% against 45%), nothing else.
- **Alternatives:** keep the standard AstroNet (bigger lead, weaker argument); train the cured versions without flipped noise too (1.5 GPU h per version, would not change the claim).
- **The notebook** keeps He weights in its own small training (the network stays as published, and it starts every time) and shows all three versions in the full-scale table.
- **To review:** why choosing your own model by its test score is wrong, and what the figure "found by strength of the dip" shows.

## 2026-12-16 (daily task, run 05:30): notebook gets "challenges" and "future work" sections (draft)
- The course asks for an analysis of challenges and future work; the notebook had four short bullet points. It now has a draft of both, only with numbers from the results
  files, and a figure that compares the three methods by strength of the dip. **To review:** rewrite in your own words; say which challenge mattered most to you.

## 2026-12-16 (daily task, run 05:30): run 18 gets a 1-hour limit
- 23.9 of the 25 GPU hours of this week are used. The script counts a job's full time limit before it starts, and 2 hours did not fit. The same kind of job took 0.4 h, so the limit is now
  1 h. The weekly cap itself is unchanged. The next week starts Saturday 19 Dec.

## 2026-12-16 (daily task, run 05:30): pairs of weaker dips do not help
- **Idea:** a planet that crossed twice leaves two matching dips. Two weak ones that match could count as much as one strong one, so planets below the 0.96 cut might come back.
- **Rule, fixed before the final numbers:** both dips score >= 0.7, depths within 25%, lengths within 20%, both pass the light-curve checks; useful only if at least twice as many real
  stars as flipped ones have such a pair with no dip above the cut. (I had seen the counts before the checks, 19 real stars against 29 flipped, when I wrote the rule.)
- **Result** (`results/weak_pairs_2026-12-16.md`, search 2): 4 real stars against 14 flipped. Noise makes more matching pairs than the sky does. **Not used**; nobody looks at those 4 stars.
- **Next:** the same script on both searches together (sectors 89-98 and 99-108) when the new one is finished. The gap between two dips can then be much longer.
- **To review:** why matching is not proof: with thousands of weak noise dips, some match by chance (same lesson as the second dip of the kept star).

## 2026-12-16 (daily task, run 05:30): sectors 89-98 are being searched on this PC
- 14,811 light curves of 9,125 stars (2,048 light curves belong to stars the models trained on: those are scored only by the 3 models that never saw them). Same models, event rules and cut
  (0.96) as search 2. About 4 hours on the CPU, because this week's GPU budget is used up. It can be stopped and continued after each of its three passes (real, flipped, injected).

## 2026-12-16 (daily task, run 05:30): run 18, the notebook is checked with He weights
- All 15 cells of the public notebook ran on a Kaggle GPU in 16 minutes (four AstroNet trainings instead of one). AstroNet learned in 4 of 4 trainings (0.50-0.68). He weights stay.
- **To review:** in this small demo AstroNet can beat our network (0.68 against 0.64 in one of four trainings). The demo has too few stars to compare them; the notebook says so.

## 2026-12-16 (daily task, run 09:30): passing asteroids make fake transits; a new check removes them
- **What I saw:** on the pixel pictures of the 18 dips that survived in sectors 89-98, about ten showed the same thing: a bright streak somewhere in the small image, and the same
  amount of light missing in all other pixels, also in empty ones. My reading: an asteroid drifts through the star's image, the telescope's software measures it as sky
  background and subtracts too much light everywhere. The star seems to dim for a few hours.
- **Decision:** new check `background.py` (flag `background_jump`): which part of the dip is also missing in the EMPTY pixels around the star? Rejected if at least half, and if the
  background change itself is at least 5 sigma. It runs inside `15_candidate_table.py --centroid`.
- **Evidence:** 0 of 1,191 dips of confirmed planets are flagged (`results/background_known_2026-12-16.md`). Among the dips that had passed the light-curve and catalogue checks it flags 22 of 35 in
  sectors 89-98 and 7 of 40 in sectors 99-108. Independent check: 19 of these 29 stars lie within 15 degrees of the ecliptic (the plane where asteroids are), against 5 of the 40 stars
  that pass (p = 7e-6; `results/background_ecliptic_2026-12-16.md`).
- **Honest note:** I wrote the limits (half, 5 sigma) before running the test, but after seeing the pictures that gave me the idea. The planets are the independent test. No asteroid was identified by name.
- **Effect:** main search 14 -> 11 candidate dips (10 stars). The three removed had already been rejected by eye, so the five open stars (1 good, 4 unclear) stay. Sectors 89-98: 18 -> 8 dips.
- **Why it matters:** the flipped light curves cannot show this noise, because an asteroid only makes dips. So our noise test is too kind near the ecliptic.
- **Also fixed:** an event that failed two pixel checks at once was left out of the "real before the pixel test" count (main search: 39 -> 40).
- **Alternatives:** only reject by eye (slow, not repeatable); leave out all stars near the ecliptic (loses real planets).
- **To review:** look at one of the pictures in `results/candidates/search_2026-12-16_older/sheets_candidates/` and be able to explain why a brighter sky makes the star look fainter.

## 2026-12-16 (daily task, run 09:30): sectors 89-98: cut 0.97, no good new candidate
- **Decision 1:** the score cut for this search is 0.97, not the 0.96 I wrote down in the night. Your rule of 13 Dec is "at most 0.01 flipped events per light curve"; here 0.96 gives 0.014 and 0.97 gives 0.009.
  Sectors 91, 97 and 98 are noisier than the others.
- **Result:** 153 dips on 84 stars -> 8 pass all automatic checks (one on a star with a known candidate). By eye and in other sectors: 7 rejected, 1 unclear, **0 good**.
- **A known candidate is not a planet:** the strongest dip (4.5% deep) is on a star that another team listed as a single-transit candidate. All sectors together show eclipses of 11% and 4.5% in turn: two stars
  that orbit each other every 138.2 days (69.1 is not ruled out). This is useful for ExoFOP, but nothing was sent.
- **Decision 2:** `10_search_report.py --events-only` writes the event list before the injected run is finished, so the vetting did not have to wait. The search report and the expected number of
  planets for these sectors come when that run is done.
- **To review:** Adir decides if and when to tell ExoFOP about that binary star (private note in `by_eye_2026-12-16.csv`).

## 2026-12-16 (daily task, run 09:30): pairs of weaker dips, both searches together: dropped for good
- 6 real stars against 25 flipped ones (`results/weak_pairs_2026-12-16_both.md`), same rule as before. Not used.

## 2026-12-16 (daily task, run 09:30): first draft of the video script
- `docs/VIDEO_SCRIPT_DRAFT.md`: eight parts, about 9 minutes of text plus the parts only Adir can say, with the source file of every number. In simple English; the deck's speaker notes are in Hebrew, so
  the language is open. **To review:** rewrite it in your own words; choose the language.

## 2026-12-16 (11:30): sectors 89-98, the score cut stays 0.97
- **Decision:** keep the cut at 0.97 and don't look at weaker dips of this search.
- **Alternatives:** lower it to 0.9, where 11.8 instead of 6.6 planets with one or two transits are expected.
- **Why:** at 0.9 there are 565 events in the real light curves and 551 in the flipped ones, so almost everything added is noise; at 0.97 it is 133 flipped events in 14,811 light curves (0.009, inside
  Adir's 0.01 rule). Numbers: `results/search_2026-12-16_older.md`, `results/expected_yield_2026-12-16_older.md`.
- **Is the yield plausible?** 6.6 expected, 3 known ones found plus 1 unclear star. If 6.6 is right, 3 or fewer happens by chance in 11% of cases, 4 or fewer in 21%. So the search may find a bit less than
  calculated, but this is no proof. Likely reasons the estimate is too high: the pixel, background and catalogue checks are not in it, and the pass rate of the checks below SNR 7 was not measured.
- **Checked:** the noise is 2.75 times lower than in the main search (5.8 against 16 parts per thousand). Real: these stars are brighter (median Tmag 13.3 against 14.2), and the 2,287 stars in both have the
  same noise (median ratio 0.96).
- **To review:** why more expected planets does not mean a lower cut is better.

## 2026-12-16 (daily task, run 13:30): tested on real known single transits; no lead over AstroNet there
- **Why:** all our numbers came from artificial transits. The plan always had "recover known single-transit TOIs", and it was never done.
- **Set-up:** every TOI (official TESS candidate) with one known transit or a period of at least 27 days, not rejected by follow-up, not in our training: 455. 354 have 2-minute data, 318 fall in
  a searchable window, 272 are clear (strength >= 7 from the catalogue depth). One transit per TOI; 5 TransitUNets, 5 batch-norm AstroNets, box search.
- **Result** (`results/known_single_transits_2026-12-16.md`): transits up to 9.2 hours: TransitUNet 79.5%, AstroNet 83.3%, box search 36.4% at the threshold that 1% of upside-down windows pass.
  TransitUNet against AstroNet: -3.8 points (-11.2 to +6.4). Longer transits: 17%, 28%, 45%.
- **Decision 1:** the report must say both: a lead of 3.6 points on artificial transits of M dwarfs, and no measurable lead on real transits of mostly Sun-like stars. Notebook and
  video draft changed.
- **Honest note:** I fixed the rules before any score. The main rule (1% of these stars' other windows as false alarms) gave 56.5% against 60.8% and turned out to be poor: three stars have strong dips
  that the catalogue does not list, and those set the threshold. The upside-down threshold and the 9.2-hour split were added after seeing that. The first table stays in the report. The conclusion is the same with both.
- **Decision 2:** run 19, training with longer transits (`p_wide_rho` 0.3: 30% of the training transits get the length they would have around a less dense star), detector and AstroNet, 5 seeds each.
  **Rule:** it becomes the recommended training only if more real transits above 9.2 hours are found AND the M dwarf recall falls by at most 1 point. The finished searches are not repeated.
- **Alternatives:** leave the test out (hides a weakness); test only on M dwarfs (17 clear transits, too few to say anything).
- **To review:** why a model can win on its own test set and not elsewhere (the training and test transits come from the same recipe), and why transits of bigger stars last longer.

## 2026-12-16 (daily task, run 17:30): a second look at half the time resolution finds the long transits; not used for M dwarfs
- **Why:** the networks miss most real transits above 9.2 hours. Run 19 (new training) has to wait for Saturday's GPU hours; this needs no training.
- **Idea:** average the points in pairs. A 14-hour transit then looks like a 7-hour one. Same total number of false alarms: half for the normal look, half for the second one.
- **Result** (`results/two_scales_2026-12-16.md`): long real transits 17% -> 50% (gain 33 points, 16 to 49); AstroNet 28% -> 57%. Artificial transits of M dwarfs: 85.9% -> 83.0% (-2.9 points, -8.1 to -0.2).
- **Decision:** the rule, written before any score, allowed a loss of at most 1 point on M dwarfs. So the M dwarf search stays as it is. The report names the second look as the simple cure for bigger stars.
- **Alternatives:** use it anyway (more long transits, but M dwarfs hardly have any: 9 of 502); give the second look less than half of the budget (not tried: choosing the split after seeing the result would be unfair).
- **Also tried:** TransitUNet and AstroNet together: no better than two copies of one of them, dropped.
- **To review:** why averaging two points helps a network that was never trained on long transits, and why a second look costs something.

## 2026-12-16 (daily task, run 17:30): draft slides for the video, new README
- **Decision:** the video gets its own deck, `presentation/video_DRAFT.html` (15 slides), in the look of the proposal deck. It is built by a script from the numbers in the code and the results, and the speaker
  notes are taken from the script draft, so slides, script and results cannot drift apart unnoticed.
- The slides also show what went wrong and that there is no lead on real transits. No candidate star is named.
- The README still described the project of November ("the notebook will live here") and called only the infrastructure AI-written. It now has the results with both sides, and says that Claude wrote the code
  and ran most experiments.
- **To review:** everything on the slides is a draft: change the order, the words and the language (the notes are in simple English).

## 2026-12-16 (daily task, run 21:30): five networks together, and what a score means
- **Why:** the plan always had "ensemble" and "calibration" (are the probabilities honest?). Both were only done for the first model of November, not for the final detector.
- **Result 1** (`results/calibration_2026-12-16.md`): five TransitUNets voting together find no more than one (0.0 points, -0.5 to +1.5); five AstroNets gain 1.4 points (0.2 to 3.0). Between the two
  groups of five our lead is 2.2 points (0.2 to 4.6).
- **Decision 1:** the report's main number stays one network against one network (3.6 points), as fixed before this test. The 2.2 points are written next to it everywhere (notebook, README, video draft).
- **Alternatives:** leave the 2.2 out (hides a weakness, and our own search uses groups of networks); make it the main number (changing the measure after seeing the result).
- **Result 2:** the probabilities are close to honest but do not pass the strict rule written beforehand (error 0.024, luck explains at most 0.021). AstroNet's pass. High scores are right: 99% said, 98% true.
- **Decision 2:** nothing is changed in the search. Its score limit comes from upside-down light curves, not from the probability.
- **Result 3:** a score of 0.96 does not mean "96% planet". In the test every second window has a transit, in the sky about 1 in 170. One window with 0.96 is then worth about 13%, less for small planets.
  On the clean stars noise alone is expected to give about 80 (22 to 210) scores that high; the search has 39.
- **Honest note:** the 1-in-170 rate is an estimate (345 expected transits of planets that cross once or twice, 56,500 windows). The figure first showed bins with 1 to 10 windows; I left those out of the picture, they
  are still in the table.
- **To review:** why the same network output means something else when planets are rare (like a medical test for a rare disease). This is worth a minute in the video.

## 2026-12-16 (daily task, run 21:30): Adir's two answers from today, written into the hand-over
- There is no oral exam, only the video: "to review" notes are now about what he says in the video. The rules about showing the use of AI stay.
- The eclipsing binary: Adir will tell ExoFOP himself, around February 2027. The daily task reminds him then and sends nothing.

## 2026-12-17 (daily task, run 01:30): does the transformer use the context? Yes, shown with a control
- **Why:** the reason given for the transformer is "one dip has no second dip to compare with, so the network must look at the whole window". The ablation only showed that it helps a little, not why.
- **Test** (`scripts/41_context_use.py`, `results/context_use_2026-12-17.md`, no training): everything farther than 12 hours from the dip is put in random order. Rules were written first.
- **First result:** all networks lost 16 to 36 points, TransitUNet most. All three rules passed.
- **Decision 1:** not to believe this yet. The cut at 12 hours is something no network saw in training. I added a control: the far part is only reversed in time (same cut, the star's waves stay).
- **Result with the control:** the equally big network without transformer (-0.3 points) and AstroNet (+2.2) lose no more from random order than from the control; TransitUNet does (+10.3, range 3.8 to 19.2; final
  training +23.2, range 16.0 to 29.6).
- **Decision 2:** the report gives only the part beyond the control: 10 points for TransitUNet, nothing measurable without transformer. It does not say that our lead over AstroNet comes from this.
- **Alternatives:** showing attention maps (pretty, but they do not show what the network needs); reporting the 32 to 36 points (too big, mostly the cut).
- **Missed dips:** 51 of 501 clear dips are missed, 48 of them by AstroNet too; mostly bad luck: noise left 80% of the depth (found ones: 100%), and points are missing more often.
- **Decision 3:** no new training with gentler cleaning. I first wrote that better cleaning might help more than a better network, then measured it: cleaning removes 4% of a dip (8% of the missed ones), and a running
  median of 3 or 4 days would give back only 1 to 4 points of depth.
- **Honest note:** the control came after the first scores, so it was not planned; it made the claim smaller.
- **To review:** why a control is needed whenever a network sees changed data; a good minute for the video.

## 2026-12-17 (daily task, run 05:30): the physics head could not know the planet's size; cause found, cure tested
- **Why:** the physics head is the custom part of our network, but its numbers were only checked on artificial transits, and never against a simple fit.
- **Test** (`scripts/42_physics_head_check.py`, `results/physics_head_2026-12-17.md`; rules written first): 501 artificial and 217 real transits up to 9.2 hours. Duration error 6.9% / 9.8%, mid-time 6 / 7 minutes:
  fine. Depth: 51% / 446% (real dips 5.5 times too deep), on artificial transits not better than a constant.
- **Cause:** we divide every light curve by its noise before the network sees it, and the head is never told the noise. The same picture can be a small planet on a quiet star or a big one on a noisy star.
- **Cure** (`depth_in_noise` in `model.py`, off by default): the head names the depth in units of the noise; the known noise turns it into Rp/Rs. Test with only the head trained again, the old version as control
  (`scripts/43_physics_head_repair.py`): depth error 46% -> 10.5% (artificial), 653% -> 14.5% (real); duration unchanged.
- **Decision 1:** run 20 trains the whole network with the cure, with and without the redraw loss, 5 seeds each, after run 19. The old result "the redraw loss brings nothing" was measured with the faulty head.
- **Decision 2:** nothing is searched or vetted again: planet sizes always came from the trapezoid fit, never from the head.
- **Decision 3:** the report says openly that a simple fit is as good as the head for real transits (duration 7.2% against 9.8%).
- **Alternatives:** giving the noise as an extra input (also helps, but 25.8% on real stars: it must learn the conversion); dropping the size output (simpler, but the physics decoder is Adir's choice and can be repaired).
- **To review:** why dividing by the noise helps detection but hides the size; why the artificial test set did not make this obvious (its "30% error" looked acceptable, and nobody compared it with a constant guess).

## 2026-12-17 (daily task, run 09:30): size and period from one dip, tested on real planets
- **Why:** for each candidate we must say how big it would be and which period is likely. The vetting only had a lower limit for the period, and nobody had checked such estimates on real planets.
- **Method** (`src/transit_hunter/single_period.py`): a physical transit is fitted to the dip. The length of the dip and the star's density give the period (slower planet = wider orbit). Periods are dropped if
  they need a dip at a time when TESS looked and saw none. Rules were written before any number was seen.
- **First result** (`scripts/44_period_from_one_dip.py`, `results/period_from_one_dip_2026-12-17.md`): rule 1 failed. Only 45% of the listed periods were in the 68% range.
- **Cause:** many listed periods are not periods, but the time between two dips that TESS happened to see. For 11 of 69 planets the listed value is 2 to 58 times the published period.
- **Decision 1:** the same test again with published periods (NASA Exoplanet Archive): 73% in the 68% range, 95% in the 95% range, 64 planets. Typical error a factor 1.25 (constant guess 1.53). The report shows both
  tables and says that the second was added later.
- **Decision 2:** the method may be used for our candidates. `scripts/45_candidate_facts.py` writes one private fact sheet per star (done for the good one and the five unclear ones; for one unclear star the fit followed a slow wave of the star, its sheet says so). For the good one the dip is also read as a dip
  of its companion star.
- **Alternatives:** widen the ranges until the first table fits (wrong: the truth was wrong, not the ranges); give no period at all (observers need one).
- **To review:** why a long dip means a wide orbit; why "listed in a catalogue" is not the same as "measured".

## 2026-12-17 (daily task, run 09:30): ten more sectors, and a shorter hand-over
- **Decision 1:** the M dwarfs of sectors 79-88 are being downloaded, newest first. Reason: we expect only about 10 planets with one or two transits in what we searched so far, and the GPU is blocked until Saturday; this search runs
  on the PC. Against it: other teams have had longer to search older sectors, and the sample moves further from the one Adir chose (99-108). As before, it is reported apart.
- **Decision 2:** `CLAUDE.md` was 52 kB, and every session reads it. The diary moved word for word to `docs/HISTORY.md`; `CLAUDE.md` keeps the rules, Adir's decisions and the current state.
- **To review:** say so if you do not want the older sectors.

## 2026-12-17 (daily task, run 13:30): the network explained, and a search that can be stopped
- **Decision 1:** a study text for Adir, `docs/MODEL_EXPLAINED.md`: one light curve through every step of the network, with a picture and questions. Reason: the course wants him to understand the network, and
  he accepted most of the architecture without a walk through it. It is marked as written by Claude and is not text for the report.
- **How** (`src/transit_hunter/look_inside.py`, `scripts/46_look_inside.py`): sizes and attention weights are read from the trained network; a test keeps the text equal to the code. The example was picked by fixed rules; one rule (no gap near
  the dip) was added after the first picture, where a gap hid half of the dip.
- **New number:** the share of attention from the dip to light more than 12 hours away falls from 86% in layer 1 to 61% in layer 4 (five networks, 501 clear dips); in empty windows it stays at 75-80%. This describes where the network looks. The evidence
  that it uses the far light is still the context test.
- **Decision 2:** the search on this PC now keeps every finished part (300 light curves). Before, a stopped run lost a whole variant, up to 2 hours. A test shows that a stopped and continued search gives exactly the same result.
- **Decision 3:** sectors 79-88 are searched in two halves, 85-88 now and 79-84 when they are downloaded. Alternative: wait for all ten (one score cut for all, but nothing to look at today). Each half gets its own cut by Adir's rule.
- **To review:** read `docs/MODEL_EXPLAINED.md` and answer its seven questions without looking; that is most of part 4 of the video.

## 2026-12-17 (daily task, run 13:30): sectors 85-88 searched, no good new candidate; stray light after gaps
- **Search:** 6,972 light curves of 4,769 stars, on this PC in under 2 hours. Cut 0.93 by Adir's rule (0.92 gives 0.01004 upside-down events per light curve, just over 0.01).
- **Result:** 118 dips on 82 stars; 43 dips are on 26 stars with a listed planet or candidate. 8 pass all automatic checks; by eye 6 rejected, 2 unclear, **0 good** (`results/candidates_search_2026-12-17_s85_88_2026-12-17.md`).
- **Decision:** a new caution `uneven_sky`. The best-looking dip was stray light behind a data gap, and no automatic check could see it. Limits are the ones of the older background check (half of the dip, 5 sigma);
  the condition "at most 1% of real planets marked" was written before the test: 1 of 1,234 (0.1%).
- **Alternatives:** make it a rejection (not yet: only one stray-light case is known so far); reject every dip next to a gap (simple, but loses real planets).
- **Is the number of planets plausible?** Expected here: 6.1 planets up to 4 Earth radii with one or two transits (`results/expected_yield_2026-12-17_s85_88.md`); found: 2 known ones. All three big searches together: about 17 expected,
  7 known ones found, 1 good and 7 unclear stars. If only the known and the good one are real, that is 8 of 17, which happens by chance in under 2% of cases. So the calculation is probably too high, or our checks and eyes throw real planets away. The
  calculation leaves out the pixel checks and uses a pass rate that was not measured for weak dips. **Next step for this:** send injected planets through every check, the pixel ones too.
- **To review:** why light curves turned upside down cannot warn about every kind of noise; whether "8 of 17" should be said in the video (Claude thinks yes).

## 2026-12-17 (daily task, run 17:30): the automatic checks do not throw planets away
- **Why:** the three big searches should have found about 17 planets with one or two transits, and found fewer. Either the estimate is too high or our checks reject real planets.
- **Test** (`scripts/47_full_chain_injection.py`, `results/full_chain_2026-12-17.md`): 10,085 artificial planets that the searches found went through the light-curve checks; 225 of the survivors (up to 4 Earth radii) also through the
  pixel and catalogue checks, with the same dip put into the pixel images (`pixel_injection.py`).
- **Result:** 80% pass everything below SNR 7, 89% at 7-10, 91-92% above. The pixel and catalogue checks reject 7 of 225. The dips in the pixels are as strong as those of confirmed planets (0.69 against 0.62 of the light-curve strength).
- **Conclusion:** the checks do not explain the missing planets. Left: the estimate, or the look by eye. 28% of these real dips are too weak to be placed in the pixels, so "no clear spot" alone is no reason to reject a weak dip.
- **Not included:** checks that compare two dips, and the look by eye. A blind test for the eye is written (`scripts/48_blind_look.py`) but has not run.
- **Stopped early:** Adir needed the PC, so the search of sectors 79-84, the blind test and the full test suite wait.
- **To review:** why artificial planets must go through the same steps as a real candidate, with the start and end that the search gives them.

## 2026-12-17 (daily task, run 21:30): the estimate of 17 planets tested on known planets; heavy work still paused
- **Pause:** Adir has not said that the PC is free. No search, training, download or full test run; only runs of under 30 seconds on one core at the lowest priority.
- **Test** (`scripts/49_known_planet_yield.py`, `results/known_planet_yield_2026-12-17.md`; rule written before the numbers): how many of the known planets should the search have found, by our own estimate?
  With one or two transits: 8.4 expected, 7 found, passed. With three or more: 20.2 expected, 10 found, failed.
- **Cause of the failure:** dips of 1-1.5 hours. The artificial planets hardly contain any (< 1%), so the estimate used the success rate of longer dips. Really found: 0 of 119.
- **Decision 1:** the estimate counts dips under 1.5 hours as never found (`--min-hours 1.5`). Alternative: inject short dips and measure (better, needs a new search; only useful if we claim something about short periods).
  The limit was chosen after seeing the data, and the report says so.
- **Decision 2:** the estimate now uses the pass rates of ALL checks (script 47). New total for one or two transits: 16.0 (before 16.6). 8 real ones would still be unlikely (2 to 3.5%).
- **Conclusion:** neither the checks nor the chance to find a dip explain the gap. Left: the look by eye (blind test, script 48) and the planet frequencies themselves.
- **To review:** why an estimate made from artificial planets is only good for the kinds of planets that were put in.

## 2026-12-18 (daily task, run 01:30): pause kept; video draft brought up to date
- **Pause:** Adir has not said that the PC is free (no PR comment, no email reply). No search, test suite or download; Kaggle skipped (24.2 of 25 GPU hours this week).
- **Decision:** today's branch starts from `auto/2026-12-17` (PR 43, not merged), not from master, so the two do not conflict. Alternative: from master (would miss the 17 Dec files the draft cites).
- **Done:** part 7 of `docs/VIDEO_SCRIPT_DRAFT.md` now uses the 17 Dec numbers (16.0 planets expected, 7 known + 1 good found, 2-3.5% by chance; checks pass 80-92%; 8.4 vs 7 on known planets; stray light). It was still saying "about four planets".
- **To review:** whether "too few planets" belongs in the video, and which explanation you believe after the blind test.

## 2026-12-18 (daily task, run 13:30): pause kept; AI appendix draft brought up to date
- **Pause:** still no word from Adir that the PC is free (no PR comment, no email reply since 17 Dec 18:50). Kaggle skipped (24.2 of 25 GPU hours this week).
- **Done:** `docs/AI_APPENDIX_DRAFT.md` now covers 16-18 Dec: three more of Adir's choices and five more AI mistakes that were found and corrected (dates and numbers from this log).
- **Decision:** the score-cut rule is listed under Adir's choices, with a note asking him to check it: it was set in the 13 Dec chat in which he asked the AI to pick the best options. Alternative: list it under "AI decided alone".
- **Not merged:** PRs 43 and 44 wait for the full test suite (needs the free PC). Today's change is text only.
- **To review:** whether each item in "What I decided" really was your decision, and whether you can explain each "mistake" in the video.

## 2026-12-18 (daily task, run 17:30): pause kept; notebook sections 11-12 brought up to date
- **Pause:** still no word from Adir that the PC is free (no PR comment, no email reply). Kaggle skipped (24.2 of 25 GPU hours this week; the budget resets Saturday 00:00 UTC).
- **Done:** the course notebook (`scripts/19_build_notebook.py` -> `notebooks/transit_hunter.ipynb`) still said "about 4 planets expected, 2 found". Section 11 now gives the 17 Dec numbers
  (about 16 expected over all searches, 7 known + 1 good found, 2-3.5% by chance; checks pass 80-92%; 8.4 vs 7 on known planets) and the stray-light false alarm; section 12 adds the blind spot for dips under 1.5 hours (0 of 119).
- **Decision:** none new; text only. The notebook tests (15) pass; the full suite still waits for the free PC, so PRs 43 and 44 stay unmerged.
- **To review:** whether the notebook should say "too few planets" this plainly (same question as for the video).

## 2026-12-18 (daily task, run 21:30): pause kept; README results brought up to date
- **Pause:** still no word from Adir that the PC is free (no PR comment, no email reply). Kaggle skipped (24.2 of 25 GPU hours this week; the budget resets Saturday 00:00 UTC).
- **Done:** the public README still said "about 4 planets expected, 2 found". It now gives the 17 Dec numbers (about 16 expected over all searches, 7 known + 1 good found, 2-3.5% by chance; checks pass 80-92%; 8.4 vs 7 on known planets), sectors 85-98 with the stray-light false alarm, and the blind spot for dips under 1.5 hours. Numbers copied from `results/full_chain_2026-12-17.md` and `results/known_planet_yield_2026-12-17.md`.
- **Decision:** none new; text only. PRs 43 and 44 stay unmerged until the full test suite can run.
- **To review:** whether the public README should state "fewer planets than expected" this plainly.

## 2026-12-19 (daily task, run 01:30): run 19 pushed at the budget reset; pause kept
- **Pause:** still no word from Adir that the PC is free (no PR comment, no email reply). No search, test suite or download.
- **Kaggle:** the weekly GPU count restarts Saturday 00:00 UTC. This run waited until 00:01 UTC and started the watcher; run 19 (longer transits in training, detector and AstroNet, 5 seeds each, ~3.2 GPU h; written 16 Dec) was pushed at 00:01 UTC and is queued. Kaggle jobs are allowed during the pause.
- **Decision:** waited ~20 minutes inside this run instead of leaving the push to the 05:30 run. Alternative: end at once (the GPU would sit idle 4 more hours). Why: the GPU is the only work that can move forward during the pause.
- **Next:** when run 19 is running or collected, run 20 (repaired physics head) goes into job.yaml, as its comment says; compare run 19 by its fixed rule.
- **To review:** run 19's rule (more long real transits found AND M dwarf recall down at most 1 point) and why the finished searches are not repeated either way.

## 2026-12-19 (daily task, run 05:30): run 19 by its fixed rule: the normal training stays; run 20 pushed
- **Pause:** still no word from Adir that the PC is free (no PR comment, no email reply). Only reading saved metrics; no model scoring on the CPU.
- **Run 19** (wide transits, collected 03:00 UTC, 3.0 GPU h; `results/wide_transits_2026-12-19.md`): M dwarf findable recall at 1% false alarms 0.897 -> 0.887 for the detector (-1.04 points, p = 0.008),
  0.862 -> 0.842 for AstroNet (-2.0). The fixed rule allowed at most -1 point.
- **Decision:** the normal training stays the recommended one. Alternatives: call -1.04 "about 1 point" and wait for the long-transit test (the rule was fixed before the run; one window is 0.2 points, so this is
  a narrow miss, but bending it after seeing the number is what the fixed rule is there to prevent); ask Adir (full autonomy; nothing finished depends on it).
- **Still to run when the PC is free:** script 38 with the wide models on the 272 real transits (information for "future work", not a decision), script 27.
- **Kaggle:** run 20 (repaired physics head: `depth_in_noise`, with and without the redraw loss, 5 seeds each) written into job.yaml as prepared on 17 Dec and pushed 05:41 local; running.
- **To review:** why a rule fixed before the run is kept even when the result misses it by 0.04 points; what wide training would cost the M dwarf search.

## 2026-12-19 (daily task, run 09:30): run 20 by its fixed rule: the repaired physics head is recommended
- **Pause:** still no word from Adir that the PC is free (no PR comment, no email reply). Only reading saved metrics.
- **Run 20** (collected 06:22 UTC, 2.76 GPU h; `results/physics_head_run20_2026-12-19.md`): `depth_in_noise` (the physics head is given the star's noise level), 5 seeds with and 5 without the redraw loss,
  against `unet_detloc_inv_s0-4`. Findable recall at 1% false alarms 0.897 -> 0.897 (p = 0.84); Rp/Rs error 0.282 -> 0.064 (p = 1e-8); b error 0.165 -> 0.178 (p = 0.0006); duration and t0 unchanged.
- **Decision 1:** `depth_in_noise` becomes the recommended detector setting (rule of 17 Dec: recall at most 1 point lower AND Rp/Rs error below half; both clearly met). Alternative: keep the old head
  (its size estimate is useless). Cost: b slightly worse; b is used by nothing downstream.
- **Decision 2:** the redraw loss is not called useful (rule: recall, duration or Rp/Rs better over the whole 95% range; none is). Only t0 is 0.4 min better (95% interval -0.8 to -0.06 min, p = 0.03 of 9
  metrics). It stays on as the default: no harm, and changing defaults now would make the course notebook differ from the measured models.
- **Decision 3:** the searches are not repeated (fixed before the run; the detection score is unchanged, sizes come from the trapezoid fit).
- **Decision 4:** no new GPU job queued. Alternatives: a new ensemble with `depth_in_noise` (would not change the detection score), moving the unfinished sector 79-84 injection search to Kaggle (needs a
  ~3 GB data sync, avoided during the pause). The GPU idles until the PC is free or a useful GPU-only step appears.
- **To review:** why a model that estimates size well and one that does not detect equally well (the detection path is cut off from the head by `detach_locator`); why b got worse.

## 2026-12-19 (daily task, run 13:30): pause kept; runs 19-20 written into the course texts
- **Pause:** still no word from Adir that the PC is free (no PR comment, no email reply since 17 Dec). Kaggle idle: nothing new to push (watcher: "nothing new").
- **Decision:** spend the run on text only: `docs/MODEL_EXPLAINED.md` (known faults), README results, `docs/AI_APPENDIX_DRAFT.md` and `docs/VIDEO_SCRIPT_DRAFT.md` (marked drafts) now carry the
  run 19 and run 20 results. The video draft's old small-scale figure ("about 15 percent" size error) was replaced by the full-scale 28% -> 6% of run 20.
  Alternatives: a ~3 GB data sync to give Kaggle new work (avoided during the pause, as at 09:30); nothing else useful runs without the CPU.
- **To review:** the two numbers mean different things: "five times too deep" was measured on REAL known planets with the old head; 28% -> 6.4% is the typical error on ARTIFICIAL test transits.
  The repaired head has not yet been measured on the real planets (scripts 27/42, waits for the free PC).

## 2026-12-19 (daily task, run 17:30): pause kept; runs 19-20 in the course notebook
- **Pause:** still no word from Adir that the PC is free (no PR comment, no email reply). Kaggle idle (watcher: "nothing new"); 5.7 of 25 GPU hours this week.
- **Done:** the course notebook (`scripts/19_build_notebook.py` -> `notebooks/transit_hunter.ipynb`) still said "a training run with longer transits is planned" and did not have the
  full-scale size-head result. Section 5 now names `depth_in_noise` as the repair, section 11 gives run 20 (size error 28% -> 6.4%, detection 0.897 both), section 12 gives run 19
  (wide training costs 1 point on small stars, so the normal training stays; long real transits not measured yet). Notebook tests (15) pass.
- **Decision:** none new; text only. The notebook's own models still use the old head, so it says their Rp/Rs is not usable. Alternative: switch the notebook to `depth_in_noise`
  (would make it differ from the measured search models; left for when the PC is free and the change can be run end to end).
- **To review:** whether the notebook should train with `depth_in_noise` in the final version.

## 2026-12-20 (daily task, run 17:30): pause over; tests, merges, three of the waiting checks
- **Pause ended:** PR 46 carries Adir's "PC free" (relayed from his chat of 20 Dec ~13:50). PAUSE block removed from CLAUDE.md (open work listed in its place).
- **Tests and merges:** the full suite failed once (`presentation/video_DRAFT.html` was not rebuilt after the 17-19 Dec note changes); rebuilt, then 359 passed. PRs 43, 44 and 45 merged; 46 (today) at the end of the run.
- **Resumed:** the search of sectors 79-84 (same command, "injected" continues from the saved parts; 2,100 of 6,452 at 19:00).
- **Run 19's wide models on 272 real known transits** (script 38, `results/known_single_transits_wide_2026-12-20.md`): long transits (> 9.2 h) found 17% -> 61% (detector), 28% -> 54% (AstroNet);
  shorter ones unchanged (79.5% -> 80.7%). **Decision:** the run 19 rule stands (normal training for the M dwarf search; it was fixed beforehand on the search's own stars, where wide costs 1.04 points).
  The gain goes into "future work": a search of Sun-like stars should use the wide training. Script 38 overwrites its saved scores, which script 42 checks against; the final detectors' scores were restored
  from a backup (the wide ones are kept in `data/processed/known_transits/wide_2026-12-20/`).
- **Blind test of the look by eye** (script 48, `results/blind_look_2026-12-20.md`): judged by a NEW Claude agent that saw only the 40 pictures. Planets 9 keep / 11 unclear / 0 reject; noise 4 / 6 / 10.
  **Reading:** the look does not throw planets away but parks half as "unclear". Alternative judge: Adir himself (best, but it needs his time; the pictures stay ready). Why an agent: the earlier looks were by Claude too, so the
  same kind of judge is tested.
- **Script 42** got a `--models` option and now hands the networks the noise level (run 20's repaired head needs it); tests added.
- **Run 20 head on real transits** (script 42, `results/physics_head_noise_2026-12-20.md`): depth error 445% -> 12.0% (217 real transits), as good as the simple fit (11.6%); duration 9.8%, mid-time 6.6 min as before.
- **Kaggle:** idle (5.7 of 25 GPU h this week). Nothing GPU-only is waiting; the CPU is free again.
- **To review:** whether "unclear" dips should count half in the yield comparison; why a fixed rule (run 19) is kept although wide training clearly helps long transits; try the blind test yourself (`results/candidates/full_chain/blind/`, answers in a csv like `case,verdict,reason`, then `48_blind_look.py --score`).

## 2026-12-20 (daily task, run 21:30): sectors 79-84 reported; star bootstrap of runs 19-20
- **Search of sectors 79-84** (6,452 light curves, 4,920 stars, `results/search_2026-12-20_s79_84.md`): event rules of the main search (`--rules 0.5 45`, as for 85-88).
- **Decision 1: cut 0.97** by Adir's rule (lowest score with <= 0.01 flipped noise events per light curve, in steps of 0.01: 0.96 gives 0.0107, 0.97 gives 0.0068). The report's own suggestion agrees (0.970).
  Findable completeness at this cut 0.75. Alternative: a common cut with 85-88 (0.93); not taken, each half gets its own cut (decision of 17 Dec).
- **Result** (`results/candidates_search_2026-12-20_s79_84_2026-12-20.md`): 126 dips on 58 stars; 38 on known objects, 26 eclipsing binaries, 56 failed checks, 6 pass. By eye (Claude): 1 keep, 2 unclear, 3 rejected.
  The keep is NOT a single transit: its dip repeats about every 10.7 days in four other sectors over two years (whole numbers of cycles). It stays private; a period fit over all sectors (BLS) comes before anything else.
  One rejection was a star with eclipses every 8.2 d of two depths (eclipsing binary seen only in the other-sector pictures).
- **Expected yield at 0.97** (`results/expected_yield_2026-12-20_all_checks_s79_84.md`): 3.1 planets with one or two transits (6.5 at 0.9); known ones with 1-2 transits: 0 of 8 found at 0.97. These sectors are noisier, so the cut costs more.
- **Decision 2: script 27 (star bootstrap) on runs 19 and 20** (results appended to `results/physics_head_run20_2026-12-19.md` and `results/wide_transits_2026-12-19.md`): `depth_in_noise` -0.1 point (95% -1.3 to +1.3), wide training
  -1.0 (-2.6 to +0.5, a loss in 89% of draws). Both earlier decisions stand. Every rescored model matched its Kaggle number (within 0.002).
- **To review:** whether 79-84 should share a cut with other sectors (a lower common cut would find more planets but let in more noise); whether a periodic find belongs in the project at all (the niche is single transits; Claude thinks: yes, as a side result, only after a period fit and only if it is not already a known object under another name).

## 2026-12-21 (daily task, run 09:30, started 11:17): the periodic dip is probably not a planet; notebook on the repaired size head
- **Period fit over all sectors** (new `period_fit.py`, scripts 50 and 51, `results/period_fit_check_2026-12-21.md`): the repeating dip of sectors 79-84 is real (folded signal 22 against at most 10.8 in 14 copies with
  scrambled sector times; present at all 23 transit times with data; odd and even equally deep).
- **Decision 1: downgraded from "keep" to "probably not a planet".** With the period known, the star's density says how long a central transit would last; this dip is much shorter, so it grazes the star's edge, and the object must be
  at least ~15 Earth radii (97.5% sure; 20 with Gaia's larger star). The same method gives the published size within 10% for 22 of 24 confirmed planets, all below 14 Earth radii. A small star or brown dwarf fits better.
  Alternative: keep it as a giant-planet candidate; not taken, because the evidence points the other way and only radial velocities could decide. It assumes a circular orbit; a stretched orbit could also shorten the dip.
- **Decision 2: the course notebook trains its TransitUNet with `depth_in_noise`** (recommended since run 20). It now differs from the 15 search models in this one switch; the notebook says so. Found on the way: the "look inside"
  picture never handed the network the noise level, so with the new head its redrawn dip would have been empty. Fixed, with a test. Run 21 (Kaggle) runs the public notebook end to end.
- **To review:** be able to explain why a short, V-shaped dip means "grazing", and why a grazing object is larger than its depth suggests.
- **Run 21 (added after it finished, 0.19 GPU h):** every cell of the public notebook ran in 6 minutes. At this small scale the repaired head's size error is 25%, the old head's was 19% in the same notebook (44 dips, one
  training each, so no real difference): the repair only shows with the full training (6.4% against 28.2%, 5 trainings). **Decision 3: keep the new head in the notebook** (it is the recommended setting and can use the full
  data) and say this openly there. Findable recall 0.614 (0.636 before), AstroNet 0.659: 2 dips of 44 apart, as noisy as the notebook's text warns.

## 2026-12-21 (daily task, run 13:30): a noise model of the star does not settle the unclear dips
- **Built and tested** (`variability.py`, `scripts/52_star_noise_check.py`, `results/star_noise_2026-12-21.md`): is a dip deeper than the star's own flickering explains? 257 noise dips against 257 artificial planets of equal
  strength: AUC 0.55 (0.50-0.60), close to a coin toss.
- **Decision 1: no verdict changes because of this test**, although one open dip came out as "noise-like" and none as "supported". Each answer shifts the odds by less than a factor of 2. Alternative: follow the rule's
  labels; not taken, because the calibration shows that they mean almost nothing.
- **Decision 2: stop light-curve-only tests on the unclear dips.** New information is needed (other sectors, pixels, other telescopes).
- **Decision 3: the expected number of planets now includes sectors 79-84:** 19.1 instead of 16.0, against 8 found (chance 0.4-0.9%). README, notebook text and the video draft say so, together with the blind test.
- **To review:** why both groups must have the same strength before comparing them (otherwise the test only rediscovers "stronger is better"); why a failed test is reported.

## 2026-12-21 (daily task, run 17:30): final result figures; two slides of the video draft corrected
- **Built** `scripts/53_report_figures.py`: five figures in `docs/img/results/`, drawn from `results/figures_data.json` (public, no star names). They are in the README and, except the first, in the notebook.
- **Decision 1: every training is shown as its own dot**, not only averages, so a reader sees how much luck of the start there is. Alternative: bars with error bars; not taken, they hide that only 5 trainings exist.
- **Decision 2: the two sides of `every_training` are not compared with each other**, because the networks on the right had other training data (upside-down noise).
- **Decision 3: two slides of the video draft were out of date and are corrected.** The planet slide still said "about 4 expected" (first search only, before all checks were counted) and "about what the statistics allow". The spoken text
  has said 19 expected and 8 found since this afternoon. The slide now reads its numbers from the figure file. The physics-head slide said 15% error (the small trial); the full training gives 12% on real transits.
- **Run 22** (Kaggle, ~0.2 GPU h): the public notebook once more, to check that a fresh clone shows the new pictures.
- **To review:** which figures you want in the video; be able to say in one sentence what each one shows.

## 2026-12-21 (daily task, run 21:30): one unclear dip was already on ExoFOP; a unit mistake had hidden it
- **Found:** ExoFOP's community list gives the transit length of 1,084 of 5,139 entries in days under a heading that says hours (`results/exofop_units_2026-12-21.md`). Our "same length and depth" rule could therefore never match them.
- **Decision 1: repair the reader with a physical rule** (a length that is impossible in hours and ordinary in days), not with a list of user names. Alternative: a fixed list of two teams; simpler, but it misses single entries and breaks
  if a team corrects its rows. The rule leaves 8 entries of the main team untouched and may be wrong for up to 5 single entries of others; neither touches our dips.
- **Decision 2: the dip goes from "unclear" to "known".** Folded over 8 sectors it repeats every 17.8022 days, 31.6 times stronger than the noise, at all 11 transit times with data. Unclear dips: 9 -> 8.
- **Decision 3: the unclear dip on a star with a listed SINGLE transit stays unclear.** The listed transit and our dip are both about 5 sigma, their depths differ by 2 sigma, and the long shared periods (167 days and more) have no data at
  the other transit times. Calling them one planet would be a guess.
- **To review:** be able to explain why "not on ExoFOP" depends on our matching rule as well as on the list. Before any candidate goes to ExoFOP, look the star up on the website by hand.

## 2026-12-22 (daily task, run 09:30, started 11:12): no training on short dips; a guard for the private candidate list
- **Question:** the GPU has about 19 free hours this week. The one known blind spot of the search is dips under 1.5 hours. Is it worth closing?
- **Calculated** (`results/short_dips_2026-12-22.md`): even if short dips were found as well as those of nearly 2 hours, planets with one or two transits would rise from 19.1 to 20.0 expected. Repeating ones: 18.6 to 30.8.
- **Decision 1: no new training.** Alternative: 15 networks again (~10 GPU h) and four new searches; not taken, because short dips belong to planets on orbits of a few days, which others find by stacking. The GPU stays idle rather than
  busy with something that cannot change our result. The notebook's section on limits said that short dips "would fix the training"; it now gives this number.
- **Decision 2: a test guards the private list** (`scripts/55_public_check.py`). It fails when a file that is or would be committed names a star that was judged by eye. All commits so far are clean. Five log files on this PC did name such
  stars and were not ignored by git, so one careless "add everything" would have published them; run logs are now ignored. Alternative: only be careful; not taken, with six automatic runs a day.
  Limits: it knows star numbers only (not positions or other names) and does not read pictures or PDFs. Tables of the whole star sample are allowed, because they single nobody out.
- **Checked:** a fresh clone of the public repository, set up exactly as the README says, passes all tests in 53 seconds.
- **To review:** be able to explain why a planet seen only once usually has a LONG transit (slow orbit), so that a blind spot for short dips costs us little.

## 2026-12-22 (daily task, run 13:30): sectors 73-78 are searched too
- **Decision 1: six more sectors (73-78), on the PC's CPU.** Reason: the searches should have found about 19 planets with one or two transits and found 8. More stars tell better whether that shortage is real, and may add a candidate.
  Alternatives: a new GPU training (nothing useful is ready, see run 09:30) or waiting for sector 110. The sector list was chosen before looking at any data: simply the next six going back.
- **Rules fixed before the search:** same 15 networks, same event rules (`--rules 0.5 45`), cut = the lowest score (steps of 0.01) with at most 0.01 upside-down noise events per light curve, on this search alone. The result is reported whatever it is.
- **Decision 2: the three passes of a search (real, upside-down, artificial planets) can run side by side** (`20_search_local.py --variant V --threads 5`). Same numbers to the last digit on 60 light curves, about 1.5 times faster.
- **Changed at 19:10, before any score was seen:** the PC slept for four hours in the middle of the download. So 76-78 (complete) and 73-75 (not yet) are searched as two halves, each with its own cut by the same rule, as was done for 79-84 and 85-88.
- **Result** (`results/sectors_73_78_2026-12-22.md`): 4,361 light curves, cuts 0.91 (76-78) and 0.96 (73-75). 3 dips pass the automatic checks; by eye (Claude) none is good, 1 unclear, 2 rejected because many stars had weak events at the same
  moment. Together: 20.7 planets with one or two transits expected, 10 found (chance 0.7-1.6%; before 0.4-0.9%).
- **Decision 3: count honestly.** One known planet (TOI-198.01) was found in two searches, so "7 known planets" were 6 different ones, and now "9" are 8. README, notebook text, figure and video draft say so. The expected number counts
  such stars twice too, so the comparison stays fair.
- **Decision 4: no further sectors back in time without looking at the star list first.** 73-78 have few, faint M dwarfs (1.6 planets expected in all).
- **Decision 5: the "many stars at once" limit (4 times the usual number) stays**, although the two rejected dips had 2-3 times. Changing a limit after seeing the dips it should remove would be tuning on the answer.
- **To review:** why a shortage of planets is still "about 1 in 100" and not proof; why the score cut differs between searches (each has its own noise).

## 2026-12-22 (daily task, run 21:30): going back further IS worth it; sectors 25-30 are next
- **Found** (`scripts/56_sector_ranking.py`, `results/sector_ranking_2026-12-22.md`): sectors 1-60 have many bright M dwarfs. Searching 1-72 should find very roughly 119 planets with one or two transits (20.7 in all searches so far).
  Estimated from star lists only; on the six finished searches the same estimate gives 18.5 instead of 20.7, but one block was wrong by a factor of 2.
- **Decision 1: search sectors 25-30 next** (about 14,700 light curves, 11 planets expected), because they promise the most per light curve. This would lift the expected number from about 21 to about 32, so the shortage of planets
  (10 found) becomes clearly real or clearly luck. Alternatives: stop searching and only polish the course parts (these wait for Adir's words anyway); all of 1-72 (about 195,000 light curves: too much before mid-January).
- **Against it:** other teams have searched these sectors for years, so few finds will be new; and the sample moves further from Adir's original choice (99-108). Reported apart, as before.
- **Rules fixed before any of these light curves is searched:** same 15 networks and fold table, `--rules 0.5 45`; two halves, 28-30 and 25-27, each with its own cut = lowest score (steps of 0.01) with at most 0.01 upside-down noise events
  per light curve; checks and limits unchanged; the result is reported whatever it is, and the expected number is calculated again from the real noise (script 33).
- **To review:** say so if you do not want sectors this old. Be able to explain why a bright star gives more planets (less noise, so shallower dips are visible).

## 2026-12-23 (daily task, run 01:30): one command searches a block of sectors
- **Decision 1: the steps from download to expected number are now one script** (`scripts/57_sector_block.py`), and it runs unattended for sectors 28-30 and then 25-27. Alternative: ten commands by hand in each run, as for sectors 73-88;
  not taken, because every hand-over between runs costs up to four hours. The rules fixed on 22 Dec (21:30) are written into it and were not changed.
- **Checked:** its score cut equals the one used in all six earlier searches (0.96, 0.97, 0.93, 0.97, 0.91, 0.96). The whole chain ran on a test block of 30 light curves, including a stop in the middle.
- **Not automatic on purpose:** the look by eye. A dip that passes the automatic checks is not yet a candidate.
- **To review:** be able to explain the cut: turn every light curve upside down, so real dips cannot trigger; what still triggers is noise; take the lowest score at which this happens at most once per 100 light curves.

## 2026-12-23 (daily task, run 05:30): the "1 in 100" of the planet shortage can be recalculated
- **Decision: the chance of finding so few planets is now calculated in `scripts/53_report_figures.py`**, with a test. Until now no script in the repository produced it. The new function gives the published numbers again:
  20.7 expected and 10 found = 0.7%, or 1.6% with the error of the planet frequencies; before sectors 73-78, 0.4% and 0.9%.
- **How:** Poisson statistics (counting rare events); the 14% error of the frequencies is a log-normal spread of the expected number. A normal (Gaussian) spread would give 2.0% instead of 1.6%, so say "about 1 to 2 in 100", not more exactly.
- **Also:** the block script draws the pictures for the look by eye itself. The judgement stays separate. No search rule changed.
- **To review:** be able to say in one sentence what the 1.6% means: if our expected number is right, luck alone would give 10 planets or fewer in about 1 to 2 of 100 such projects.

## 2026-12-23 (daily task, run 09:30): the expected number of planets may be too high; it is not changed, but this is said
- **Found:** sectors 28-30 give no candidate and none of the 16 known planets with one or two transits (3.0 expected). So real transits were compared with artificial ones of the same strength and length (`scripts/58_real_vs_injected.py`).
  Average rank of the real ones 0.43, 95% range 0.34-0.51 (0.5 = alike). For planets with one or two transits, 22% of the real transits and 33% of the artificial ones are above the cut (range of the gap -30 to +6 points).
- **Decision 1: keep the expected numbers, and always name this doubt beside them.** By the rule fixed before the ranks were calculated, there is no proven difference. Alternative: multiply the expected number by 0.67; not done, because the range
  includes "no gap" and a correction chosen after the result is not a test. With it, 17 instead of 26 planets would be expected, and 10 found would be a 4-6% case instead of a 0.2% case.
- **Decision 2: README, figures, notebook and video get new totals only when sectors 25-27 are in** (later today), once instead of twice.
- **To review:** be able to explain in the video why "we found fewer planets than expected" can be the fault of the estimate: it was measured on planets we made ourselves.

## 2026-12-23 (daily task, run 13:30): a second good dip, a bug in the period fit, and our expected numbers fail their own test
- **Decision 1: one dip of sectors 25-27 is "keep (periodic)", 4 are unclear, 14 rejected** (looked at by Claude; private list). The good one was first suspected to be a telescope moment, because 151 stars had weak events in the same half day.
  The control removed that suspicion: at any other time as many stars (2%) show a dip that strong. It then turned out to repeat every ~18 days, with dips at the predicted times in three later sectors.
- **Evidence:** a blind period search over 8-30 days finds the same period (17.2, against at most 14.4 in 14 scrambled copies and 11.1 upside down). Of 19,977 random timings one does as well in the later sectors.
- **Against it:** the depths differ more than their errors, a stretch of stray light was masked by hand, and papers are not searched yet (ExoFOP and NASA's table of confirmed planets do not list it). Because the period is known it is a normal periodic candidate, not a single transit.
- **Decision 2: bug fixed** in `period_fit.frequency_periods` (trial periods too far apart by a factor of the period in days). Found because the period search did NOT confirm the 18 days, and the period itself scored higher than the "best" one. Scripts 50 and 51
  rerun: no earlier conclusion changes. New options `--mask` and `--edge-d` in script 50.
- **Decision 3: we no longer say that our estimate holds for known planets.** With all eight searches 14.8 known planets with one or two transits are expected and 9 found (95% range 10-20): the rule written on 17 Dec is failed. README, notebook, figure and
  video draft now say that the expected number (37.4, against 11 found) is too high at least in part. Alternative: multiply the estimate by the measured factor (0.20 / 0.37, giving about 20); not done, because the factor was seen before it was chosen and its cause is unknown.
- **To review:** be able to explain why a check that fails is worth reporting, and why known planets test the search without needing to know how common planets are.

## 2026-12-23 (daily task, run 17:30): why known planets are missed: two dips in one window
- **Found with two tests, rules written before any score.** (1) Copies of a known planet's transit, planted in its own light curve, score as low as the real one, so the cause is the light curve, not the transit (`results/same_star_copies_2026-12-23.md`).
  (2) The same artificial transit is found in 61% of cases when alone and in 39% with an equal one 1-3 days away; taking the star's own transits out repairs the gap (`results/second_dip_2026-12-23.md`).
- **Why:** the training windows held one planted transit or none, never two. This was a design choice of Claude.
- **Decision 1: say again that our estimate holds, but only for planets that are alone in their window** (8.4 expected, 9 found; with a neighbour 6.4 and 0). This split was chosen after seeing the numbers, and every text that uses it says or links that. The total (37.4) is not
  corrected: that needs the share of planets with a close neighbour. The effect is too small to close the gap to 11.
- **Decision 2: next, search the light curves of known planet hosts again with their known transits taken out** (1,314 light curves, on the CPU). Alternative: train 15 new networks with two transits per window (~10 GPU h and all searches again); not now, because
  taking the known transits out gives most of the gain at once. Rules fixed before that search: same networks and event rules; each block keeps its own score cut; only dips count that were not above the cut before and that do not touch a stretch that was
  replaced (one transit length on each side); then the usual checks and the look by eye. The result is reported whatever it is.
- **To review:** be able to explain in the video what a paired test is (same star, same dip, only one thing changed), and why the training data decides what the network can recognise.

## 2026-12-23 (daily task, run 21:30): no hidden second planets around known planet hosts; the 18-day dip is likely, not proven
- **Result of the search decided at 17:30 (its rules were not changed):** 1,255 light curves, 4 new dips, 0 left: 2 belong to a known planet whose catalogued period is slightly off, 1 failed the checks, 1 was rejected by eye (`results/known_hosts_again_2026-12-23.md`).
- **Decision 1: no new networks for this.** The alternative was training with two transits per window (~10 GPU h and all searches again). Taking the known dips out was the cheap version of that and gave nothing.
  This does not prove that retraining would give nothing: planets whose neighbour is unknown too are not covered.
- **Decision 2: the 18-day dip stays "keep (periodic)", called "likely", never "validated".** TRICERATOPS, told the period, gives a 6% chance that it is not a planet on this star; the published limit for "validated" is 1.5%. It used one of the five dips.
  The size stays about 2.2 Earth radii with a grid that starts lower (the old one stopped right at that value, so it had to be checked).
- **Repaired:** script 28 found light curves of sectors 99-108 only; it now finds all blocks.
- **To review:** why a small error in a period grows with the number of orbits, and why "94% planet" is not a discovery.

## 2026-12-24 (daily task, run 05:30, started 09:19): one unclear dip solved, the good dips are in no paper we could read
- **Result:** 134 detection lists of NASA's pipeline and 12 papers, downloaded whole and compared on the PC (`scripts/62_literature_check.py`, `results/literature_2026-12-24.md`).
- **Decision 1: an unclear dip becomes "known object".** It lies exactly 28 orbits of 65.46 days after a transit on the public list; that period was published from data without our dip. Alternative: leave it unclear, because one of the 7 transit times shows no dip. Not chosen: 5 of 7 are above 4 sigma,
  and a predicted time is strong evidence. This corrects the entry of 21 Dec, which said that no period below 100 days fits. Totals: 12 found (10 known, 2 new) of 37.4 expected; 12 unclear.
- **Decision 2: the check "14.8 known planets expected, 9 found" is not changed.** The solved object had no period in the list used there, so it is in neither number. Adding it only to "found" would make our estimate look better than it is.
- **Decision 3: the 18-day dip stays "keep (periodic)".** No paper names it, but the longest tables of three papers could not be read, so nobody may call it new without that remark.
- **Decision 4: two other SPOC periods are not believed** (a pair almost five years apart; a period of a few weeks for a faint star): random pairs and shifted copies of the data do as well.
- **Decision 5: part 7 of the video draft is shorter**, because the draft had about 1,800 words, not 1,350, and the video may last 15 minutes at most.
- **To review:** why a period found BEFORE our dip, which then predicts its time, is stronger evidence than a period fitted afterwards.

## 2026-12-24 (daily task, run 09:30): the long tables of the papers; a test of the cure for "two dips in one window"; exact periods leave the public files
- **Result:** the full tables of ExoMiner++, RAVEN and two smaller papers are public on Zenodo; for T16 the positions of its 11,143 stars are. None of them names an open dip that we did not already know from NASA's lists (`results/literature_2026-12-24.md`).
- **Decision 1: train the detector once more, with a second transit in 30% of the transit windows (run 23, 5 networks, ~1.5 GPU h).** Yesterday the decision was "no new training for this". That was about 15 new networks and all searches again (~10 GPU h), and stays.
  This is a small trial that answers another question: is the training data really the cause, and can it be cured? Alternative: leave the GPU idle and name the cause without a test; not taken, because a cause that was cured is much stronger evidence.
- **Rule, written into `kaggle/job/job.yaml` and `scripts/63_two_transit_training.py` before the run:** the cure works if, on test stars, the share of dips with an equal neighbour above the cut rises over the whole 95% range; it is free if findable recall falls by at most 1 point from 0.897.
  The searches are not repeated either way.
- **Choices of Claude in the training:** the second dip is at least a day away; half are the same planet again, half another planet with 30-100% of the depth; the physics head still describes the first, deeper one.
- **Before the cure** (340 test stars): 65% of the dips are found alone, 23% with an equal neighbour.
- **Decision 2: exact periods of private dips are removed from the public files.** The page of this morning gave the period under which NASA's list holds one good dip; with its sectors, that fits exactly one star. The public check (script 55) now looks for such periods too.
  The old text is still in the git history, because history is not rewritten without Adir.
- **Corrected:** 64,211 light curves were searched, not 63,807 (sector 109 was left out of the sum).
- **To review:** should the git history be cleaned? Be able to explain why a cause is only shown when changing it changes the result.

## 2026-12-24 (daily task, 11:45, run 23 collected): the cure for "two dips in one window" works, but is not free
- **Result** (`results/two_transit_training_2026-12-24.md`): with an equal neighbour 67% of the dips are found instead of 23% (+0.39 to +0.50), alone 65% as before. Findable recall falls from 0.897 to 0.878; the limit fixed before the run was 0.887.
- **Decision 1: the recommended training stays as it was (run 20), and no search is repeated.** That is what the rule says. The loss itself is uncertain (-0.045 to +0.003 with other test stars), but the rule is not changed after seeing the result.
- **Decision 2: one more trial with a smaller dose (run 24, 10% instead of 30%, ~1.5 GPU h), with the same rule.** It was chosen after seeing run 23 and uses the same test stars, so it is a follow-up, not an independent test. It is the last one of this kind.
  Alternative: stop here. Not chosen, because the GPU is free and the answer decides which training we recommend.
- **To review:** why the rule was written before the run, and why "works" and "free" are two separate questions.

## 2026-12-24 (daily task, 13:30, run 24 collected): the smaller dose is the new recommended training
- **Result** (`results/two_transit_training_2026-12-24-dose10.md`): with an equal neighbour 58% found instead of 23%, alone 66% (before 65%), findable recall 0.888 against 0.897 (limit 0.887). It passes both parts of the rule, the second one by a tenth of a point.
- **Decision 1: a second transit in 10% of the transit windows becomes the recommended training setting.** The rule was fixed before; a narrow pass counts as a pass, as a narrow miss counted as a miss for run 23. All texts say "no clear loss", because up to about 3 points are possible.
  Alternative: keep run 20's training, because the dose was picked after seeing run 23. Not chosen: the gain with a neighbour (+0.30 to +0.40) is far bigger than any likely loss.
- **Decision 2: no new search and no third dose.** A search would need 15 new networks (~10 GPU h), and more doses on the same test stars would only fit the rule to those stars.
- **To review:** why trying several settings on one test set makes the best one look better than it is.

## 2026-12-24 (daily task, run 13:30): the two-transit training also works on real planets; still no new search
- **Result** (`results/real_neighbours_2026-12-24.md`, rule committed before any score): 154 real transits of known planets. Next to the nearest other transit, 67% found instead of 39% (+0.21 to +0.35); alone 71% against 69%.
- **Decision 1: run 24's training stays the recommended one**, now with evidence from real transits, not only from artificial ones made with the same recipe as the training.
- **Decision 2: the searches are still not repeated.** Alternative: 15 new networks (~10 GPU h, there is room for it) and all 64,211 light curves again. The gain would be slow planets next to a fast one. Around stars whose fast planet is known we already looked, with the
  known dips taken out, and found nothing; a fast planet that nobody knows yet, strong enough to disturb our network, should be rare. Against it stand new lists, new looks by eye and new totals in every text, seven weeks before the deadline.
- **Changed before any score:** the guess of the noise used to pick stars was about 2.5 times too low (the first 10 light curves were all too weak), so it was replaced by measured values; the sample was cut from 600 to 300 light curves (154 usable) because downloads are slow.
- **Corrected:** the notebook said that it runs on Colab. It was only run on Kaggle, and now says so.
- **To review:** run the notebook once on Colab yourself. Be able to explain why a test on real planets says more than a test on artificial ones.

## 2026-12-24 (daily task, run 17:30): search six more sectors, with new networks
- **Decision 1: search sectors 31-36.** About 13,000 light curves; the ranking of 22 Dec expects roughly 9 planets with one or two transits there (one block can be wrong by a factor of 2). Alternative: stop searching and only polish texts.
  Not chosen: both of our good dips came from searching more stars, and the PC and the GPU were idle. The course texts do not depend on it: if it is not finished by mid-January, the totals of today stay.
- **Decision 2: train the 15 search networks once more (run 25, ~10 GPU h in three jobs) with the training recommended since run 24, and use them only on this new block.** This partly changes the decisions of 24 Dec ("no search would use them"): what was refused there, repeating the old
  searches, stays refused. On new stars there is no old list to replace, and it is the first search done with the detector we recommend.
- **Rule, fixed before the training:** the new set is used if the mean held-out findable recall is at least 0.906 (old set 0.916, one point allowed) and at most 3% of the upside-down windows raise a false alarm (old set 2.1%). Otherwise the old set searches the block.
  Only one set makes the list, because taking the best of two lists would double the false alarms.
- **Weak point:** the block's results will come from another network than the older blocks, so its share of found planets must be compared with its own artificial planets, not directly with other blocks.
- **Closed question:** the public git history was cleaned today with Adir's approval (in a chat session).
- **To review:** is one more block worth it to you, or should the numbers be frozen now? Be able to explain cross-fitting: each star is only judged by networks that never trained on it.

## 2026-12-25 (daily task, run 21:30): the first 6 of the 15 new networks; the PC crashes, so lighter work
- **Numbers of run 25a:** mean held-out findable recall 0.9063 (old set with the same folds and seeds 0.9150), upside-down false alarms 1.9% (old 2.2%). The limits are 0.906 and 3%.
- **Decision 1: no decision yet, and the rule does not change.** It is written for all 15 networks. The six are just above the limit, so it can go either way. The rule is now a tested script (`scripts/65_search_set_rule.py`) that refuses to answer with fewer than 15.
  Alternative: stop training and take the old set, or loosen the limit. Not chosen: both would mean changing a rule after seeing results.
- **Decision 2: one download process instead of three, and only one heavy job at a time.** The PC shut down uncleanly 21 times since 3 November; twice Windows recorded a hardware error, the last time today one minute after the downloads started.
  It is not shown that our work causes this. This is more careful than Adir's rule "use the PC as much as you can" (20 Dec), which he gave before this was known.
- **To review:** what to do about the PC. Be able to explain why an early look at 6 of 15 networks must not decide.

## 2026-12-26 (daily task, run 01:30): 12 of 15 networks; the baseline gets the same new training
- **Numbers of runs 25a + 25b:** mean held-out findable recall 0.9127 (old set with the same folds and seeds 0.9128), upside-down false alarms 1.93% (old 2.08%). Limits: 0.906 and 3%.
- **Decision 1: still no choice between the two sets.** The rule needs all 15. The last three would have to be very poor (mean below 0.879) to change the likely answer, but they are not left out: the search needs three networks per group of stars.
- **Decision 2: train AstroNet with the same second-dip training (run 26, 5 seeds, ~1.5 GPU h).** Since 24 Dec our recommended training puts a second transit into 10% of the transit windows; the baseline never got it, so our 0.888 has no equal partner.
  Settings: as `astronet_norm_inv_s0-4` (run 17) + `p_second_transit: 0.1`. It is a description, not a choice: the main table (0.897 against 0.862) stays, and the new pair is shown next to it, whatever comes out.
  Alternative: leave the GPU idle this week. Not chosen: a reader will ask this question, and the budget is there.
- **Corrected:** the notebook and `docs/MODEL_EXPLAINED.md` said "trained with 30% longer artificial transits". Right is: 30% of the artificial transits were made longer (run 19).
- **To review:** why a fair comparison needs the same training data for both networks.

## 2026-12-26 (chat, audit asked for by Adir): the main result on never-used stars, and a freeze
- **Found:** all comparisons since 29 Nov (about 20) used one test split with 501 clear transits. The README also compared the box search's result for one strength of dip (11%) with the networks' overall result.
- **Test, rules written before any score** (`scripts/66_fresh_stars.py`): 7,074 stars that no training, tuning or comparison used, 5,054 clear transits. TransitUNet 93.2%, AstroNet 91.8%, box search 67.3%.
- **Decision 1: the main number is now this lead, 1.4 points (0.6 to 2.1), not 3.6.** It is confirmed (the range is above zero) but smaller. The old number stays as "development split". Why it shrank is not separated: repeated choosing, other stars, luck.
- **Second question, same rule: does the transformer find more dips? NOT confirmed:** 93.7% against 93.1% for the equally big network without it, 0.6 points (-0.2 to 1.5). The older text said about 2 points. It stays in the network
  (it marks the dip more exactly, it uses the far light curve, and all searches ran with it), but no text may say any more that it is shown to find more dips. The other comparisons (noise for the physics head, two-transit training) show no clear loss, as before.
- **Decision 2: the upside-down test stays as it is.** The networks were trained with upside-down noise, so it could be too kind. It is not: at the cut the clean stars of sectors 99-108 give 39 events the right way up and 122 upside down.
- **Decision 3: no new experiments except the three in CLAUDE.md, and a freeze on 10 January.** Alternative: go on as before. Not chosen: the brief asks for analysis, a notebook and a video; more than 100 decisions wait for a review that nobody can do in one go. The seven that matter are in `docs/FOR_ADIR.md`.
- **Decision 4: the notebook shows the network's code, a reason for every part, the settings with "tested" or "not tuned", and saved outputs.** The brief asks for these; the notebook had none of them.

## 2026-12-26 (daily task, 06:30 - 15:30): the last results, once in every text
- **New networks:** all 15 passed the rule fixed on 24 Dec (0.917 of clear dips, limit 0.906; upside-down 2.0%, limit 3%), so they searched sectors 31-36: no new candidate.
- **Final totals:** 76,791 light curves, 47.7 planets with one or two transits expected, 16 found = 14 known (12 different) + 2 new; 12 unclear.
- **Known planets as a check:** 18.7 expected, 13 found (range 13-24). It failed before the last search (14.8 and 9). The texts now say "may be too high" instead of "is too high".
- **Tuning (run 27):** no real difference between the settings, nothing replaced. **AstroNet with the same new training (run 26):** lead 2.7 points (0.2 to 5.5) on the development stars; the main number stays 1.4.
