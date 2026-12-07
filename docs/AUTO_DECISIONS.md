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
