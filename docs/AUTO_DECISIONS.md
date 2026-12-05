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
