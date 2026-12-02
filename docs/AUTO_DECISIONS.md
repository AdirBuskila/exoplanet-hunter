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
