# For Adir: what only you can do

(AI-assisted: written by Claude, 26 Dec 2026.) `docs/AUTO_DECISIONS.md` has more than 100 decisions with a "to review" note. Nobody can review that in one go, and you don't have to.
These are the ones that carry the project. About 15 minutes each. **Answer in your own words, in Hebrew or English, badly written is fine**: your answers become the
`[ADIR: ...]` parts of the video, the notebook text and the AI appendix. The course allows AI-written code, but the understanding and the analysis must be yours.

## Dates
| When | What | Who |
|---|---|---|
| **Thu 7 Jan, 11:04** | Hand in the proposal on Moodle (see "Proposal" below) | you |
| Sun 10 Jan | Numbers are frozen: no new training, search or test after this | done (28 Dec) |
| 10 - 24 Jan | Your answers below; rewrite the notebook text and the video script | you, with Claude's help |
| 24 Jan - 7 Feb | Record and upload the video (10-15 minutes) | you |
| **Sun 14 Feb, 18:05** | Links to the notebook and the video on Moodle | you |

## The seven things to understand and answer
| # | Decision | Read first (5 min) | Your answer |
|---|---|---|---|
| 1 | **Real noise, artificial planets.** Why not train on real single transits? What can go wrong when training and test transits come from the same recipe? | `MODEL_EXPLAINED.md`, start; `results/known_single_transits_2026-12-16.md` | |
| 2 | **The network.** Why convolutions first, then a transformer, then a decoder? On new stars the transformer finds hardly more dips (0.6 points, not proven): why keep it? | `MODEL_EXPLAINED.md` with its seven questions; `results/fresh_stars_2026-12-26.md` | |
| 3 | **The physics head.** You wanted it. It first hurt detection. What was the cause, and what does "stop the gradient" mean? | `MODEL_EXPLAINED.md`, "The stop" | |
| 4 | **The comparison.** The lead over AstroNet was 3.6 points on the first test stars and is 1.4 on new ones. Why did it shrink, and why is there none on real transits? | `results/fresh_stars_2026-12-26.md`, README table | |
| 5 | **The upside-down test.** Why must every alarm there be false? You chose to train with such noise although the trial missed the limit narrowly (2.3% against 2%). Why? | `results/flipped_noise_2026-12-13.md` | |
| 6 | **Fewer planets than expected.** Which explanation do you believe, and which one can't you exclude? | `results/second_dip_2026-12-23.md`, README | |
| 7 | **The good dips.** Look at the pictures of the 2 "keep" stars yourself (private folder `results/candidates/`). Do you agree? The judge so far was Claude. | the sheets in the search folders | |

For the AI appendix also: what you checked yourself, one thing you disagreed with, and what you would do differently.

## Proposal (`proposal.docx`, written 13 Dec)
It is complete. Two statements are older than the project now; change them only if you like, because a proposal may describe a plan:
- "the flipped light curves overstate the false-alarm rate ... A retraining ... is being tested": done; false alarms on upside-down windows fell from about 10% to 2%.
- "in the newest TESS sectors (99-108), which no published search has covered yet": we have not proven that nobody covered them. Safer: "for which we found no published single-transit search".
Also check the sentence "reviews and can explain every part of the pipeline": it is about you, so it must be true when you sign it.

## Small things that need your hands
- Done 28 Dec: the notebook ran on Colab with your account, all 18 code cells. NASA's archive failed once; the download now tries again by itself.
- The PC restarts without warning (since 3 Nov, before this project existed). Keep it on the charger and have the hardware checked before you record the video.
- Around 1 Feb: the eclipsing binary (you decided on 16 Dec to report it to ExoFOP). Ask their help desk first: since 2026 ExoFOP takes planet candidates only after a peer-reviewed publication.
