DRAFT by Claude (AI), 15 Dec 2026, updated 26 Dec 2026, for Adir to check, correct and rewrite. Not Adir's own words. Nothing here is final.

# Appendix: use of AI in this project

Source: `docs/AI_USAGE.md` (one row per working day) and `docs/AUTO_DECISIONS.md` (every decision the AI took alone).

## Tool
Claude (Anthropic), used through Claude Code: in chats with me, and since 2 December as a scheduled task that works without me
(once a day at first, six times a day since 13 December, three times a day since 26 December).

## What the AI did
| Part | AI's share |
|---|---|
| Idea and literature | Searched the literature and proposed project ideas |
| Code (data, models, training, search, vetting, notebook, tests) | Wrote it; new code is marked `# AI-assisted (Claude)` |
| Architecture (TransitUNet) | Proposed it, with the reasons, and built it |
| Experiments | Set up and ran the Kaggle trainings, computed the results and tests |
| Looking at candidate dips | First judgement of every candidate, from the pixel images and other sectors |
| Texts | Drafted the proposal, the notebook text, the slides and the Hebrew speaker notes |

## What I decided
- The topic, and the goal of a real candidate list.
- The stars: M dwarfs in TESS sectors 99-108. The GPU: Kaggle.
- The physics decoder as a second head of the network.
- More seeds before judging the physics head; then to try detaching it instead of dropping it.
- The search: every star is scored only by networks that never saw it (cross-fitting); light curves are flipped after cleaning
  for the false-alarm test; up to 25% missing data is allowed.
- The noise test: train with flipped light curves too, although the trial missed the agreed limit narrowly (2.3%, limit 2%).
- The rule for the score cut of every search (at most 0.01 upside-down noise events per light curve), set in a chat on 13 Dec in which I asked the AI to pick the best options. **[Adir: check that this is how you remember it.]**
- To report the eclipsing binary to ExoFOP himself, around February 2027.
- To pause heavy work on my PC when I need it (17 Dec); the AI waited instead of going on.
- To let the AI work alone and merge its own changes, with a log of every decision.

## What the AI decided alone
Since 2 December many smaller choices, for example: the limits of the vetting checks, which ablations to run, which candidates to
reject. All are in `docs/AUTO_DECISIONS.md` with the evidence and a "to review" line.
**[Adir: say here which of these you reviewed, and what you changed or disagreed with.]**

## How I checked the work
**[Adir: only you can write this. For example: which code you read, which results you recomputed, which candidates you looked at.]**

## Mistakes the AI made (found and corrected)
- The physics head was designed without the star's noise level, so its planet size was useless. Found on 17 December with real transits; the repaired version (run 20, 19 December) cut the size error on artificial transits from 28% to 6% without losing detection.
- The first AstroNet baseline was trained too briefly, so our lead looked larger than it is (about 4 points after a fair training).
- The first search gave far more false alarms on flipped light curves than expected, because the networks had never seen any.
- Two "repeating planets" were known planets on neighbouring stars; two "perfect" dips were stars that fade irregularly.
- The AstroNet baseline sometimes did not start to learn (the signal vanished in the untrained network). After a fix (He weights, batch normalization)
  the strongest version became the baseline, and our lead shrank from 4.6 to 3.6 points. (16 Dec)
- For four weeks all versions were compared on the same test stars. On 7,074 new stars the lead over AstroNet is 1.4 points, not 3.6, and the transformer's gain of 2 points is 0.6 and no longer proven; found in an audit. The README had also set the box search's result for one strength of dip (11%) next to the networks' overall result; on equal terms it finds 67%. (26 Dec)
- Passing asteroids made fake dips that the light-curve checks could not see; found by looking at the pixel images, a new check removes them. (16 Dec)
- All results came from artificial transits. On 272 real known transits there was no measurable lead over AstroNet; the report now says both. (16 Dec)
- The estimate of how many planets we should find counted short dips (under 1.5 hours) as findable; on known planets the search found 0 of 119. (17 Dec)
- One "good" dip was stray light behind a data gap; a new caution marks such dips. (17 Dec)
- A dip that repeats every 10.7 days was first judged "good" by eye. A fit over all sectors showed that it only grazes its star and is probably a small star or a brown dwarf, not a planet. (21 Dec)
- Two slides of the video draft still showed old numbers after the results had changed; the planet slide now reads them from the results file. (21 Dec)
- The networks were trained with at most one dip per window, so stars with two transits close together score too low. This was a design choice of the AI that nobody questioned until known planets were missing. (23 Dec)
- An "unclear" dip was a transit of an already listed object. The AI had written that no period below 100 days fits; NASA's own list had the right one (65.5 days). (24 Dec)
- The video draft was said to have 1,350 words; it had about 1,800. (24 Dec)

## What I learned from working this way
**[Adir: your own words.]**
