# Blind test of the look by eye

AI-assisted (Claude), `scripts/48_blind_look.py`, daily task 20 Dec 2026. Counts only; pictures and key stay private (`results/candidates/full_chain/`).

**Question.** We find fewer planets than expected (about 16 with one or two transits; 7 known + 1 good new found). The automatic checks pass 80-92% of
artificial planets (`results/full_chain_2026-12-17.md`), so the last step, the look at the pictures, was the open suspect: does it throw planets away?

**How.** 40 cases, mixed in random order without names: 20 artificial planets that the search found and that passed every automatic check
(light curve and pixels; the dip was put into the pixels too), and 20 upside-down noise dips that also passed every check (pixel movie turned
upside down too). Each case: a light-curve picture and a pixel sheet (2 cases had no pixel sheet). The judge was a NEW Claude agent that saw only the
pictures (not the key, not the code) and judged them with the same rules as the earlier looks: keep / unclear / reject.

| Truth | keep | unclear | reject |
|---|---|---|---|
| artificial planet (20) | 9 | 11 | 0 |
| upside-down noise (20) | 4 | 6 | 10 |

**Reading (written by hand).**
- The look by eye does **not reject planets**: 0 of 20 (95% range 0 to 17%). It rejected half of the noise dips.
- But it **keeps only about half** of them (9 of 20); the rest end as "unclear". In the real searches most open dips are "unclear", so planets can hide there.
  Counting only "keep" as found undercounts by about a factor of two.
- "Keep" is not clean either: 4 of 13 keeps were noise. With about as many noise dips as planets passing the checks, a "keep" is roughly a 2-in-3 planet here.
- What made cases hard (judge's words, shortened): dips on spotted, fast-rotating stars that fall where a low point of the rotation would be; and the
  pixel sheet saying little for weak dips (about half had a "weak" centroid).
- Limits: 20 + 20 cases only; a different judge (fresh agent) than the earlier looks, and without the other-sector light curves that the earlier looks also
  used (those caught two "dippers"); the artificial planets are idealised (no spots on the star change during the dip).

**What it means for "too few planets".** Of the two explanations left on 17 Dec (the look by eye is too strict / such planets are rarer than the Kepler
numbers say), the blind test points to the first in a soft form: the look does not throw planets away, but it parks half of them as "unclear".
The open "unclear" stars of the real searches deserve a second look (other sectors, follow-up), not dismissal.
