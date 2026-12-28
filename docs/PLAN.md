# Plan

Proposal due 7 Jan 2027. Final submission 14 Feb 2027. Updated by Claude on 26 Dec 2026. What only Adir can do: [`FOR_ADIR.md`](FOR_ADIR.md).

| Dates | Work | Status |
|---|---|---|
| 22 Nov - 12 Dec | Star sample (M dwarfs, sectors 99-108), download, cleaning, artificial transits, box search | done |
| 29 Nov - 16 Dec | TransitUNet and AstroNet, trained and compared with several seeds; parts removed one by one | done |
| 5 - 15 Dec | Search of sectors 99-108 with 15 networks; checks of the dips found | done: 1 star looks good, 4 unclear |
| 16 - 22 Dec | Older sectors 73-98 and new sector 109 | done: no good new candidate, 4 unclear |
| from 22 Dec | Sectors 25-30: many bright stars, about 11 planets expected | done: 1 good dip (repeats, ~18 days), 4 unclear; our expected numbers are too high |
| 24 - 26 Dec | Sectors 31-36, with 15 networks trained the new way (run 25); the last search | done: no new candidate |
| 26 Dec | Audit: main results tested once more on 8,000 never-used stars; notebook shows and justifies the network | done |
| 19 Dec | GPU: run 19 (longer transits), run 20 (repaired physics head) | done: normal training stays; size error 28% -> 6.4% |
| until 7 Jan | Proposal | written; Adir hands it in |
| **10 Jan** | Freeze: no new training, search or number after this | notebook runs on a Kaggle GPU; has runs 19-20 and the repaired size head (run 21) |
| January - 14 Feb | Video, report texts, AI appendix: Adir's own words | drafts exist (`docs/VIDEO_SCRIPT_DRAFT.md`, `docs/AI_APPENDIX_DRAFT.md`) |
| February and later | Code to Zenodo; show the method and the 2 dips to an exoplanet researcher (ExoFOP now needs a peer-reviewed publication first) | open |

Good place to start for the video: [`MODEL_EXPLAINED.md`](MODEL_EXPLAINED.md), the network step by step.
