# Plan

Proposal due 7 Jan 2027. Final submission 14 Feb 2027.

| Weeks | Dates | Work | Status |
|---|---|---|---|
| 1 | 22-28 Nov | Infrastructure: environment, download, preprocessing, injection, dataset, box baseline, tests | done |
| 2-3 | 25 Nov - 12 Dec | Target sample chosen (M dwarfs, sectors 99-108, SPOC 2-min). Bulk download. Dip screen. Baseline numbers on the real sample. Kaggle GPU + daily 09:00 task. | done 25 Nov: 17,284 light curves, 9,174 clean stars, baseline AUC 0.61 |
| 3-6 | 13 Dec - 2 Jan | Design and train the model (CNN + transformer + physics decoder). AstroNet-style CNN baseline (first Kaggle training job). | designed and built 29 Nov (TransitUNet, AstroNet baseline, training job); training runs, ablations and ensemble next |
| 6 | 3-7 Jan | Write and submit the proposal | deck drafted 25 Nov (`presentation/`) |
| 6-9 | 8-24 Jan | Search the target sample. Vetting checks. Recover known single-transit TOIs. | |
| 9-12 | 25 Jan - 14 Feb | Evaluation, final notebook, video, AI appendix. Submit. | |
| after | Feb-Mar | ExoFOP submission (CTOIs), Zenodo release, optional Research Note | |

## Next decisions
1. Target sample (see CLAUDE.md, "Open decisions").
2. Cadence and window length.
3. Architecture details.
