# AI usage log

The course policy requires disclosing AI use. This log is the source for the appendix in the final
notebook. Add a line whenever AI help is used, and record Adir's own decisions and changes.

| Date | Tool | What the AI did | What Adir decided / changed |
|---|---|---|---|
| 2026-11-22 | Claude (Anthropic) | Literature and dataset research for project ideas (`docs/research_report.md`). | Chose the single-transit exoplanet hunter and set the goal of a real contribution (ExoFOP candidates). |
| 2026-11-22 | Claude (Anthropic) | Wrote the infrastructure: environment, data download, preprocessing, transit injection, dataset, box-search baseline, tests, scripts. | To be filled in as Adir reviews and changes the code. |
| 2026-11-25 | Claude (Anthropic) | Explained why free Colab can't run on a schedule and proposed Kaggle; wrote the design and build plan; built the M-dwarf target list (`targets.py`, scripts 04-06), fast direct-URL download, deep-dip screen, per-star transit injection, test-split baseline, Kaggle sync/run scripts and GPU notebook, the 09:00 scheduled task; 24 new offline tests. | Chose Kaggle over Colab; chose M dwarfs in the newest sectors (99-108); chose per-star TIC radius and density for injected transits; chose the 09:00 run time; approved the design. |
| 2026-11-25 | Claude (Anthropic) | Ran the full download, the deep-dip screen, a rotation check (`scripts/07_rotation_check.py`) and the M-dwarf baseline; uploaded the light curves to Kaggle. Built the proposal deck (`presentation/`: slides, figures from our data, a draft of the Hebrew speaker notes). | Asked for a deck in the style of his pelvis project; chose the proposal (7 Jan) as its purpose. The architecture slide shows his planned approach with the details marked open. Speaker notes and wording are his to rewrite. |
