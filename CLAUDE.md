# Single-Transit Exoplanet Hunter — notes for Claude

Final project of Adir Buskila for the Deep Learning course (HIT, course 60311, lecturer Idan Tobis).
This file is the hand-over for future chats. Keep it current when decisions change.

## Goal
Find planets that TESS saw cross their star only once ("single transits") or twice far apart ("duo
transits"). Standard pipelines look for repeating dips and mostly skip these. Adir also wants a real
scientific contribution: a vetted list of new candidates submitted to ExoFOP, and possibly a short
Research Note (RNAAS). Candidates are "candidates not on ExoFOP as of <date>", never "discoveries";
confirmation needs follow-up by other teams.

## Course requirements and dates
- Individual project. Novel application, CUSTOM architecture with justification, dataset with
  preprocessing/augmentation, PyTorch notebook shared publicly, at least one baseline, analysis of
  challenges and future work, 10-15 minute YouTube video.
- Proposal due Thu 7 Jan 2027 11:04. Final submission Sun 14 Feb 2027 18:05 (Moodle).
- Course Moodle: https://md.hit.ac.il/course/view.php?id=27857
- AI policy (binding): AI-written code is allowed if it is marked (`# AI-assisted (Claude): ...`),
  understood by Adir, and described in an AI-usage appendix. Hiding AI use, or submitting AI work with
  no understanding or contribution from Adir, is an integrity violation. Adir, 16 Dec: there is
  NO oral exam, only the video; frame explanations around what he says there. So: explain what you build, keep `docs/AI_USAGE.md` current, and leave design
  decisions and written analysis to Adir (ask him; edit his answers for accuracy, don't invent them).

## Planned approach
- Model (built 29 Nov, design `docs/superpowers/specs/2026-11-29-model-architecture-design.md`):
  TransitUNet = 1D U-Net encoder (1024 -> 64 tokens) + 4-layer transformer bottleneck + decoder, three
  heads: per-time-step transit logits, window logit, physics head (Rp/Rs, b, duration, t0 -> the
  differentiable transit model in `torch_transit.py` redraws the dip). 1.6M parameters.
  Adir decided: physics decoder = second head. Everything else was Claude's proposal that Adir accepted
  without reviewing details; walk him through it before he defends it.
- Training data: real TESS light curves + synthetic transits injected with `batman`.
- Baselines: box-search matched filter (done, `baseline.py`), AstroNet-style 1D CNN (`model.AstroNetCNN`).
- Evaluation: injection-recovery completeness vs SNR/depth, ROC AUC, recall at 1% FPR, calibration,
  recovery of known single-transit TOIs (109 in the ExoFOP table on 2026-11-22).
- Training: injected transits + synthetic flares/spots as negatives (`augment.py`), SNR curriculum
  (floor 15 -> 0 over 60% of epochs), time reversal, ensemble of 5 + temperature scaling planned.
  "Findable" = SNR >= 7; checkpoints chosen by val recall at 1% FPR on findable transits.
  Ablations planned: no recon loss, no physics head, no flares/spots.
- **The full diary of all runs is in `docs/HISTORY.md`** (read the part you need, not all of it). Below: the state on 17 Dec 2026.

### Open work after the pause (Adir paused heavy work 17 Dec 18:50; said the PC is free 20 Dec ~13:50 via a PR comment)
- 20 Dec 17:30 run: pause block removed, full test suite 359 passed on `auto/2026-12-20` (after rebuilding `presentation/video_DRAFT.html`), PRs 43-46 merged.
  The search of sectors 79-84 was restarted (same command; "injected" goes on from the saved parts): `20_search_local.py --models data/processed/models_cf_inv
  --catalog-dir data/catalogs_s79_84 --lc-dir data/processed/lc_s79_84 --out results/kaggle/2026-12-17/local_search_s79_84`. Then its report and cut, as for 85-88.
- Done in the same run: script 38 with run 19's wide models (long real transits 17% -> 61%; run 19 decision stands, `results/known_single_transits_wide_2026-12-20.md`;
  script 38 overwrites `data/processed/known_transits/scores.npz`: final detectors' scores restored from `run17_backup/`), script 42 `--models` on run 20 (real depth error 445% -> 12.0%,
  `results/physics_head_noise_2026-12-20.md`), blind look judged by a fresh agent (planets 9 keep / 11 unclear / 0 reject, noise 4 / 6 / 10, `results/blind_look_2026-12-20.md`).
- 20 Dec 21:30 run: 79-84 search DONE (6,452 light curves). Cut 0.97 by Adir's rule (0.96 gives 0.0107 flipped events per light curve); 126 dips on 58 stars, 6 pass all checks;
  by eye 1 keep (a dip that repeats every ~10.7 d over 2 years: periodic, outside the single-transit niche), 2 unclear (stars with a listed object), 3 rejected; private
  `results/candidates/search_2026-12-20_s79_84/` (by_eye_2026-12-20.csv). Expected yield at 0.97 only 3.1 planets with 1-2 transits (6.5 at 0.9): noisier sectors, cut costs more.
  Script 27 on runs 19-20: depth_in_noise -0.1 point (95% -1.3 to +1.3) over stars; wide -1.0 (-2.6 to +0.5). Decisions stand.
- 21 Dec 09:30 run: PERIOD FIT (`period_fit.py`, `50_period_fit.py --star R M`; tested on 24 confirmed planets, script 51, `results/period_fit_check_2026-12-21.md`: size within 10% for 22). The periodic keep of 79-84 is
  a real 10.7 d signal but grazing and at least ~15 Earth radii: downgraded to "probably a small star or brown dwarf" (private note in `results/candidates/period_fit/`). So 79-84 has 0 keeps.
  The course notebook now trains with `depth_in_noise` (sections 5-7; `plot_steps` did not hand over the noise level: fixed); run 21 = that notebook on a Kaggle GPU: every cell ran (6 min); at that scale the size error is no better than the old head's (25% vs 19%, 44 dips), and the notebook says so.
- 21 Dec 13:30 run: STAR-NOISE TEST (`variability.py`, script 52, `results/star_noise_2026-12-21.md`): a noise model of each star does NOT separate planets from noise that passed the checks (AUC 0.55 at equal
  strength, 257 + 257 dips). No verdict changed; don't try more light-curve-only tests on the unclear dips, they need new data or pixels. Expected yield with 79-84: 19.1 planets with 1-2 transits, found 7 known + 1 good
  (chance 0.4-0.9%). README, notebook text, video draft, PLAN updated. Full tests fastest as 5 parallel pytest processes over the test files (~1 min).
- 21 Dec 17:30 run: FINAL FIGURES: `53_report_figures.py` draws five pictures (`docs/img/results/`) from `results/figures_data.json`; `--collect` rebuilds that file from the raw runs (only on Adir's PC). After a new search or
  yield table: add it to `YIELDS` there, run `--collect`, then `presentation/make_video_deck.py` (its planet slide reads the same file) and `19_build_notebook.py`. Run 22 = the notebook with these pictures: every cell ran (21 Dec, 0.2 GPU h).
- 21 Dec 21:30 run: UNIT MISTAKE IN EXOFOP'S CTOI TABLE: 1,084 community entries (almost all user "montalto", also "cloutier") list the transit length in DAYS under "hrs"; `exofop.durations_in_days` repairs it, `54_recheck_exofop.py`
  matched all six searches again (`results/exofop_units_2026-12-21.md`): one unclear dip of 79-84 is a listed CTOI (P 17.8 d, confirmed by `50_period_fit.py`). Unclear dips now 8 (4 in 99-108, 4 in 79-98). The other one of 79-84 sits on a
  star with a single-transit TOI; whether both dips are one planet stays open (depths 2 sigma apart; periods of 167 d and more have no data at the other times). Sector 110 is not out yet (21 Dec).
- 22 Dec 09:30 run: PRIVACY CHECK `55_public_check.py` (`--history` for all commits): fails when a public file singles out a star that was judged by eye; `tests/test_public_check.py` runs it in every full test run.
  History is clean; five untracked logs in `results/daily/` named private stars, so `results/daily/*.log` is now git-ignored. SHORT DIPS (`results/short_dips_2026-12-22.md`): retraining for dips < 1.5 h would add at most ~1 planet
  with 1-2 transits (19.1 -> 20.0): not done, don't propose it again. A fresh clone set up as the README says passes all tests. Sector 110 is still not out (22 Dec).
- 22 Dec 13:30 run (the PC slept 15:06-19:04, finished ~20:20): SECTORS 73-78 SEARCHED in two halves (`results/sectors_73_78_2026-12-22.md`; private `results/candidates/search_2026-12-22_s76_78/`, `_s73_75/`): cuts 0.91 / 0.96, 0 keep, 1 unclear,
  2 rejected (many stars had weak events at that moment). TOTAL NOW: 20.7 planets with 1-2 transits expected, 10 found = 9 known + 1 keep (chance 0.7-1.6%); the 9 are 8 different planets (TOI-198.01 was found in two searches). Unclear dips 9 (4 in 99-108,
  5 in 73-98). These numbers replace "19.1 / 7 known / 0.4-0.9%" below. (73-78 have few, faint M dwarfs; sectors 1-60 do not, see the next entry.) FASTER SEARCH: `20_search_local.py --variant real|inverted|injected --threads 5` as three
  processes, then once without `--variant` (~20 min for 2,200 light curves). README, notebook, figures, video draft updated; notebook text changed only, so it was not run again on Kaggle.
- 22 Dec 21:30 run: SECTOR RANKING from star lists alone (`56_sector_ranking.py`, `results/sector_ranking_2026-12-22.md`): sectors 1-60 are rich (~119 planets with 1-2 transits expected in 1-72; factor 2 uncertain per block), 70-78 the poor exception.
  NEXT: SEARCH 25-30 (rules fixed in AUTO_DECISIONS, 22 Dec 21:30). Download started: run `34_new_sector.py --sector N` for N = 30 29 28 27 26 25 until each has `data/catalogs_s0NN/complete.txt`; then `--merge 28 29 30 --name s28_30` and
  `--merge 25 26 27 --name s25_27`, search with `--variant` x 3, then as for 73-78. Then add the yields to script 53. Most finds there will be known objects.
- 23 Dec 01:30 run: ONE COMMAND PER BLOCK, `57_sector_block.py --sectors 28 29 30 --name s28_30 --date 2026-12-23 [--wait]`: merge, search (3 processes), report, cut by Adir's rule, vetting, yield; finished steps are skipped, so the same
  command WITH THE SAME DATE continues after a stop. The cut it computes equals the one used in all six earlier searches. It was left running in the background for s28_30, then s25_27 (logs `results/daily/block_*_main.log`), waiting for the downloads
  (~640 light curves/h per process, two at a time: about 10 h for all). `download_retry.log` = helper that fetches the few failed files. If these processes are gone: finish the downloads (`34_new_sector.py --sector N`, 25-30), then start the two
  commands again. What stays by hand: the look by eye, the result page, YIELDS in script 53.
- 23 Dec 05:30 run: script 57 now also draws the pictures for the look by eye (sheets + other sectors, private `sheets_candidates/`, `other_sectors/`). The s28_30 process started before this change: when it has finished, start its command
  once more (it only adds the pictures); s25_27 gets them by itself. Script 53 now prints the chance of finding so few planets (Poisson, 14% log-normal error of the frequencies; gives the published 0.7% / 1.6%): use it for the new total.
  Sector 27 is partly fetched early by a helper (`download_s27_early.log`) that stops when the older loop reaches 27.
- 23 Dec 09:30 run: SECTORS 28-30 SEARCHED (6,512 light curves, cut 0.97, 32 dips, 0 pass all checks, so nothing to look at; page `results/sectors_25_30_2026-12-23.md`, its 25-27 column is empty). Totals so far: 25.9 expected, 10 found (0.03% / 0.2%).
  README, figures, notebook and video still show the totals of 22 Dec (20.7): update them ONCE, when 25-27 is in (add BOTH blocks to `YIELDS`, then script 53 `--collect`, `make_video_deck.py`, `19_build_notebook.py`). REAL vs ARTIFICIAL transits
  (`58_real_vs_injected.py`): average rank of real ones 0.43 (0.34-0.51), no proven difference; for 1-2 transits 22% above the cut against 33% of equal artificial ones, so the expected numbers may be up to a third too high. Always say this next to the
  shortage. Script 49 rerun with all searches (12.4 known expected, 9 found, passes); add new blocks to its `SEARCHES`. TOI-785.01 has a wrong length (30 h) in the catalogue.
- 23 Dec 13:30 run: SECTORS 25-27 SEARCHED (7,415 light curves, cut 0.92, 19 dips pass the checks; by eye 1 keep, 4 unclear, 14 rejected; private `results/candidates/search_2026-12-23_s25_27/`). The keep is PERIODIC (~18 d, five dips over six years, not on
  ExoFOP 23 Dec; private `results/candidates/period_fit/note_2026-12-23.md`). TOTALS NOW: 37.4 planets with 1-2 transits expected, 11 found = 9 known + 2 keeps; unclear dips 13. These replace all older totals; README, notebook text, figures, video draft are updated.
  OUR ESTIMATE FAILS ITS CHECK: known planets with 1-2 transits 14.8 expected, 9 found (10-20); sectors 25-30 alone 5.4 and 0. Never say again that the estimate holds on known planets or that the shortage is a fact about the stars. BUG fixed in
  `period_fit.frequency_periods` (trial periods too coarse; only scripts 50/51 used it, `repeats.py` is right); script 50 has `--mask START END` and `--edge-d`.
  NEXT (after the 17:30 run below): the new keep: papers (not on ExoFOP nor in NASA's ps table, 23 Dec; whole tables only, never send its number), finer size fit (grid starts at Rp/Rs 0.05), TRICERATOPS.
- 23 Dec 17:30 run: CAUSE FOUND why known planets are missed (`results/second_dip_2026-12-23.md`, scripts 59 + 60, each run as 4 `--part i/4` processes, then once without): the networks were trained with at most ONE transit per 7-day window; a second equal dip
  1-3 days away lowers the share above the cut from 61% to 39% (paired, -28 to -17 points). Not the cause: brightness, slow noise, wrong catalogue depths. Known planets with 1-2 transits: no other known transit within 7 d 8.4 expected, 9 found; with one 6.4 and 0 (split made
  afterwards). So the estimate holds for LONE planets (this replaces "never say that it holds"); 37.4 is too high by an unknown amount, and this effect alone does not close the gap to 11.
  DONE 21:30 (next entry): search the 1,314 light curves of known planet hosts again with their catalogued transits taken out (`take_out` in script 60, `catalogued_transits` in 59; ~15 min in 4 processes). Rules fixed in AUTO_DECISIONS (23 Dec 17:30).
- 23 Dec 21:30 run: KNOWN HOSTS SEARCHED AGAIN without their known dips (`61_known_hosts_again.py`, `results/known_hosts_again_2026-12-23.md`): 1,255 light curves, 4 new dips, 0 left. Totals unchanged (37.4 expected, 11 found, 13 unclear). Don't propose it again; no
  retraining with two transits per window for now. Catalogue periods drift: for ~1 in 10 known planets the predicted time is off by half a transit or more (the check of the estimate is not affected). Script 15 has `--pool` (all events of the search, for the
  many-stars test), script 28 `--period` and finds light curves of every block. The 18-day keep: FPP 6%, NFPP 1.5% (likely, NOT validated), 2.1-2.3 Earth radii (private note). NEXT: its literature check (whole tables only, never send its number),
  then the course deliverables: read notebook, video draft and README once from start to end for consistency.
- 24 Dec 09:20 run (the 05:30 one, started late): LITERATURE CHECK (`62_literature_check.py --fetch` / `--date`, `results/literature_2026-12-24.md`): all 134 SPOC TCE files (`data/raw/tce_tables`) and 12 papers (`data/raw/papers`), compared on this PC.
  One unclear dip of 79-84 is SOLVED (a listed object, P 65.46 d; `KNOWN_LATER` in script 53). TOTALS NOW: 37.4 expected, 12 found = 10 known (9 different) + 2 keeps; unclear 12 (4 in 99-108, 4 in 79-98, 4 in 25-27). These replace "11 found / 13 unclear".
  The 18-day keep: no paper names it; SPOC found its first dip with a wrong period (private note; paired with the sector's end). Stays keep. RUN SCRIPT 62 for every new keep or unclear dip. Open: the full tables of T16 (arXiv:2604.18579), RAVEN (2603.22597), ExoMiner++ are not
  in the arXiv files; VizieR (Strasbourg) was down. Video draft: 1,700 words (its header had said 1,350), part 7 shortened. NEXT: those tables if they are public as whole files; then the notebook text read once more by a fresh eye.
- 24 Dec 09:30 run: LONG TABLES DONE (Zenodo files `data/raw/papers/zenodo*`, script 62 reads them; T16 by position): no new hit, totals unchanged. Never write an exact period of a private dip in a public file (script 55 now checks). Searched in all: 64,211 light curves.
  RUN 23 (`unet_detloc_noise_two_s0-4` = run 20's detector + `p_second_transit: 0.3`, two transits in one training window; outputs `results/kaggle/2026-12-24/outputs`): WORKS, NOT FREE. With an equal neighbour 0.23 -> 0.67 found, alone 0.65 both;
  findable R@1% 0.878 against 0.897 (limit 0.887; star bootstrap -0.045 to +0.003). Not adopted; run 24 replaced it (`results/two_transit_training_2026-12-24.md`). Told in notebook section 11, README, video draft.
  RUN 24 (`unet_detloc_noise_two10_s0-4`, `p_second_transit: 0.1`, same outputs folder): WORKS AND FREE by the rule, narrowly. Neighbour 0.23 -> 0.58, alone 0.66, findable R@1% 0.888 (0.870-0.906; bootstrap -0.027 to +0.008). RECOMMENDED TRAINING NOW = run 24's settings
  (code default still 0; the 15 search networks are older; no search repeated). Page `results/two_transit_training_2026-12-24-dose10.md`. Say "no clear loss", never "no loss". No more doses. NEXT GPU run: nothing planned; job.yaml still holds run 24 (its "finished" note goes in with the next run).
- 19 Dec 00:01 UTC: run 19 (wide transits) pushed to Kaggle as soon as the GPU week reset; collected 03:00 UTC. By its fixed rule the NORMAL training stays (detector -1.04 points on M dwarfs, AstroNet -2.0;
  `results/wide_transits_2026-12-19.md`). Still to run when the PC is free: script 38 with `unet_detloc_wide_s*` / `astronet_norm_wide_s*` (results/kaggle/2026-12-19/outputs) on the real transits, as information.
- 19 Dec 05:41: run 20 (repaired physics head, 10 models, ~3 GPU h) collected 06:22 UTC (2.76 GPU h). PASSES its rule: recall 0.897 = 0.897, Rp/Rs error 28.2% -> 6.4%
  (`results/physics_head_run20_2026-12-19.md`). Redraw loss not useful by its rule (only t0 0.4 min better). Searches not repeated. No GPU job queued after it
  (nothing useful is ready without a data sync, avoided during the pause). Still to run when the PC is free: scripts 27 and 42 with `unet_detloc_noise_s*`.

### Detector (settled)
- TransitUNet with `model_kw: {detach_locator: true}`, trained with `pipeline: {p_neg_invert: 0.25}` (flipped noise as negatives). Adir chose: keep the physics head, then try detaching it; run 6
  showed that joint training costs 4 points of detection and that detaching at the locator gives them back.
- Main number: findable recall at 1% false alarms 0.897 against 0.862 for the best AstroNet (batch norm): lead 3.6 points (1.4 to 5.7 over stars), one network against one. Groups of five: 2.2 points
  (0.2 to 4.6). Always name both. On 272 REAL known transits (mostly Sun-like stars) there is no measurable lead (79.5% vs 83.3% up to 9.2 h). Longer transits are mostly missed; training with longer transits (run 19) costs 1-2 points on M dwarfs, so it is not used.
- The transformer: +2 points (not proven over stars), clearly better at locating, not a matter of size; only it uses the order of the far light curve (10 points beyond the control; never quote the raw losses).
  Redraw loss, synthetic flares/spots: no measurable benefit.
- Physics head: duration and mid-time are right. In the models the searches used its DEPTH / Rp/Rs IS USELESS (never told the noise level): never use the column `rp` of search outputs; sizes come
  from the trapezoid fit. Cure `model_kw: {depth_in_noise: true}` (still off by default in code) is the RECOMMENDED setting since run 20 (19 Dec): Rp/Rs error 6.4% instead of 28.2%, same recall,
  b slightly worse (0.178 vs 0.165). The redraw loss stays on but has no measurable benefit.
- A score of 0.96 is not "96% planet" (about 13% for one window at the real rate). Adir's rule for the cut: lowest score with <= 0.01 flipped noise events per light curve.

### Searches (all with the 15 `cf_inv_f{fold}_s{seed}` models; each clean star is scored only by its own fold's models)
- Fold table `data/catalogs/crossfit_folds.csv` (sha256 9df074d19c1ab4cc824a5a5eb85aa51e28039f015603d3703a24087b85011e9b): NEVER rewrite it, nor `data/catalogs/exofop_toi.csv` (the trained models' masks depend on both).
- Sectors 99-108 (main list, search 2): cut 0.96, private `results/candidates/search_2026-12-15/`: 1 star "keep", 4 unclear. Sectors 89-98 ("older"): cut 0.97, 0 keep, 1 unclear. Sector 109: nothing.
  Sectors 85-88 (17 Dec): cut 0.93, 0 keep, 2 unclear, private `results/candidates/search_2026-12-17_s85_88/`.
  Sectors 79-84 (20 Dec): cut 0.97, 0 keep (the periodic one was downgraded 21 Dec: grazing, too large), 1 unclear (the second was a listed CTOI), private `results/candidates/search_2026-12-20_s79_84/`.
  Expected yield together 19.1 planets with 1-2 transits (16.0 without 79-84; all checks included, `results/expected_yield_2026-12-17_all_checks_*.md`); 7 known ones found + 1 keep. Too few (p 0.4-0.9%). Not the reason: the automatic checks (script 47,
  injected planets up to 4 R_earth pass ALL of them in 80-92%, `results/full_chain_2026-12-17.md`), nor the chance to find a dip (script 49: 8.4 known planets with 1-2 transits expected, 7 found, `results/known_planet_yield_2026-12-17.md`).
  The yield table knows nothing about dips < 1.5 h (no injections there): use `33_expected_yield.py --pass-curve results/candidates/full_chain/pass_curve.csv --min-hours 1.5`. The look by eye (script 48) rejects no planet but calls half of them unclear. Don't lower the cut.
- How to search more sectors on the CPU (no GPU needed): `34_new_sector.py --sector N` (safe to repeat until `data/catalogs_sNNN/complete.txt` exists), `34_new_sector.py --merge N M ... --name <name>`,
  `20_search_local.py --models data/processed/models_cf_inv --catalog-dir data/catalogs_<name> --lc-dir data/processed/lc_<name> --fold-sha256 9df0...11e9b --out results/kaggle/<date>/local_search_<name>`
  (1.5-5 h; every finished part is kept in `<out>/parts/`: start the same command again after a stop), `10_search_report.py --outputs <out> --rules 0.5 45 --lc-dir --catalog-dir --md results/search_<date>_<name>.md --private
  results/candidates/search_<date>_<name>`, `15_candidate_table.py --events <private>/events.csv --min-score <cut> --date <d> --lc-dir --targets data/catalogs_<name>/mdwarf_targets.csv --centroid`,
  `33_expected_yield.py --lc-dir --targets --md`, then sheets (18), other sectors (23), and a look by eye. The main list and folds never change.
- Vetting = `15_candidate_table.py` (light-curve checks, neighbours, ExoFOP, VSX, centroid, source star, dippers, many stars at once, asteroids/background, caution `uneven_sky` = stray light, mostly after gaps). Always look at a star in ALL its sectors
  (script 23's pictures) before believing a dip. TRICERATOPS (28) is information only. A matching second dip is NOT evidence (17-42% by chance).
- SIZE AND PERIOD FROM ONE DIP (17 Dec): `single_period.py`; tested on 64 real planets with published periods (`44_period_from_one_dip.py`, ranges honest, typical period error x1.25). ExoFOP's period of a planet seen twice
  is often only the gap between the two dips (2-58 times too long): never use it as the truth. `45_candidate_facts.py` writes private fact sheets (`results/candidates/facts/`, 6 stars done, for the one of S89-98 the fit failed; `--targets` for other sectors).
- SECTORS 79-84 (the second half of 79-88): downloaded and merged as `s79_84`; the search was started 17 Dec 16:03 and stopped with that run. Start it again until `summary_local.json` exists (it continues):
  `20_search_local.py` as above with `--catalog-dir data/catalogs_s79_84 --lc-dir data/processed/lc_s79_84 --out results/kaggle/2026-12-17/local_search_s79_84`. Then vet (cut by Adir's rule on all light curves of that search).
- Eclipsing binary found behind another team's single-transit CTOI: Adir reports it to ExoFOP himself around Feb 2027; remind him early February, send nothing.

### Kaggle
- Each job is written into `kaggle/job/job.yaml` with a comment block; the watcher only pushes when it or the data changed. Compare runs with `26_compare_runs.py` + `27_star_bootstrap.py`.
- Runs 19-22 are collected; nothing is queued (21 Dec). Comments in job.yaml count as a change: add a finished run's result there only when writing the next job, or it is pushed again. The dataset was synced 17 Dec.

### Deliverables
- `docs/MODEL_EXPLAINED.md` (17 Dec): the network step by step for Adir, with picture and questions (`look_inside.py`, script 46; a test keeps its numbers equal to the code). The notebook has the same picture for its own network.
- Notebook `notebooks/transit_hunter.ipynb` is GENERATED by `19_build_notebook.py` (numbers in `demo.py`); runs end to end on a Kaggle GPU; not yet tried on Colab. `job: notebook` runs the public master's version.
- Drafts for Adir to rewrite: `docs/VIDEO_SCRIPT_DRAFT.md`, `presentation/video_DRAFT.html` (generated by `make_video_deck.py`, rerun after editing the script), `docs/AI_APPENDIX_DRAFT.md`.
- "Reading" parts of results/*.md are written by hand: rerunning a script with the same --md deletes them.

- Prior work to stay clear of: ExoMiner++ (arXiv:2502.09790), ExoMiner++ 2.0 (arXiv:2601.14877),
  Salinas et al. transformer without phase folding (arXiv:2502.07542), Planet Hunters TESS
  (arXiv:2011.13944). Our niche must be narrower: a stellar population and/or the newest sectors.
- Full research report: `docs/research_report.md`.

## What exists (basics of 25 Nov 2026; newer modules are named in `docs/HISTORY.md`)
- `src/transit_hunter/`: `config.py` (paths, PipelineConfig), `catalog.py` (ExoFOP TOI table, known
  transit mask), `targets.py` (M-dwarf list, known-object flags, deep-dip screen helpers),
  `download.py` (direct-URL bulk download -> .npz), `preprocess.py` (clean, bin, detrend, normalize),
  `inject.py` (batman transits, per-star sizes), `dataset.py` (InjectionDataset, split_by_star),
  `baseline.py` (box search, BLS wrapper, metrics), `kaggle_ops.py` (GPU budget, run status).
- `scripts/01`-`07` (catalog, downloads, baseline, target list, bulk download, dip screen, rotation
  check), `08_evaluate_ensemble.py`, `kaggle_sync_data.py`, `kaggle_run.py`; `kaggle/job/` (GPU notebook).
  Later scripts (09-63) say in their first lines what they do and how to run them; each is tested (`pytest -q`).
- Model code (29 Nov): `torch_transit.py`, `augment.py`, `model.py`, `losses.py`, `metrics.py`, `train.py`
  (`python -m transit_hunter.train --smoke` for a tiny CPU run). Kaggle `job: train` runs the list in
  `kaggle/job/job.yaml` (`runs:`), outputs in `results/kaggle/<date>/outputs/<run name>/`.
  After changing code, run `scripts/kaggle_sync_data.py` (full upload incl. lc.zip, ~3 GB) so Kaggle gets
  the new wheel; otherwise the job runs old code.
- Data: 17,284 of 17,285 M-dwarf light curves downloaded (2.9 GB, `data/processed/lc`; 1 has no MAST
  file). Known objects: 155 stars. Deep-dip screen (SNR > 15): 1,864 light curves (10.8%), 1,414 more
  stars. Clean: 9,174 stars, 14,438 light curves; split 10,152 / 2,166 / 2,119 by star.
- Box baseline on the clean test split (1,376 stars, 13,608 windows): ROC AUC 0.609, recall 0.13 at
  1% FPR; recovered 0.99 at SNR > 25, 0.73 at 15-25, 0.11 at 10-15, <= 0.03 below 10. 69% of injections
  have SNR < 4. (`results/baseline_mdwarf.json`)
- Dip-screen facts (`results/rotation_check.csv`): known EBs flagged 63%; Tmag < 10 flagged 33% vs 7%
  for Tmag > 14; fast rotators (P < 2 d) flagged 5.3% vs 11.9%. The 2-day detrend does not remove
  spots on stars spinning in ~1 day. Only 1 of the 109 single-transit TOIs is in our sample; our M
  dwarfs host 120 TOIs.
- Kaggle: dataset `transit-hunter-data` holds the light curves (lc.zip) since 25 Nov.
- `presentation/`: proposal deck (reveal.js, same theme as the pelvis-xray-3d deck), 17 slides with
  Hebrew speaker notes (a draft for Adir), `deck.pdf`, figures from `make_figures.py`. Serve with
  `present.cmd` (port 8766); `export_pdf.sh` makes the PDF.

## Decided (25 Nov 2026, by Adir)
- GPU: Kaggle, run daily at 09:00 by a Claude Code scheduled task (Colab can't run unattended).
- Target sample: M dwarfs in the newest TESS sectors, 99-108, SPOC 2-min. Cut: Teff <= 3900 K and
  (logg >= 4.5 or R* <= 0.65 Rsun). 10,743 stars, 17,285 light curves.
- Injected transits use each star's own TIC radius and density (rho = M / R^3); planets 0.8-12 R_earth.
- Design: `docs/superpowers/specs/2026-11-25-mdwarf-data-baseline-kaggle-design.md`;
  plan: `docs/superpowers/plans/2026-11-25-mdwarf-data-baseline-kaggle.md`.

## Open decisions (ask Adir)
1. Review the architecture choices Claude made (design doc) and change any he disagrees with.
(The physics head and the noise test are settled, see "Detector" and "Searches" above.)

## Environment
- Windows 10, no GPU (16-thread CPU). GPU = Kaggle (T4), about 30 GPU-hours/week; we cap ourselves
  at 25 h/week (week starts Saturday 00:00 UTC), logged in `results/kaggle/gpu_hours.csv`.
- Kaggle credentials live in `.env` (git-ignored; `KAGGLE_USERNAME`, `KAGGLE_API_TOKEN` or a `KGAT_`
  token in `KAGGLE_KEY`). Never open or print `.env`. Scripts load it via `kaggle_ops.load_kaggle_env()`
  BEFORE importing `kaggle` (the package logs in on import).
- Kaggle: private dataset `transit-hunter-data` (wheel, tests, catalogs, lc.zip) synced by
  `scripts/kaggle_sync_data.py`; job = `kaggle/job/job.yaml` + `job_notebook.py`, run by
  `scripts/kaggle_run.py`. Kaggle says "complete" even when the notebook failed: `summary.json`
  decides. Queue time is not GPU time.
- 13 Dec (chat, Adir: "full autonomy, more autonomous, speed things up"): the scheduled task now runs SIX times a
  day (01:30, 05:30, 09:30, 13:30, 17:30, 21:30 local), merges its own PRs when tests pass, decides "Adir's call"
  items itself (logged, "to review"), emails once a day (first run after 09:00) plus when Kaggle results arrive,
  and writes course text in Adir's voice only as _DRAFT files. Prompt kept in `docs/scheduled_task_prompt.md`
  (copy of the task's SKILL.md). Safety for overlapping runs: `W\.auto_run.lock` (one run at a time, 3 h),
  `results/kaggle/watcher.lock` (one kaggle_run.py at a time; heartbeat every minute, stale after 15 min;
  `kaggle_ops.lock_held/hold_lock`), and `results/kaggle/pushed_job.json` (a pushed job is remembered until
  collected, so a job that finished while no watcher ran is collected, not pushed over; it is logged with the
  fingerprint it was pushed with). Colab is not used: it cannot run unattended; a second Kaggle account breaks
  Kaggle's rules. The older description of the task below is superseded where it differs.
- Claude Code scheduled task `kaggle-daily-gpu` (rewritten 2 Dec, prompt in
  `~/.claude/scheduled-tasks/kaggle-daily-gpu/SKILL.md`): daily 09:00, FULL AUTONOMY (Adir's choice).
  Runs/collects the Kaggle job, then picks the most valuable next step, does it on branch `auto/<date>`
  (based on the newest open auto/* branch, else master), opens a PR into master, logs each decision in
  `docs/AUTO_DECISIONS.md`, writes `results/daily/<date>.md` and emails Adir a summary. Adir reviews and
  merges the PRs; his PR comments override its choices. Candidate lists stay in git-ignored
  `results/candidates/` (public repo). The PC must be on.
  Since 6 Dec (Adir's choice) it works in its OWN git worktree `..\exoplanet-hunter-auto` (it was blocked
  3-6 Dec by uncommitted chat work in this folder). There `data`, `results\kaggle`, `results\candidates` and
  `kaggle\build` are junctions to this folder and `.env` is a hard link; it runs this folder's venv with
  `PYTHONPATH=src` so its own code is imported. Chat sessions: don't check out an `auto/*` branch while the
  worktree has it (the task detaches at the end of each run).
- `kaggle_run.py` never pushes while a job is queued/running on Kaggle: it waits for that job and collects
  it (3 Dec). A job that never left the queue (timeout or cancelled) is logged with 0 GPU hours.
- Kaggle notebook is `transit-hunter-job-v2` (4 Dec): the old `transit-hunter-job` sat queued ~30 h with
  quota and data fine. If a job queues > 4 h again, suspect the notebook and try a fresh slug. Only GPU
  shape left is `NvidiaTeslaT4` (P100 retired). The quota API prints 30 h as "21600s" (drops the day).
- MAST is often slow: download light curves by direct URL from the per-sector bulk scripts
  (`download.sector_lc_urls`), not with a lightkurve search per star.
- Python 3.12 venv in `.venv` (created with `uv`). Run things with `.venv/Scripts/python.exe`.
- `uv pip install --python .venv/Scripts/python.exe -e ".[dev]"`, tests: `.venv/Scripts/python.exe -m pytest -q`.
- Disk C: about 120 GB free (17 Dec; keep > 50). Downloads delete the FITS after conversion; keep an eye on size.
- The project was moved out of the Google-Drive-synced course folder on purpose. Don't put data or
  the venv back there. Course material lives in
  `C:\Users\Adir\Desktop\BSC\שנה ג\סמסטר א\למידה עמוקה`.
- Git: public repo https://github.com/AdirBuskila/exoplanet-hunter (created 2 Dec at Adir's request),
  branch `master`. Commit and push only when Adir asks. Never commit data, checkpoints or `.env`.

## Working with Adir
- Plain, simple English; explain astronomy and ML terms when they first appear.
- He wants the project to be ambitious, not minimal.
