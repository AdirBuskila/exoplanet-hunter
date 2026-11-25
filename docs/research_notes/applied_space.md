# Applied / "useful" space deep-learning project opportunities (space weather, SSA, planetary, spacecraft ops)

Scope: undergraduate DL final project, individual, ~2.5 months, needs novelty + custom architecture + >=1 baseline; compute = free Colab (limits already hit) or 16-core CPU, no local GPU. Research done Nov 2026 via web search (19 queries; no full-page fetches, so numbers come from search-result summaries of primary pages and should be re-checked on the linked page before use).

## Q1. Catalogue of candidate ideas: task, dataset, SOTA, novelty, custom-architecture angle, baselines, metrics, compute

### Takeaway
The strongest non-image, low-compute candidates are (a) geomagnetic-index (Dst/Kp) forecasting from OMNI solar wind, (b) SHARP-parameter flare forecasting on SWAN-SF, (c) spacecraft telemetry anomaly detection (NASA SMAP/MSL or ESA-ADB), (d) conjunction risk forecasting on the Kelvins CDM data (221 MB), (e) LEO thermospheric density forecasting (MIT STORM-AI 2025), and (f) satellite pattern-of-life classification (MIT SPLID 2024). Image candidates (SDOBenchmark, Hubble satellite trails, AI4Mars, SPEED+, crater/boulder detection) look great on video but overlap with a CV course.

### Cited Findings

**A. Space weather**

A1. Geomagnetic storm index forecasting (Dst / Kp) from solar wind (time series)
- Prior work: a Bayesian "Dst Transformer" (multi-head attention + Bayesian inference) forecasting Dst 1-6 h ahead from solar wind, giving aleatoric and epistemic uncertainty and beating earlier ML methods on RMSE and R² — [arXiv 2205.02447](https://arxiv.org/abs/2205.02447); [NJIT record, transformer framework for geomagnetic indices with UQ](https://digitalcommons.njit.edu/fac_pubs/269)
- A March 2025 multimodal Transformer forecasts Kp 3 and 5 days ahead by fusing satellite measurements, solar images and the Kp series — [arXiv 2503.23102](https://www.arxiv.org/abs/2503.23102)
- A 2025 physics-motivated XGBoost model forecasts hourly Dst at 4-12 h lead. It is trained on solar cycles 20-24 and tested on the independent cycle 25, using NASA OMNIWeb data. This makes it a strong non-DL baseline and a template for a cycle-25 hold-out split — [JSAI GeoSciAI 2025](https://www.jstage.jst.go.jp/article/jsaisigtwo/2025/GeoSciAI-002/2025_05/_article/-char/en)
- A late-2025 physics-informed LSTM adds cosmic-ray (neutron monitor) data to solar wind, IMF and indices (1995-2020). It reports up to 25.84% better 48 h forecast skill — [arXiv 2512.22003](https://arxiv.org/pdf/2512.22003v1)
- GNet does short-term Kp/ap forecasting from solar wind time series taken from NASA's SSCDA. Its publication year is unconfirmed — [Frontiers 2026](https://www.frontiersin.org/journals/astronomy-and-space-sciences/articles/10.3389/fspas.2026.1835176/full); [ANGEO preprint](https://angeo.copernicus.org/preprints/angeo-2024-20/angeo-2024-20.pdf)
- Data: OMNIWeb hourly/1-min solar wind plus Dst/Kp (NASA, public, CSV/ASCII, small: decades of hourly data are tens of MB). The size figure is from my prior knowledge and was not verified in this session.

A2. Solar flare forecasting from SHARP magnetic parameters (multivariate time series)
- SWAN-SF (Georgia State DMLab): multivariate time series from SHARP vector-magnetogram parameters, more than 4,000 active regions, May 2010-Aug 2018, five temporally non-overlapping partitions. It is hosted on Harvard Dataverse plus a REST API. Data paper: Scientific Data 2020, DOI 10.1038/s41597-020-0548-x. Each sample is a 12 h observation window (60 records at 12-min cadence) with a 24 h prediction window, labelled FQ/B/C/M/X, and the classes are severely imbalanced. Sources conflict on the parameter count (24 vs 51) — [PMC data paper](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7351763/); [Springer Nature community post](https://communities.springernature.com/posts/big-data-from-the-sun-s-active-regions)
- Recent DL on SWAN-SF: contrastive representation learning for extreme imbalance (CONTREX, 2024; EXCON, Nov 2024), synthetic MTS generation for minority classes, and interval-based classifiers for all-clear prediction — [arXiv 2410.00312](https://arxiv.org/pdf/2410.00312); [arXiv 2411.11249](https://arxiv.org/pdf/2411.11249); [arXiv 2105.07532](https://arxiv.org/pdf/2105.07532); [arXiv 2105.01202](https://arxiv.org/pdf/2105.01202); [arXiv 2103.07542 (robust sampling of rare events)](https://arxiv.org/pdf/2103.07542)
- Standard metric is the True Skill Statistic (TSS), also used by SuryaBench's flare task — [SuryaBench arXiv 2508.14107](https://arxiv.org/abs/2508.14107)
- Review of flare prediction (Nov 2025) — [arXiv 2511.20465](https://arxiv.org/pdf/2511.20465)

A3. Solar flare forecasting from SDO images (image or multimodal)
- SDOBenchmark (FHNW i4Ds): 8,336 training and 886 test samples. It is on Kaggle with code at github.com/i4Ds/SDOBenchmark. A third-party index lists about 2.75 GB for the repo, but that is not confirmed as the dataset size — [SDOBenchmark site](https://i4ds.github.io/SDOBenchmark); [GitHub](https://www.github.com/i4Ds/SDOBenchmark); [ecosyste.ms](https://awesome.ecosyste.ms/projects/github.com%2Fi4ds%2Fsdobenchmark)
- Not the same as the Boucheron HMI flare dataset, which is about 537 GB in total (375 GB full resolution, 15 GB reduced PNG) — [Sci Data 2023](https://link.springer.com/10.1038/s41597-023-02628-8)
- SuryaBench (NASA/IBM, arXiv Aug 2025; Scientific Data 2026): ML-ready SDO data May 2010-Dec 2024 at 12-min cadence and native 4096×4096 resolution. Six application benchmarks, including flare forecasting (DS4) with ResNet/AlexNet/MobileNet baselines scored by TSS. It notes the older SDOML is 512×512 — [arXiv 2508.14107](https://arxiv.org/html/2508.14107v1); [Sci Data 2026](https://link.springer.com/10.1038/s41597-026-06552-5); [NTRS PDF](https://ntrs.nasa.gov/api/citations/20250008510/downloads/SuryaBench%20Paper.pdf); [Zenodo record Oct 2025](https://zenodo.org/records/17407005)
- JW-FD_V2: a 15-year multimodal flare-forecasting dataset (2026) — [arXiv 2608.19195](https://arxiv.org/pdf/2608.19195)

A4. LEO thermospheric density / satellite drag forecasting (time series, operationally useful)
- MIT ARCLab Prize 2025 "STORM-AI": given a spacecraft's initial state and the 60 preceding days of space weather (OMNI2, GOES, X-ray, indices), predict the next 3 days of in-situ atmospheric density. NRLMSIS 2.0 (driven by F10.7 and Ap) is the empirical baseline. The full dataset (train, public-eval and private-eval splits) is archived on Harvard Dataverse. 159 participants and 973 submissions. 2nd place was a physics-guided CNN-LSTM-GRU with a 30-day look-back. 3rd place was a compact residual-on-empirical-model approach that did well in G5 (extreme) storms. Reference: STORM-AI paper in *Space Weather* — [STORM-AI wiki](https://2025-ai-challenge.readthedocs.io/en/latest/README.html); [Dataset info](https://2025-ai-challenge.readthedocs.io/en/latest/dataset.html); [Results](https://2025-ai-challenge.readthedocs.io/en/latest/results.html); [ARCLab winners](https://aeroastro.mit.edu/?p=22095)
- Transformer surrogate for thermospheric density, written for the 2025 ARCLab Prize. It includes a residual variant that predicts the gap between observed density and an empirical model — [arXiv 2511.06105](https://arxiv.org/html/2511.06105v1)
- Density truth comes from TU Delft POD/accelerometer drag for CHAMP, GRACE, GRACE-FO, GOCE and Swarm. Related work: thermoNET Neural ODEs for VLEO, and density estimation from SDO EUV images — [arXiv 2405.19384](https://arxiv.org/html/2405.19384v1); [arXiv 2312.06845](https://ar5iv.labs.arxiv.org/html/2312.06845); [MDPI Atmosphere 2025](https://mdpi.com/2073-4433/16/5/539)
- Operational relevance: USSF HASDM builds on the JB08 empirical model — [CPAESS](https://cpaess.ucar.edu/print/pdf/node/27030); [ESA ML calibration of density models for LEO collision risk](https://indico.esa.int/event/644/contributions/12380/attachments/7634/14718/_ESA_Enhancing_LEO_Collision_Risk_Management_Through_Machine_Learning_Calibration_of_Thermospheric_Density_Models.pdf)

**B. Space situational awareness**

B1. Conjunction / collision risk forecasting (tabular time series)
- ESA Kelvins Collision Avoidance Challenge: real ESA CDMs from 2015-2019, 103 features per CDM, 161,124 CDMs over 11,155 events (about 14 CDMs per event). The task is to predict the final-CDM risk from CDMs up to 2 days before TCA. The data is anonymised (relative states only). Zenodo zip is 221.1 MB — [Zenodo 4463683](https://zenodo.org/records/4463683); [Kelvins data page](https://kelvins.esa.int/collision-avoidance-challenge/data/); [competition results paper arXiv 2008.03069](https://arxiv.org/pdf/2008.03069)
- Prior DL: Bayesian deep learning (LSTM) for CDM sequence forecasting (FDL Europe) — [arXiv 2012.12450](https://arxiv.org/pdf/2012.12450). A 2025 MDP framework for early manoeuvre decisions uses this data — [arXiv 2508.05876](https://arxiv.org/pdf/2508.05876). ESA AI collision-avoidance workshop paper — [ESA AICAW](https://conference.sdo.esoc.esa.int/proceedings/aicaw01/paper/1/aicaw01-paper1.pdf)

B2. Satellite pattern-of-life (manoeuvre/node detection from orbital-element time series)
- MIT ARCLab Prize 2024 SPLID: 2,402 trajectories, each 6 months at 2 h resolution. About 2,000 are simulated and 402 are real (106 from VCM, 296 from TLE). The task is to identify behaviour-mode changes (station-keeping, manoeuvres). The winning entry was a CNN-LSTM hybrid with F2 = 0.952. Known open problem: models trained on simulated data generalise poorly to real TLE data — [MIT News](https://news.mit.edu/2024/mit-arclab-announces-winners-inaugural-prize-ai-innovation-space-0711); [DSpace dataset/design paper](https://dspace.mit.edu/entities/publication/3c0e19e3-8673-4dd1-9d8f-d26c334560fe); [J. Astronaut. Sci. 2025](https://link.springer.com/article/10.1007/s40295-025-00515-5)

B3. Satellite-streak detection / segmentation in astronomical images (image)
- Hubble satellite-trail labels (Kruk et al. 2023, Nature Astronomy): 114,607 HST images (2002-2021) with ML and citizen-science trail labels. About 2.7% of single exposures and 7.8% of composites are crossed. A second release lists 3,072 images with 3,228 trails. Classification used Google AutoML — [Zenodo 7474191](https://zenodo.org/records/7474191); [paper PDF](https://eprints.soton.ac.uk/476918/1/s41550_023_01903_3.pdf); [Universe Today](https://www.universetoday.com/articles/hubbles-orbit-has-dropped-so-far-that-starlink-satellites-are-photobombing-its-images)
- StreaksYoloDataset (Parisot 2024): raw smart-telescope images labelled for satellites, debris and cosmic rays, CC BY 4.0 on Zenodo, YOLOv7 baseline — [GitHub](https://www.github.com/oparisot/StreaksYoloDataset); [SciTePress 2024](https://www.scitepress.org/Papers/2024/127878/127878.pdf); follow-up [arXiv 2510.17540](https://arxiv.org/abs/2510.17540v1)
- ASTA (2024): U-Net followed by a probabilistic Hough transform, with images and masks on Zenodo — [arXiv 2407.18097](https://arxiv.org/html/2407.18097v1)
- VST/OmegaCAM: Hough-transform CNN plus VGG6 on 384,000 patches with simulated streaks, F1 0.958 on test (2026) — [arXiv 2606.30286](https://arxiv.org/pdf/2606.30286). AstroStripeSet synthetic stray-light dataset — [arXiv 2407.19461](https://web3.arxiv.org/pdf/2407.19461). A&A 2026 streak work — [A&A aa58754-25](https://www.aanda.org/articles/aa/full_html/2026/04/aa58754-25/aa58754-25.html)

B4. Fast-moving NEO streak detection in ZTF (image)
- DeepStreaks (Duev 2019) cut daily human vetting to under 10 min and had helped find 30 NEOs by May 2019 — [arXiv 1904.05920](https://arxiv.org/pdf/1904.05920)
- Irureta-Goyena et al. 2025 (PASP): CNNs trained on real, synthetic or mixed streaks all reach about 0.84 completeness and 0.82 precision, compared against human scanners on 317 streaks — [IPAC](https://www.ipac.caltech.edu/publication/2025PASP..137e4503I); [arXiv 2504.11918](https://arxiv.org/pdf/2504.11918)
- Wang, Ge & Willis 2022: a detector for faint, fast NEOs trained on simulated streaks — [arXiv 2208.09098](https://arxiv.org/pdf/2208.09098)
- No public labelled ZTF streak dataset was found. Data would have to be synthesised.

**C. Planetary science (all image)**
- AI4Mars: crowdsourced labels for soil, bedrock, sand and big rock (plus range mask) on Curiosity, Opportunity and Spirit images. NASA's catalog cites about 326K labels on 35K images. Zenodo v0.6 is 17.8 GB with about 50K merged labels. The MSL subset is about 16,064 train / 322 test. No licence is stated on data.gov or data.nasa.gov. A Hugging Face mirror exists — [data.nasa.gov](https://data.nasa.gov/dataset/ai4mars-a-dataset-for-terrain-aware-autonomous-driving-on-mars); [Zenodo 15995036](https://zenodo.org/records/15995036); [HF mirror](https://huggingface.co/datasets/hassanjbara/AI4MARS); [CVPRW 2021 paper](https://openaccess.thecvf.com/content/CVPR2021W/AI4Space/papers/Swan_AI4MARS_A_Dataset_for_Terrain-Aware_Autonomous_Driving_on_Mars_CVPRW_2021_paper.pdf); semi-supervised [arXiv 2202.00791](https://arxiv.org/pdf/2202.00791); MarsSeg 2024 [arXiv 2404.04155](https://arxiv.org/pdf/2404.04155)
- Mars craters: Robbins & Hynek 2012 THEMIS catalogue is the standard ground truth. The ASU GeoAI Mars benchmark has 102,675 images with Robbins-derived bounding boxes. There is also an open benchmarking framework on THEMIS IR, and SomBench (2026) is a lunar Robbins-based detection benchmark — [ASU GeoAI](https://cici.lab.asu.edu/martian/); [Lee 2019 arXiv 1904.07991](https://arxiv.org/pdf/1904.07991); [arXiv 2010.12520](https://ar5iv.labs.arxiv.org/html/2010.12520); [catalog comparison arXiv 2308.14650](https://arxiv.org/pdf/2308.14650); [SomBench arXiv 2609.13277](https://arxiv.org/pdf/2609.13277)
- Boulders/rockfalls: about 94 million lunar boulders mapped from 635,000 LRO NAC images (Aussel et al., JGR Planets 2025). The RMaM-2020 labelled dataset has 2,822 lunar/martian rockfall labels — [Eos](https://eos.org/editor-highlights/nearly-94-million-boulders-mapped-on-the-moon-using-deep-learning); [EPSC2024 abstract](https://meetingorganizer.copernicus.org/EPSC2024/EPSC2024-998.html); [Frontiers RS 2021](https://www.frontiersin.org/articles/10.3389/frsen.2021.640034/pdf)

**D. Meteors**
- GMN uses low-cost CMOS cameras with open-source RMS software on Raspberry Pi, and had collected more than 220,000 orbits by Jun 2021 — [arXiv 2107.12335](https://arxiv.org/pdf/2107.12335)
- MeteorDL: an SSD MobileNetV2 detector for RMS, retrained on about 1,000 meteor images, with false positives around full moon — [GitHub](https://github.com/2353-mori-t/MeteorDL). CNN plus Grad-CAM on Spanish Meteor Network data — [arXiv 2310.16826](https://arxiv.org/pdf/2310.16826v1)
- No official GMN labelled training dataset was found.

**E. Spacecraft**
- NASA SMAP/MSL (Telemanom): 82 channels (55 SMAP, 27 MSL) with labels taken from expert incident reports. The LSTM plus nonparametric dynamic threshold reaches 87.5% precision and 80% recall. Each entity has 1 sensor plus one-hot command channels. Small download from GitHub — [arXiv 1802.04431](https://arxiv.org/pdf/1802.04431); [GitHub](https://www.github.com/khundman/telemanom); [DL architecture comparison 2024](https://arxiv.org/html/2403.12864v2); [evaluation critique arXiv 2109.11428](https://arxiv.org/pdf/2109.11428)
- ESA Anomalies Dataset / ESA-ADB (Kotowski et al., 2024; DMLR): real telemetry from 3 missions (2 used in the benchmark: 76 and 100 channels), about 17.5 years, anomaly density 0.57-1.80%. It has time-aware hierarchical metrics, 8 TimeEval baselines and a Kaggle challenge. Zenodo v2 (Apr 2025) is 11.6 GB, split into three per-mission archives of about 3.8, 4.1 and 3.7 GB, so a single mission is under 5 GB. The licence was not found — [arXiv 2406.17826](https://arxiv.org/pdf/2406.17826); [DMLR PDF](https://data.mlr.press/assets/pdf/v03-23.pdf); [Zenodo 12528695](https://zenodo.org/records/12528695)
- 2026 follow-ups on ESA-ADB: deployable-AD benchmark study, edge-device deployment, and a hierarchical ensemble — [arXiv 2607.07335](https://arxiv.org/pdf/2607.07335); [arXiv 2603.29375](https://arxiv.org/pdf/2603.29375); [arXiv 2605.06681](https://arxiv.org/pdf/2605.06681). OPS-SAT telemetry AD benchmark (small CubeSat dataset) — [arXiv 2407.04730](https://arxiv.org/html/2407.04730v1). ESA "Trojan horse hunt in forecasting models" competition (2026) — [arXiv 2603.20108](https://arxiv.org/pdf/2603.20108)
- SPEED+: 59,960 synthetic images plus 9,531 hardware-in-the-loop images (lightbox and sunlamp domains), 16.9 GB on Zenodo (speedplusv2.zip), also in the Stanford Digital Repository. The challenge is the sim-to-real domain gap — [Zenodo 5588480](https://zenodo.org/record/5588480); [arXiv 2110.03101](https://arxiv.org/abs/2110.03101v2); [survey arXiv 2305.07348](https://arxiv.org/pdf/2305.07348)

### Inferences
Per-idea design sketches (my suggestions, not sourced):
- **A1 Dst/Kp, top pick:** train on cycles 23-24, test on cycle 25 including the May 2024 "Gannon" G5 storm. Custom architecture: a physics-gated encoder (e.g. a Burton-equation residual branch plus an attention branch, or a mixture-of-experts gated by storm phase) with quantile or probabilistic heads. Baselines: persistence, XGBoost (as in the JSAI paper), plain LSTM. Metrics: RMSE, storm-time RMSE, TSS for Kp≥5 events, CRPS. Trains on CPU in minutes. Novelty: cycle-25 extreme-event evaluation, solar-wind propagation-uncertainty augmentation, or adding SDO-derived features.
- **A4 STORM-AI density:** ready-made splits plus a strong empirical baseline (NRLMSIS) make "beats physics model" easy to show. Custom: a residual-on-MSIS model with a storm-aware attention encoder. Metric: the challenge's skill score versus MSIS. Directly useful for collision avoidance and re-entry, with the Feb 2022 Starlink loss as the story hook (from my knowledge, not verified here).
- **B1 Kelvins CDM:** tiny data. Custom: a set/sequence transformer over irregularly-timed CDMs with a time-to-TCA encoding, or a neural-ODE risk trajectory. Baselines: the "latest risk" naive baseline (famously hard to beat in the competition, per my knowledge of the challenge paper) and LightGBM. Metric: the competition's F2 for high risk combined with MSE on high-risk events.
- **B2 SPLID:** custom: a dual-scale temporal CNN-Transformer with sim-to-real domain adaptation. The known sim-to-TLE generalisation gap gives an explicit novelty target.
- **E telemetry AD:** use one ESA-ADB mission (about 4 GB) or SMAP/MSL (MB scale). Custom: a channel-graph (GNN) plus temporal transformer reconstruction/forecast model, compared with Telemanom LSTM and the ESA-ADB baselines. Caveat: the SMAP/MSL evaluation is criticised in the literature, so ESA-ADB's time-aware metrics are more defensible.
- **A2 SWAN-SF:** small, CPU-friendly. Custom: a multivariate time-series transformer with an imbalance-aware contrastive loss. Must use partition-wise splits to avoid active-region leakage.

### Gaps
- Exact OMNIWeb download size and the SWAN-SF parameter count (24 vs 51) were not verified.
- No licence was found for AI4Mars or ESA-ADB, and the SDOBenchmark size was not confirmed.
- STORM-AI Dataverse size and the first-place method were not retrieved.
- I did not search the full list of ESA Kelvins competitions (Pose Estimation, SPEED, etc.), CAMS data, lunar PSR enhancement data (e.g. ShadowCam/HORUS), comet activity, or Hugging Face space datasets. These need a follow-up.
- No public labelled GMN meteor dataset or ZTF streak dataset was found.

## Q2. Which have clean, downloadable data (<~10 GB) and train in hours on free Colab or a 16-core CPU?

### Takeaway
Time-series/tabular tasks are the clear winners for compute: Kelvins CDM (221 MB), SMAP/MSL (small), SWAN-SF, OMNI/Dst and STORM-AI all train on CPU. ESA-ADB is usable one mission at a time (about 4 GB). SPEED+ (16.9 GB) and full AI4Mars (17.8 GB) exceed the budget. SDOBenchmark (about 2.75 GB, unconfirmed) and the Hubble trail labels are borderline image options.

### Cited Findings
- Kelvins CDM zip is 221.1 MB — [Zenodo 4463683](https://zenodo.org/records/4463683)
- ESA-ADB is 11.6 GB in three per-mission archives of about 3.7-4.1 GB — [Zenodo 12528695](https://zenodo.org/records/12528695)
- SPEED+ is 16.9 GB — [Zenodo 5588480](https://zenodo.org/record/5588480)
- AI4Mars v0.6 is 17.8 GB — [Zenodo 15995036](https://zenodo.org/records/15995036). An HF mirror exists and may allow subset streaming — [HF](https://huggingface.co/datasets/hassanjbara/AI4MARS)
- SDOBenchmark has 8,336/886 samples, about 2.75 GB per a third-party index — [SDOBenchmark](https://i4ds.github.io/SDOBenchmark); [ecosyste.ms](https://awesome.ecosyste.ms/projects/github.com%2Fi4ds%2Fsdobenchmark)
- SuryaBench is full-resolution 4096² SDO data, which is too heavy for this compute budget — [arXiv 2508.14107](https://arxiv.org/html/2508.14107v1)
- SPLID has 2,402 trajectories × 6 months × 2 h cadence, so it is small — [MIT News](https://news.mit.edu/2024/mit-arclab-announces-winners-inaugural-prize-ai-innovation-space-0711)

### Inferences
- CPU-trainable (minutes to a few hours): OMNI Dst/Kp, Kelvins CDM, SWAN-SF, SMAP/MSL, SPLID, STORM-AI (size unverified, but it is orbital and space-weather time series).
- One mission of ESA-ADB: preprocessing is fine on CPU, and small transformer/GNN training runs in hours on 16 cores if downsampled.
- Image sets are feasible only with small backbones and low resolution (SDOBenchmark, Hubble trail cutouts, AI4Mars subset via HF).

### Gaps
- STORM-AI and SWAN-SF download sizes were not confirmed. SDOBenchmark size comes from a secondary index.

## Q3. Which give a "useful + cool" story and a striking visual for a 10-15 min video?

### Takeaway
Best stories: "predicting the May 2024 G5 storm" (Dst/Kp, with the SDO movie as visual) and "will this satellite collide?" (Kelvins CDM, with an orbit animation). Satellite drag after storms (STORM-AI) ties space weather to satellite loss. Hubble satellite trails and NEO streaks are the most visually striking but are image tasks.

### Cited Findings
- Practical operations hook: ESA's Space Debris Office alerts control teams 2 days before TCA, which is exactly the challenge's forecast horizon — [Kelvins challenge / arXiv 2008.03069](https://arxiv.org/pdf/2008.03069)
- 3rd-place STORM-AI entry did well during G5 storms, which gives a "storm-time" demo angle — [STORM-AI results](https://2025-ai-challenge.readthedocs.io/en/latest/results.html)
- Satellites cross about 2.7% of HST exposures and the share is growing, which makes a strong megaconstellation story — [Kruk 2023](https://eprints.soton.ac.uk/476918/1/s41550_023_01903_3.pdf)
- DeepStreaks reduced human NEO vetting to under 10 min/day and helped find 30 NEOs — [arXiv 1904.05920](https://arxiv.org/pdf/1904.05920)
- AI4Mars is framed as terrain-aware autonomous rover driving — [CVPRW 2021](https://openaccess.thecvf.com/content/CVPR2021W/AI4Space/papers/Swan_AI4MARS_A_Dataset_for_Terrain-Aware_Autonomous_Driving_on_Mars_CVPRW_2021_paper.pdf)

### Inferences
- For a time-series project, the video visual can still be striking: overlay forecast against actual Dst during the May 2024 storm on an SDO/LASCO CME clip (public NASA imagery), or animate a CDM risk trajectory converging toward TCA.
- Attention or saliency maps over solar-wind channels make a good explainability segment.

### Gaps
- I did not verify public cycle-25 Dst values around May 2024 (the provisional/real-time Kyoto Dst status needs checking).

## Q4. Pure image tasks (overlap risk with the CV course) vs time-series/tabular/multimodal

### Takeaway
Pure image: SDOBenchmark flare images, satellite/NEO streak detection, crater/boulder/rockfall detection, AI4Mars segmentation, SPEED+ pose. Time-series/tabular (no CV overlap): Dst/Kp, SWAN-SF, STORM-AI, Kelvins CDM, SPLID, SMAP/MSL, ESA-ADB. Multimodal middle ground: Kp from images plus solar wind, or density from SDO EUV plus indices.

### Cited Findings
- Multimodal Kp transformer fusing solar images, satellite measurements and Kp history — [arXiv 2503.23102](https://www.arxiv.org/abs/2503.23102)
- Thermospheric density estimated from SDO EUV imagery — [arXiv 2312.06845](https://ar5iv.labs.arxiv.org/html/2312.06845)
- SWAN-SF is purely SHARP-parameter time series (no images) — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7351763/)

### Inferences
- To avoid CV-course overlap and still get a novel angle, the safest picks are A1 (Dst/Kp with cycle-25 extreme-event test), A4 (STORM-AI residual-on-MSIS), B1 (Kelvins CDM sequence model), and E (ESA-ADB graph-temporal AD).
- A multimodal variant (e.g. adding low-resolution SDOBenchmark/AIA image embeddings to solar-wind Kp forecasting) adds novelty but increases compute and overlap risk. Use frozen pretrained image features to stay in budget.

### Gaps
- I could not check whether the student's CV course forbids reusing image-based spaces at all.
