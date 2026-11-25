# Non-image deep learning project ideas in astronomy: time series, spectra, radio/signal data

Scope note: undergraduate DL course final project, about 2.5 months, individual. Requirements: a novel or unique application, a custom architecture, at least one baseline, and a 10-15 min video. Compute is a free Colab GPU (limits already hit) or a 16-core CPU with no GPU. Research done 2026-11-22. A big advantage of everything here: these are 1D sequences, spectra and tabular/catalogue data, so none of it overlaps the student's separate Computer Vision course project. The exception is anything that turns signals into 2D spectrogram "images" (SETI waterfalls, Gravity Spy Omega scans, RFI masks). To keep the two projects clearly separate, prefer 1D/sequence models.

Lines marked "(background knowledge, not re-verified this session)" come from prior knowledge, not from a source fetched during this research. The report writer should treat them as plausible but unconfirmed.

---

## Q1. Exoplanet transit detection and vetting from TESS: what's been done, what's open, can a student find new candidates and check them on ExoFOP?

### Takeaway
Transit vetting with deep learning is a mature field. ExoMiner++ (2025) already vetted about 147k TESS 2-min TCEs, ExoMiner++ 2.0 (2026) extends this to full-frame images (FFIs), and a 2025 transformer found 214 new FFI candidates without phase folding. A student can still produce "new candidates" on a CPU and cross-match them against ExoFOP TOI/CTOI lists. Novelty has to come from the angle, for example single-transit or non-periodic search, a physics-informed transit layer, or cheap uncertainty-aware vetting, not from "first DL vetter". This idea has the strongest "wow" factor in the catalogue.

### Cited Findings
- ExoMiner++ was applied to 147,568 unlabeled TESS TCEs (2-min data). It classified 7,330 as planet candidates, which correspond to 1,868 existing TOIs, 69 CTOIs and 50 newly introduced CTOIs. It recovered 1,797 of the 2,506 TOIs labelled PC in ExoFOP. It used transfer learning from Kepler to cope with noisier TESS labels. — [arXiv:2502.09790](https://arxiv.org/abs/2502.09790); [astrobiology.com summary](https://astrobiology.com/2025/02/18/exominer-on-tess-with-transfer-learning-from-kepler-transit-classification-and-vetting-catalog-for-2-min-data/)
- ExoMiner++ was published in AJ (2025), and NASA says the code is freely downloadable from GitHub. — [NASA Open Science page](https://science.nasa.gov/open-science/deep-learning-exoplanets-tess/); [IAC publication page](https://iac.edu.es/en/science-and-technology/publications/exominer-enhanced-transit-classification-and-new-vetting-catalog-2-minute-tess-data)
- ExoMiner++ 2.0 (arXiv:2601.14877, Jan 2026) extends vetting to the hundreds of thousands of TESS FFI transit signals. — [arXiv:2601.14877](https://arxiv.org/html/2601.14877v2)
- Salinas et al. (MNRAS 2025) built a transformer-inspired network that runs on TESS FFI light curves without phase folding or assuming periodicity. It found 214 new planetary-system candidates in sectors 1-26: 122 multi-transit, 88 single-transit and 4 multi-planet. — [arXiv:2502.07542](https://arxiv.org/abs/2502.07542v2); [MNRAS 538, 2031](https://academic.oup.com/mnras/article/538/3/2031/8043272)
- Earlier FFI work includes Astronet-Triage-v2 (arXiv:2301.01371) and a 2021 CNN search whose 181 new candidates passed human vetting. — [arXiv:2301.01371](https://arxiv.org/pdf/2301.01371); [arXiv:2101.10919](https://arxiv.org/pdf/2101.10919.pdf)
- How a candidate enters the catalogue: anyone who finds a candidate submits it to ExoFOP-TESS, where it becomes a community TOI (CTOI). The TESS TOI team reviews it and may promote it to a TOI. The TOI list is a living catalogue maintained by the TESS Science Office at MIT and ingested into ExoFOP. — [MIT TESS TOI releases](https://tess.mit.edu/toi-releases); [tess.mit.edu](https://tess.mit.edu/?p=1262)
- The NASA Exoplanet Archive TOI table is rebuilt from ExoFOP about weekly, so it can lag. Cross-match against ExoFOP directly. — [NASA Exoplanet Archive TESS docs](https://exoplanetarchive.ipac.caltech.edu/docs/TESSMission.html); [TOI table columns](https://exoplanetarchive.ipac.caltech.edu/docs/API_TOI_columns.html)
- Precedent for community plus automated vetting: the TESS Triple-9 catalogue vetted 999 ExoFOP candidates with the DAVE pipeline and citizen science, about 20% of the TOI list at the time. — [arXiv:2203.15826](https://www.arxiv.org/abs/2203.15826)

### Inferences
- **Data access (background knowledge, not re-verified this session):**
  - The `lightkurve` Python package (`search_lightcurve(...).download()`) pulls SPOC 2-min PDCSAP light curves and QLP/TESS-SPOC FFI light curves from MAST for free, with no account needed.
  - One sector light curve is about 1-2 MB of FITS.
  - Labels: TOI dispositions (PC/KP/CP/FP/FA) from ExoFOP, plus the Kepler DR24/DR25 TCE labels used by AstroNet (Shallue & Vanderburg 2018).
  - NASA/MAST data is effectively public domain.
- **Project idea 1a, "single-transit / non-periodic hunter":**
  - Train a 1D CNN-transformer on raw (unfolded) sector light curves with injected synthetic transits from `batman`, then scan sectors from a limited set of stars (for example M dwarfs, or one recent sector) and cross-match the hits with ExoFOP.
  - Novelty: target a niche (single transits, a specific stellar population, or the newest sectors that ExoMiner++ 2.0 may not have covered) and add uncertainty estimates.
  - Baselines: BLS (`astropy.timeseries.BoxLeastSquares`) or TLS (transitleastsquares), and an AstroNet-style 1D CNN on folded global/local views.
  - Metrics: AUC-PR, recall at fixed precision, and injection-recovery completeness vs depth/SNR.
  - Compute: CPU-feasible with about 10^4-10^5 windows of 1-2k points and a small model (under 1M params).
- **Project idea 1b, "physics-informed vetter":**
  - Use a differentiable Mandel-Agol / `batman`-like transit layer as a decoder (an autoencoder whose latent space is the physical parameters rp/rs, b, duration, plus a residual network). The fit residual plus learned features feed an FP-vs-PC classifier.
  - Novelty: interpretable physical latent space and a direct comparison to ExoMiner-style black-box vetting.
- **Wow factor:**
  - The video moment "my network flagged TIC xxxxx; it is not on ExoFOP yet / it is already a CTOI" is very compelling.
  - Realistically, most "new" hits will be eclipsing binaries, blends or systematics. The student should state candidates honestly and not claim discoveries.
  - Submitting a CTOI requires an ExoFOP account and some judgement. That is the user's decision, not something to automate.
- **Open problems (from the cited work):** noisy TESS labels (the reason for Kepler transfer learning), non-periodic/single-transit signals, and FFI-scale vetting. A small student model can address a niche of each.

### Gaps
- I did not verify how many ExoMiner++ candidates have since been confirmed, or which TESS sectors ExoMiner++ 2.0 covered. Check before claiming a "new" candidate.
- I did not fetch the exact ExoMiner++ GitHub URL or its licence.
- I found no source on student or undergraduate CTOI submission experiences.

---

## Q2. Early transient/supernova classification from sparse multi-band light curves (PLAsTiCC, ELAsTiCC, ZTF BTS, Rubin alerts 2025-2026): feasibility

### Takeaway
Very feasible on a CPU or small GPU using simulated benchmark sets: PLAsTiCC is about 7.5 GB on Zenodo, and ELAsTiCC has about 1.85M simulated 6-band light curves. Strong 2024-2025 transformer baselines exist (ATAT at 82.9 macro-F1 on 20 classes, ATCAT). Rubin alerts have flowed to 7 full-stream brokers since about February 2026, so a real-data demo ("classify last week's Rubin alerts via ALeRCE/Fink") is now possible and timely.

### Cited Findings
- PLAsTiCC unblinded data on Zenodo is about 7.5 GB in total. Training light curves are in `plasticc_training_lightcurves.csv`, and the test set is split into 12 files of about 711-713 MB each. — [Zenodo 2539456](https://zenodo.org/record/2539456); [release note](https://zenodo.org/records/2539456/files/note1_dataRelease.pdf); [OSTI](https://www.osti.gov/dataexplorer/biblio/dataset/1872199)
- PLAsTiCC is also mirrored on Hugging Face (`lincc-frameworks/plasticc`, `MultimodalUniverse/plasticc`). — [HF lincc-frameworks](https://huggingface.co/datasets/lincc-frameworks/plasticc/blob/main/README.md); [HF MultimodalUniverse](https://huggingface.co/datasets/MultimodalUniverse/plasticc/raw/main/README.md)
- ELAsTiCC: 1,845,146 simulated light curves across 6 bands, as described by a 2025 paper that uses pre-trained vision transformers for light-curve classification. — [arXiv:2502.20479](https://arxiv.org/pdf/2502.20479)
- ATAT (ALeRCE, 2024) is a transformer on light curves plus metadata. It reaches macro-F1 82.9 ± 0.4 on 20 ELAsTiCC classes, vs 79.4 for a random-forest baseline. — [arXiv:2405.03078](https://arxiv.org/html/2405.03078v2); [A&A 2024](https://www.aanda.org/articles/aa/abs/2024/09/aa49475-24/aa49475-24.html)
- ATCAT (arXiv:2511.00614, Nov 2025) is a small causal transformer. It reports 71.8% F1 using light curves only (vs 65.5% previous best LC-only) and 89.8% with metadata. It is a single-author, unrefereed preprint, so treat it as preliminary. — [arXiv:2511.00614](https://arxiv.org/html/2511.00614v1)
- Rubin lists seven brokers that receive the full LSST alert stream: ALeRCE, AMPEL, ANTARES, Babamul, Fink, Lasair and Pitt-Google. SNAPS and POI Broker get subsets. — [Rubin alerts & brokers](https://rubinobservatory.org/for-scientists/data-products/alerts-and-brokers)
- On 25 Feb 2026, Rubin alerts began flowing to brokers, and Babamul started operations. The quoted volume is about 7M alerts per night; older Fink projections said about 10M. — [ZTF news: Babamul goes live](https://www.ztf.caltech.edu/new/babamul-goes-live.html); [Fink paper](https://ar5iv.labs.arxiv.org/html/2009.10185)
- A 2026 ALeRCE talk says its Explorer, TAP, APIs and Python client are fully operational for Rubin, and that the alert stream is still evolving. — [Cabrera-Vives RAPID 2026 talk](https://conference.ipac.caltech.edu/rapid-hotwiring2026/talks/GCabrera-Vives_talk_rapid2026.pdf)
- ZTF Bright Transient Survey related ML:
  - SNIascore is an RNN on low-resolution BTS spectra, with under 0.6% false-positive rate.
  - BTSbot is a CNN for bright-transient candidate selection from the first detection.
  - Gagliano et al. 2023 is an RNN for early classification validated on BTS SNe Ia/II/Ib/c.
  - A 2026 GBDT photometric classifier reports SN Ia recall of 98.1 ± 0.4%.
  - Sources: [SNIascore arXiv:2104.12980](https://arxiv.org/pdf/2104.12980); [BTSbot par.nsf.gov](https://par.nsf.gov/biblio/10578341); [Gagliano et al. arXiv:2305.08894](https://ar5iv.labs.arxiv.org/html/2305.08894); [arXiv:2602.13036](https://arxiv.org/pdf/2602.13036v1)
- Foundation-model baseline: Astromer 2 is self-supervised (masked prediction) and pretrained on about 1.5M single-band MACHO light curves. It beats Astromer 1 in few-shot settings (20/100/500 samples per class) and reports +15% F1 on ATLAS. Published in A&A 707, A170 (2026). — [arXiv:2502.02717](https://arxiv.org/abs/2502.02717v1); [A&A](https://www.aanda.org/articles/aa/full_html/2026/03/aa54026-25/aa54026-25.html)

### Inferences
- **Project idea 2a, "early-epoch classifier with calibrated abstention":**
  - Train on ELAsTiCC or PLAsTiCC, truncating light curves to the first N detections.
  - Custom architecture: a continuous-time attention transformer with learned time embeddings, a Neural-CDE/ODE-RNN for irregular sampling, or a mixture-of-experts per band.
  - Novelty: measure accuracy as a function of days since first detection, add an "I don't know yet" option, or run real-data domain transfer (train on simulations, test on ZTF BTS / ALeRCE labelled objects or early Rubin alerts).
  - Baselines: random forest / LightGBM on hand-made features (peak mag, rise time, colours; Fink/ALeRCE-style), and ATAT if its code can be run.
  - Metrics: macro-F1, the PLAsTiCC weighted log-loss, and early-time AUC curves.
  - Compute: PLAsTiCC training set (about 8k objects) trains in minutes on a CPU. A subsampled ELAsTiCC (say 100k curves) fits in hours on a CPU with a small transformer.
- **Project idea 2b, "sim-to-real gap":** train on ELAsTiCC simulations, then evaluate on real Rubin/ZTF light curves fetched through the ALeRCE Python client using broker-provided or TNS spectroscopic labels. It is genuinely topical in 2026, because Rubin alerts only started in Feb 2026.
- **Wow factor:** medium-high. "My model classified supernovae Rubin saw last month, before spectroscopy confirmed them" is a good video narrative.
- **Licences (background knowledge, not re-verified):** Zenodo PLAsTiCC is likely CC-BY 4.0. Broker data is publicly accessible, but terms vary per broker.

### Gaps
- I did not find the exact ELAsTiCC download URL, size or licence. It is distributed via the DESC/ELAsTiCC site; confirm before planning.
- I did not verify whether Rubin alert data through brokers is fully public in late 2026 or subject to data-rights restrictions.
- I did not find the ZTF BTS sample size for 2025.

---

## Q3. Spectra: redshift, stellar parameters and anomaly detection with DESI DR1 or Gaia XP

### Takeaway
Gaia DR3 XP spectra (about 220M stars, each just 110 coefficients) are ideal for CPU-scale deep learning. Strong baselines exist (XGBoost at 0.1-0.18 dex [M/H], neural forward models), plus known reliability problems a student could probe. DESI DR1 is huge (over 300 TB, 18.7M high-confidence redshifts), so a project must work on a curated subset, for example via the Multimodal Universe. Multimodal contrastive learning (AstroM3) is a recent, credible angle.

### Cited Findings
- DESI DR1 has high-confidence redshifts for 18.7M objects: 13.1M galaxies, 1.6M quasars and 4M stars. The pipeline uses QuasarNet, a CNN for quasar identification and redshift trained on eBOSS visual-inspection labels. — [DESI DR1 paper (eScholarship)](https://escholarship.org/uc/item/66x0511j)
- Another DR1 analysis counts about 28.4M spectra of about 27.5M unique objects, including the EDR reprocessing. — [arXiv:2606.02699](https://arxiv.org/pdf/2606.02699)
- The total DESI DR1 volume is over 300 TB according to a China-VO mirror, which hosts only catalogues (4.42 TB). Not independently confirmed. — [NADC China-VO](https://nadc.china-vo.org/res/r102043/)
- DL on DR1 (2026): a CNN applied to about 2×10^6 spectra found 19,685 Lyman-alpha emitters that the pipeline misses at z>2. Another 2026 paper uses normalizing flows on DR1 redshifts for photo-z N(z). Active learning has been used to improve quasar ID in DESI. — [arXiv:2605.12503](https://arxiv.org/abs/2605.12503); [arXiv:2611.00121](https://arxiv.org/pdf/2611.00121); [arXiv:2505.01596](https://arxiv.org/pdf/2505.01596)
- Gaia XP stellar parameters:
  - Andrae, Rix & Chandra (2023) used XGBoost trained on APOGEE to get metallicities for about 175M stars. — [arXiv:2302.02611](https://arxiv.org/pdf/2302.02611)
  - SHBoost (A&A 691, A98, 2024) is xgboost for 217M stars, with median errors of 0.18 dex [M/H] and 0.20 dex log g. — [arXiv:2407.06963](https://arxiv.org/abs/2407.06963)
  - Zhang, Green & Rix (MNRAS 2023) used a neural-network forward model to get Teff, log g, [Fe/H], distance and extinction for 220M stars. — [arXiv:2303.03420](https://web3.arxiv.org/pdf/2303.03420)
  - Laroche & Speagle argue a large fraction of the Zhang et al. labels are unreliable. — [arXiv:2307.06378](https://arxiv.org/pdf/2307.06378.pdf)
  - Gaia Net (2025) re-processes the 220M XP spectra using coefficients only. — [arXiv:2503.02958](https://arxiv.org/html/2503.02958v1)
  - A 2026 paper derives homogeneous stellar parameters from heterogeneous spectra with deep learning. — [arXiv:2604.25786](https://arxiv.org/pdf/2604.25786)
- Multimodal Universe (NeurIPS 2024 D&B):
  - About 100 TB (v1 is 98.34 TB, released 2024-10-30), with over 5M spectra (DESI, SDSS, etc.) and light curves for over 3.5M objects.
  - Full data is served via HTTPS/Globus from Flatiron. Hugging Face hosts previews (100k samples or 100 GB, whichever is smaller).
  - Sources: [arXiv:2412.02527](https://arxiv.org/pdf/2412.02527); [MMU portal](https://portal.nersc.gov/cfs/cosmo/data/mmu/); [HF README](https://huggingface.co/spaces/MultimodalUniverse/README/blob/main/README.md)
- AstroM3 (Rizhko & Bloom, AJ 2025) is a trimodal CLIP-style model on photometric time series, LAMOST spectra and metadata. CLIP pretraining improves classification by up to 14.29% for spectra and 10.20% for photometry with limited labels. It supports anomaly and misclassification search, and weights are on Hugging Face (`AstroMLCore/AstroM3-CLIP`). — [arXiv:2411.08842](https://arxiv.org/abs/2411.08842); [HF model](https://huggingface.co/AstroMLCore/AstroM3-CLIP)

### Inferences
- **Project idea 3a, "Gaia XP → APOGEE labels with uncertainty":**
  - Inputs: XP coefficients (110-dim per star; background knowledge) cross-matched with APOGEE DR17 labels (about 650k stars; background knowledge).
  - Custom architecture: a transformer treating coefficients as tokens, or a 1D CNN on reconstructed sampled spectra (via GaiaXPy), with heteroscedastic or evidential uncertainty heads.
  - Baselines: XGBoost (replicates Andrae+ 2023 and SHBoost) and a plain MLP.
  - Metrics: RMSE/MAE and scatter in Teff, log g and [M/H]; calibration (coverage of predicted intervals).
  - Novelty angle: an explicit test of the Laroche & Speagle reliability critique, out-of-distribution flagging, or finding metal-poor stars.
  - Compute: tabular-sized input, so trainable on a 16-core CPU in under an hour per run.
  - Access (background knowledge): Gaia archive ADQL (`gaiadr3.xp_continuous_mean_spectrum`) or bulk CSV, under the ESA Gaia open licence.
- **Project idea 3b, "contrastive light curve + spectrum (mini-AstroM3)":**
  - Pair Gaia DR3 epoch photometry with Gaia XP, or ZTF light curves with LAMOST/SDSS spectra, and train a small two-tower CLIP.
  - Novelty: a different survey pairing than AstroM3, plus an anomaly-search demo ("most unusual objects in embedding space").
  - Baseline: single-modality supervised classifiers, and AstroM3 weights if they are compatible.
- **Project idea 3c, "DESI DR1 anomaly / rare-line finder":** an autoencoder or normalizing flow on a manageable subset (for example 100k-500k DESI spectra from the MMU or from DESI's own DR1 portal; background knowledge: data.desi.lbl.gov). Rank the spectra with the highest reconstruction error and show the weirdest ones in the video. Baseline: PCA reconstruction error or isolation forest.
- **Wow factor:** moderate. Spectra are less cinematic than planets, but "here are the 10 strangest stars/galaxies my model found" works well. All of these are 1D, so there is no overlap with the CV course.

### Gaps
- I did not verify per-spectrum file sizes, the official DESI DR1 portal URL, or a DESI licence statement. The MMU DESI subset size was also not confirmed.
- I found no transformer-specific Gaia XP paper, which suggests an architectural gap a student could fill. This is an inference from search results, not proof of absence.

---

## Q4. Gravitational waves (Gravity Spy, signal detection), FRB/pulsar candidate classification, SETI: data access and size

### Takeaway
All four have open data. Most of it is natively 2D (Omega scans, waterfalls, spectrograms) and would blur into computer vision, so to stay non-overlapping with the CV course use the 1D views: raw GWOSC strain, FRB catalogue parameters or 1D profiles, and HTRU2 features. HTRU2 is small and saturated (8 features, 17,898 rows), so use it only as a sanity baseline. GW strain (O4a public since Aug 2025) and CHIME/FRB Catalog 2 (4,539 bursts, Jan 2026) are the most timely.

### Cited Findings
- **Gravitational waves (GWOSC):** O4a strain data (LIGO Hanford + Livingston, 24 May 2023 – 16 Jan 2024) was released publicly on 24-26 Aug 2025 together with GWTC-4.0. Virgo was not observing in O4a. A later release covers O4b, including Virgo. — [GWOSC O4a news](https://gwosc.org/news/o4a-open-data-release/); [LIGO Caltech news](https://ligo.caltech.edu/news/ligo20250826); [arXiv:2508.18079](https://arxiv.org/html/2508.18079v1); [O4b paper arXiv:2605.27090](https://arxiv.org/pdf/2605.27090); [GWTC-4.0](https://gwosc.org/GWTC-4.0/)
- **Gravity Spy:** Zenodo releases cover ML classifications for O1, O2, O3a and O3b, with 22 classes for O1/O2 plus 2 extra for O3. Metadata includes Omicron parameters and links to Omega-scan images. A volunteer-plus-ML label release applies a 90% retirement threshold. The O3 paper covers 233,981 Hanford glitches. Newer work tackles O4 classifier limits with multi-window fusion, label smoothing and attention. — [Zenodo 5649212](https://zenodo.org/record/5649212); [Zenodo 5911227](https://zenodo.org/record/5911227); [arXiv:2208.12849](https://www.arxiv.org/pdf/2208.12849); [par.nsf.gov 10394315](https://par.nsf.gov/biblio/10394315); [par.nsf.gov 10397990](https://par.nsf.gov/biblio/10397990)
- **G2Net (Kaggle 2021):**
  - Task: detect simulated binary black hole signals in 3-detector (H1, L1, V1) noise.
  - Top-3 ROC AUC: 0.88538, 0.88299 and 0.88291.
  - Common approaches: 1D→2D spectrograms (CQT) with EfficientNet. The winner found learnable 1D-to-2D front ends better, with heavy augmentation and SGD.
  - A second G2Net competition targeted continuous waves.
  - Sources: [G2Net winner talk](https://indico.ego-gw.it/event/464/contributions/4135/attachments/2277/4019/G2Net%20Kaggle%20Competition%20Winner%20Talk.pdf); [G2Net 2022 slides](https://indico.ego-gw.it/event/464/contributions/4149/attachments/2275/4017/G2net_2022.pdf); [CW solution write-up](https://kozistr.github.io/detecting-continuous-gravitational-waves/)
  - A 2024 review of ML in GW research with current detectors is a good related-work source. — [arXiv:2412.15046](https://arxiv.org/pdf/2412.15046)
- **CHIME/FRB Catalog 2:**
  - 4,539 bursts from 3,641 sources, including 981 bursts from 83 repeaters, detected 25 Jul 2018 – 15 Sep 2023. Paper dated Jan 2026.
  - It decomposes into 5,045 sub-bursts. A separate Baseband Catalog 2 has 2,086 bursts.
  - A 2026 paper does semi-supervised morphological classification of Catalog 2 FRBs. Others study spectral-morphology division and repeaters (30 new repeating sources).
  - Sources: [arXiv:2601.09399](https://arxiv.org/pdf/2601.09399); [arXiv:2601.16048](https://arxiv.org/pdf/2601.16048); [arXiv:2611.12860](https://arxiv.org/pdf/2611.12860); [arXiv:2607.13148](https://arxiv.org/pdf/2607.13148); [arXiv:2605.08410](https://arxiv.org/pdf/2605.08410)
- **HTRU2:** UCI dataset 372 has 17,898 candidates (1,639 pulsars, 16,259 RFI/noise) and 8 features (statistics of the integrated profile and DM-SNR curve). Licence is CC BY 4.0, and the figshare zip is 1.49 MB. Widely called small for DL and heavily imbalanced. Image-based HTRU variants (DCGAN features + SVM) exist. — [UCI HTRU2](https://archive.ics.uci.edu/dataset/372/htru2); [figshare](https://figshare.com/articles/HTRU2/3080389/1); [arXiv:2005.01208](https://arxiv.org/pdf/2005.01208); [arXiv:1711.10339](https://arxiv.org/pdf/1711.10339)
- **SETI Breakthrough Listen (Kaggle "E.T. Signal Search"):**
  - Each sample is a 6-panel cadence of 273×256 spectrogram snippets (ON/OFF/ON/OFF/ON/OFF) with injected synthetic signals, normalised.
  - An earlier release was withdrawn because of a data leak and relaunched. The prize was $15,000.
  - The full Breakthrough Listen archive is about 1 PB and public. A 2023 Nature Astronomy-linked deep-learning search covered 820 nearby stars. A 2026 paper analyses missed detections and false alarms of a CNN technosignature detector.
  - Sources: [arXiv:2412.05786](https://arxiv.org/pdf/2412.05786); [HeroX mirror](https://www.herox.com/SETIBreakthroughListen); [arXiv:2301.12670](https://arxiv.org/pdf/2301.12670); [arXiv:2610.22050](https://arxiv.org/pdf/2610.22050); [space.com](https://www.space.com/breakthrough-listen-largest-ET-data-release.html)
- **RFI:**
  - HERA RFI-SNN polarised simulated dataset (Zenodo, Jan 2025, open).
  - EMSCA-UNet uses 1,384 AOFlagger-labelled samples. WF-SwinUnet is for FAST.
  - The RF Challenge (ICASSP'24) covers comms-signal interference.
  - Most RFI work is 2D segmentation and so would overlap CV.
  - Sources: [Zenodo 14676274](https://zenodo.org/records/14676274); [arXiv:2404.00277](https://arxiv.org/html/2404.00277v1); [arXiv:2409.08839](https://arxiv.org/abs/2409.08839)

### Inferences
- **Project idea 4a, "1D glitch-vs-chirp classifier on real O4a strain":**
  - Pull whitened 1-4 s strain segments around Gravity Spy-labelled O3 glitches and GWTC events with `gwpy`/`gwosc` (background knowledge: free, CC-BY 4.0), and inject simulated BBH waveforms with `pycbc`.
  - Custom architecture: a 1D dilated CNN + transformer (WaveNet-style) on raw time series instead of the image-based Omega scans. This sidesteps the CV overlap and is the novel angle vs Gravity Spy's image CNN.
  - Baselines: Gravity Spy's own labels/classifier outputs and a matched-filter SNR threshold.
  - Metrics: ROC-AUC, TPR at fixed FAR, and confusion matrix over glitch classes.
  - Compute: segments at 4096 Hz × 2 s = 8k samples; 10^4-10^5 samples train in hours on a CPU.
  - Wow factor: high. The video can play the sonified chirp of GW150914 or an O4a event next to a "blip" glitch.
- **Project idea 4b, "FRB repeater vs non-repeater from catalogue + 1D burst properties":**
  - Data: Catalog 2 (4.5k bursts) tabular parameters, plus 1D spectral/temporal profiles if the downloadable waterfalls are collapsed to 1D.
  - Custom architecture: a set/sequence model over sub-bursts.
  - Baseline: random forest on catalogue features. Prior unsupervised/semi-supervised Catalog 2 studies give the related work.
  - Novelty: predict which "one-off" sources are likely repeaters, a testable prediction.
  - Compute: tiny, CPU-only.
- **HTRU2** is too small and saturated for a "novel" DL project. Use it only as a side benchmark.
- **SETI Kaggle** is inherently spectrogram/image classification, so it overlaps CV and has had a public leaderboard since 2021. It is low novelty unless reframed, for example as a 1D frequency-drift-rate sequence model.

### Gaps
- I did not verify the CHIME/FRB Catalog 2 download URL, its file sizes, or whether per-burst waterfalls are public for all 4.5k bursts.
- I did not verify the Kaggle SETI dataset size (I recall roughly 50k training cadences and tens of GB, but this is unverified) or its competition licence, which may restrict use.
- I did not find a 2025-dated Gravity Spy O4 dataset release on Zenodo.

---

## Q5. Which ideas have a "wow" factor for a video and are trainable in hours on free Colab or a 16-core CPU?

### Takeaway
Ranked by wow × feasibility × novelty × no overlap with CV:

1. **TESS single-transit/niche planet-candidate hunter, cross-checked on ExoFOP.** Highest wow, CPU-feasible, clear BLS baseline.
2. **1D raw-strain GW glitch/chirp classifier on O4a data.** Sonified chirps, timely data (Aug 2025 release), and a 1D framing that avoids the CV overlap.
3. **ELAsTiCC-trained early classifier tested on real Rubin alerts.** Very timely, since alerts started Feb 2026.
4. **Gaia XP uncertainty-aware stellar-parameter transformer, or a mini-AstroM3 contrastive model.** Most CPU-friendly, lower wow, but an anomaly gallery helps.
5. **FRB repeater prediction on CHIME Catalog 2.** Small data, timely, lower wow.

### Cited Findings
- 2025-2026 work shows each direction is active: candidate yields from ExoMiner++ and the FFI transformer, ATAT/ATCAT on ELAsTiCC, the O4a open data release, and CHIME Catalog 2. Sources as listed above: [arXiv:2502.09790](https://arxiv.org/abs/2502.09790), [arXiv:2502.07542](https://arxiv.org/abs/2502.07542v2), [arXiv:2405.03078](https://arxiv.org/html/2405.03078v2), [GWOSC O4a](https://gwosc.org/news/o4a-open-data-release/), [arXiv:2601.09399](https://arxiv.org/pdf/2601.09399)
- Light-curve foundation-model work shows small labelled sets can work with pretrained embeddings (Astromer 2 few-shot at 20-500 samples per class). This helps CPU-limited students: fine-tune instead of training from scratch. — [arXiv:2502.02717](https://arxiv.org/abs/2502.02717v1)
- AstroM3 shows contrastive pretraining helps most when labels are scarce. — [arXiv:2411.08842](https://arxiv.org/abs/2411.08842)

### Inferences
- **Compute rule of thumb:** all ideas above use 1D inputs of 10^2-10^4 points and models of 0.1-5M params, so they train in minutes to a few hours on a 16-core CPU (PyTorch with `torch.set_num_threads(16)`). Data download is the bottleneck for TESS and GWOSC, so cache it locally. Colab is needed only for transformer sweeps.
- **Suggested 2.5-month plan:**
  - Weeks 1-2: data pipeline and classical baseline.
  - Weeks 3-6: custom architecture.
  - Weeks 7-8: ablations and the real-data/"discovery" run.
  - Weeks 9-10: video and report.
- **Novelty checklist** (pick at least one):
  - a new target population or data slice;
  - sim-to-real transfer;
  - calibrated uncertainty or abstention;
  - a physics-informed layer;
  - multimodal contrastive pairing not done before;
  - a 1D framing of a problem usually solved with images.
- **Risk:** claiming "discoveries" without vetting. Frame results as "candidates not in ExoFOP as of <date>".

### Gaps
- I did not benchmark actual training times on a 16-core CPU for any of these. The estimates are inference from dataset sizes.
- I did not survey NeurIPS ML4PS 2024-2025 workshop papers specifically; only arXiv/journal hits were checked.
