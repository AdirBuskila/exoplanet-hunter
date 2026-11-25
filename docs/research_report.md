# Hunt planets, storms and lenses on a laptop

**Recommendation: build a physics-informed TESS single-transit hunter.** It is a 1D CNN-transformer trained on unfolded light curves with injected synthetic transits. It is checked against a BLS baseline, and it ends with a ranked list of candidates cross-matched against ExoFOP. It has the strongest "wow" moment of any idea in the notes ("my network flagged TIC xxxxx and it is not on ExoFOP yet"). It has zero overlap with your Computer Vision project, and the inputs are small enough (10^3–10^4-point sequences, under 1M parameters) to train on your 16-core CPU. That matters because your Colab free quota is gone. The two strongest alternatives are a **geomagnetic-storm (Dst) forecaster tested on solar cycle 25**, including the May 2024 G5 "Gannon" storm, and a **gravitational-lens inverter with a differentiable lens-equation layer**. The storm forecaster is the most "useful" option and trains in minutes on a CPU. The lens inverter is the most visually stunning, and although it is an image task its core contribution is physics, not classification. What all the good options share is that the novelty comes from changing the *question* (single transits, extreme storms, physics-in-the-loop, sim-to-real), not from swapping the backbone. The field's own reviews say most astro-DL work is already computer-vision classification ([Dawes Review 10](https://ar5iv.labs.arxiv.org/html/2210.01813)). For compute, use Kaggle's roughly 30 free GPU-hours/week as the backbone and keep about $10 of Colab Pay-As-You-Go as a fallback. Your timeline is about 6.5 weeks to the 7 Jan 2027 proposal and about 12 weeks to the 14 Feb 2027 deadline. That is enough for any of the top three if you pick this week and get a data pipeline plus a baseline running before the proposal.

## Five projects that pass the course spec and the compute test

Each idea below meets every requirement in the course spec. Each is a novel angle rather than a replication, uses a custom architecture with a stated inductive bias, has a public dataset that needs real preprocessing and augmentation, has at least one strong baseline, and has a natural "challenges and future work" story. They are ranked by a combined judgment of cool factor, usefulness, novelty, feasibility on your hardware, and distinctness from your CV project.

### 1. Single-transit exoplanet hunter with a physics-informed decoder (top pick)

**Pitch.** Deep-learning transit vetting is mature. ExoMiner++ classified 147,568 TESS 2-min signals and introduced 50 new community candidates ([arXiv:2502.09790](https://arxiv.org/abs/2502.09790)), and ExoMiner++ 2.0 extends this to full-frame images ([arXiv:2601.14877](https://arxiv.org/html/2601.14877v2)). The gap is **non-periodic, single-transit events**, which standard phase-folding pipelines ignore. Planet Hunters TESS showed this: 73 of its 90 best candidates were single transits that the main pipelines missed ([arXiv:2011.13944](https://arxiv.org/abs/2011.13944)). A 2025 transformer that skips phase folding found 214 new candidates, 88 of them single-transit ([arXiv:2502.07542](https://arxiv.org/abs/2502.07542v2)). That paper proves the direction is real, so your own contribution has to be narrower. Options are a specific stellar population (for example M dwarfs), the newest sectors, calibrated uncertainty, or a physics-interpretable latent space.

| Component | Plan |
|---|---|
| Dataset | TESS SPOC 2-min / QLP FFI light curves via `lightkurve` (free from MAST). Labels: ExoFOP TOI dispositions. Synthetic positives: `batman`-injected transits. Augmentation: injection at varied depth/SNR/duration, noise and systematics injection, random windowing. Normalization: per-sector detrending and median normalization |
| Custom architecture | 1D CNN front-end (local shape) → small transformer (long context, no folding) → two heads: (a) transit/no-transit + uncertainty, (b) a **differentiable transit-model decoder** whose latent variables are physical (Rp/R*, impact parameter, duration). The residual between data and decoded model feeds a planet-vs-false-positive score |
| Baselines | Box Least Squares (`astropy`) or TLS; an AstroNet-style 1D CNN on folded views |
| Metrics | AUC-PR, recall at fixed precision, **injection-recovery completeness vs depth/SNR**, calibration (ECE) |
| Compute | CPU-feasible: about 10^4–10^5 windows of 1–2k points, model under 1M params. Data download is the real bottleneck, so cache sectors locally |
| Video "wow" | Scan one recent sector live, show the top-10 ranked dips, then reveal which are known TOIs, which are eclipsing binaries, and which are **not yet on ExoFOP** |
| Main risks | Most "new" hits will be eclipsing binaries, blends or systematics. Frame them as "candidates not in ExoFOP as of date X", never as discoveries. Cross-match against ExoFOP directly, because the NASA Exoplanet Archive TOI table lags about a week ([NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/docs/TESSMission.html)). Submitting a CTOI is optional and is your own decision ([MIT TESS](https://tess.mit.edu/toi-releases)) |

### 2. Cycle-25 geomagnetic storm forecaster with physics-gated uncertainty

**Pitch.** Forecast the Dst index (or Kp) 1–12 hours ahead from upstream solar-wind data. Train on solar cycles 23–24 and **test on cycle 25, which includes the May 2024 G5 storm**. This is the most directly "useful" idea, because geomagnetic storms damage satellites and power grids. There is a recent template for the cycle-25 hold-out: a 2025 XGBoost model trained on cycles 20–24 and tested on cycle 25 using NASA OMNIWeb data ([JSAI GeoSciAI 2025](https://www.jstage.jst.go.jp/article/jsaisigtwo/2025/GeoSciAI-002/2025_05/_article/-char/en)). A Bayesian "Dst Transformer" with aleatoric and epistemic uncertainty sets the DL bar ([arXiv:2205.02447](https://arxiv.org/abs/2205.02447)).

| Component | Plan |
|---|---|
| Dataset | NASA OMNIWeb hourly solar wind + IMF + Dst/Kp (CSV, small). Optional extras: neutron-monitor cosmic-ray data, which a 2025 physics-informed LSTM used to improve 48 h skill ([arXiv:2512.22003](https://arxiv.org/pdf/2512.22003v1)) |
| Custom architecture | Two-branch model: a **physics branch** encoding a Burton-equation-style Dst injection/decay residual, plus an attention branch over the solar-wind history. A learned gate or mixture-of-experts switches by storm phase. Quantile or Gaussian output head gives probabilistic forecasts |
| Baselines | Persistence; XGBoost (as in the JSAI paper); plain LSTM |
| Metrics | RMSE, **storm-time RMSE**, True Skill Statistic for Kp ≥ 5 events, CRPS for the probabilistic output |
| Compute | CPU, minutes per run. The best fit of all ideas for your hardware |
| Video "wow" | Forecast vs actual Dst across May 2024, overlaid on a public SDO/CME clip, plus attention maps showing which solar-wind channels the model watched |
| Main risks | Lower novelty unless you commit to the extreme-event or physics-gating angle. Recent cycle-25 Dst values may be provisional rather than final, so check the Kyoto WDC status before building the test set. This was not verified in the research |

**Close sibling, equally strong on "useful":** *LEO satellite drag forecasting* on the MIT STORM-AI 2025 dataset. The task is to predict 3 days of atmospheric density from 60 days of space weather, with the NRLMSIS 2.0 physics model as a built-in baseline. The full train/eval splits are archived on Harvard Dataverse ([STORM-AI dataset](https://2025-ai-challenge.readthedocs.io/en/latest/dataset.html)). A residual-on-physics-model approach did well in G5 storms ([STORM-AI results](https://2025-ai-challenge.readthedocs.io/en/latest/results.html)), which gives you a ready-made "beat the physics model" narrative.

### 3. Differentiable gravitational-lens inverter: observed arc to source galaxy

**Pitch.** An encoder predicts lens parameters (Einstein radius, ellipticity, centre, shear). A **fixed, differentiable lens-equation layer**, written in PyTorch with `grid_sample`, maps the observed image back to the source plane. A small decoder then reconstructs the un-lensed galaxy, and the training loss is the re-lensed image reconstruction. This is unlike standard image classification, because physics sits inside the network. Lensing is also the most cinematic topic in the notes. The common version, DeepLense 3-class substructure classification, is the GSoC entry test and essentially solved: baselines reach AUC about 0.96–0.98 ([arXiv:2512.06642](https://arxiv.org/abs/2512.06642); [ML4SCI DeepLense](https://ml4sci.org/gsoc/projects/2025/project_DEEPLENSE.html)). The inverter is novel because it makes the physics the core of the model. An optional extension classifies the *residuals* to detect dark-matter substructure, which reframes the saturated test.

| Component | Plan |
|---|---|
| Dataset | Self-generated `lenstronomy` simulations at 64×64 (unlimited, labels exact), optionally the DeepLense sets (about 90k 64×64 single-channel `.npy`). Augmentation: PSF, noise, rotation. Stretch goal: test on real Euclid Q1 grade-A lenses ([arXiv:2503.15326](https://arxiv.org/pdf/2503.15326)) |
| Custom architecture | CNN encoder → differentiable SIE ray-tracer → source decoder → re-lens loss (physics-constrained autoencoder) |
| Baselines | Plain CNN regressor on lens parameters; unconstrained autoencoder; for the substructure extension, ResNet18 (AUC ~0.98) and MAE-ViT (0.968) |
| Metrics | Lens-parameter MAE/R², reconstruction SSIM, residual χ²; AUC for the substructure extension |
| Compute | CPU-feasible at 64 px with a small CNN; a few Kaggle T4 hours for sweeps |
| Video "wow" | Animation: observed Einstein ring → model "un-bends" it → recovered source galaxy → residual map exposing hidden substructure |
| Main risks | It is still images, so state explicitly in both courses why the projects differ (physics inversion vs. your CV task). Writing the ray-tracer layer correctly takes time, so validate it against lenstronomy in week 1. The DeepLense download links and licence were not confirmed |

### 4. Hearing black holes: 1D raw-strain glitch-vs-chirp classifier on LIGO O4a

**Pitch.** LIGO's O4a strain data went public in August 2025 together with GWTC-4.0 ([GWOSC](https://gwosc.org/news/o4a-open-data-release/)). Gravity Spy classifies detector glitches from 2D Omega-scan *images* ([Zenodo 5649212](https://zenodo.org/record/5649212)). You would do it on the **raw 1D whitened strain**, which is a novel framing and keeps you clear of CV. In the G2Net Kaggle competition, the winner found that learnable 1D-to-2D front ends beat fixed spectrograms ([G2Net winner talk](https://indico.ego-gw.it/event/464/contributions/4135/attachments/2277/4019/G2Net%20Kaggle%20Competition%20Winner%20Talk.pdf)). That supports a fully 1D architecture as a reasonable research bet.

| Component | Plan |
|---|---|
| Dataset | 1–4 s strain segments around Gravity Spy-labelled glitches plus injected BBH waveforms (`gwpy`/`gwosc`, `pycbc`) |
| Custom architecture | WaveNet-style dilated 1D CNN → transformer, with a two-detector (H1/L1) cross-attention block |
| Baselines | Matched-filter SNR threshold; Gravity Spy's own labels/outputs |
| Metrics | ROC-AUC, TPR at fixed false-alarm rate, per-glitch-class confusion matrix |
| Compute | About 8k samples per 2 s segment at 4096 Hz; 10^4–10^5 samples train in hours on a CPU, faster on Kaggle |
| Video "wow" | Play the sonified chirp of a real event next to a "blip" glitch, then show the model telling them apart |
| Main risks | The heaviest data engineering of the top five (strain retrieval, whitening, injection). A 2025 Gravity Spy O4 label release was not found, so plan on O3 labels |

### 5. Sim-to-real supernova classifier on live Rubin alerts

**Pitch.** Rubin's alert stream started flowing to brokers on 25 Feb 2026, at about 7M alerts per night ([ZTF/Babamul news](https://www.ztf.caltech.edu/new/babamul-goes-live.html)). Train an *early-epoch* classifier on simulated ELAsTiCC or PLAsTiCC light curves, then test it on real Rubin/ZTF objects through the ALeRCE client, which is operational for Rubin ([ALeRCE RAPID 2026](https://conference.ipac.caltech.edu/rapid-hotwiring2026/talks/GCabrera-Vives_talk_rapid2026.pdf)). The novelty is the sim-to-real gap plus a calibrated "I don't know yet" option, which together make this the most 2026-topical idea.

| Component | Plan |
|---|---|
| Dataset | PLAsTiCC (about 7.5 GB on Zenodo, also on HF) ([Zenodo 2539456](https://zenodo.org/record/2539456)), truncated to the first N detections. Real test set: ALeRCE objects with spectroscopic labels |
| Custom architecture | Continuous-time transformer with learned time embeddings for irregular sampling and per-band tokens; abstention head |
| Baselines | Random forest / LightGBM on hand-made features. Reference: ATAT reaches 82.9 macro-F1 vs 79.4 for a random forest on ELAsTiCC ([arXiv:2405.03078](https://arxiv.org/html/2405.03078v2)) |
| Metrics | Macro-F1 and accuracy vs days since first detection; PLAsTiCC weighted log-loss; sim-vs-real performance drop |
| Compute | PLAsTiCC train set (about 8k objects) trains in minutes on a CPU |
| Video "wow" | "My model classified supernovae Rubin saw last month, before the spectra came in" |
| Main risks | The ELAsTiCC download path and broker data-rights terms were not verified. PLAsTiCC alone is a well-trodden replication, so the real-data test is what makes it novel |

## Scorecard: the TESS hunter leads on balance, the storm forecaster on safety

Scores are 1–5 (5 = best). For **CV-overlap**, 5 means no overlap with your Computer Vision project. Feasibility weighs your current hardware (CPU plus free Kaggle) and data-wrangling load. The scores are my own judgments built from the notes, not measured quantities.

| # | Idea | Novelty | Usefulness | Cool factor | Feasibility | CV-overlap (5 = none) | Total /25 |
|---|---|---|---|---|---|---|---|
| 1 | TESS single-transit hunter + physics decoder | 4 | 4 | 5 | 4 | 5 | **22** |
| 2 | Cycle-25 Dst storm forecaster (physics-gated) | 3 | 5 | 4 | 5 | 5 | **22** |
| 3 | Differentiable lens inverter | 5 | 3 | 5 | 3 | 3 | **19** |
| 4 | 1D raw-strain LIGO glitch/chirp classifier | 4 | 3 | 5 | 3 | 5 | **20** |
| 5 | Sim-to-real Rubin alert classifier | 4 | 4 | 4 | 3 | 5 | **20** |
| 6 | STORM-AI satellite-drag residual-on-MSIS | 3 | 5 | 3 | 4 | 5 | 20 |
| 7 | Kelvins collision-risk sequence model (221 MB) ([Zenodo](https://zenodo.org/records/4463683)) | 3 | 5 | 4 | 4 | 5 | 21 |
| 8 | Gaia XP → stellar parameters transformer with UQ | 4 | 3 | 2 | 5 | 5 | 19 |
| 9 | "Weird galaxy finder" (SSL embeddings + anomaly gallery) | 4 | 3 | 5 | 3 | 2 | 17 |
| 10 | ESA-ADB spacecraft telemetry anomaly (graph + temporal) ([arXiv:2406.17826](https://arxiv.org/pdf/2406.17826)) | 3 | 5 | 2 | 4 | 5 | 19 |
| 11 | FRB repeater prediction (CHIME Catalog 2) ([arXiv:2601.09399](https://arxiv.org/pdf/2601.09399)) | 4 | 3 | 3 | 4 | 5 | 19 |
| 12 | JWST "little red dot" finder ([arXiv:2611.06026](https://arxiv.org/pdf/2611.06026)) | 5 | 3 | 5 | 2 | 2 | 17 |

The scorecard shows a real trade-off. **The Kelvins collision-avoidance project scores close to the top three** because its data is tiny and its story ("will these two satellites collide?") is strong. Its known weakness is that the naive "latest risk" baseline was notoriously hard to beat in the original competition ([arXiv:2008.03069](https://arxiv.org/pdf/2008.03069)). That makes for an honest video, but you could end up reporting a loss. The lens inverter scores highest on novelty but loses points because it is image-based, which you have to manage alongside your CV course. Pick **#1 if you want the most astronomy-flavoured "wow"**, **#2 if you want the lowest-risk path to a polished result**, and **#3 if the visuals matter most and your CV project is clearly different**.

## Clichés that will read as "tutorial", not "novel"

The spec requires a problem that is "novel or a unique application", and that rules out the most popular astro-DL datasets in their default form. **Galaxy10/Galaxy Zoo morphology classification** is saturated. Even the "custom architecture" twist, rotation-equivariant CNNs, was already published at 95.5% accuracy with public code ([arXiv:2311.01500](https://arxiv.org/abs/2311.01500)). Galaxy-morphology DL now has its own survey papers ([Cumbria survey](https://research.cumbria.ac.uk/en/publications/galaxy-morphology-classification-using-deep-learning-a-compact-su/)), and it is pure image classification, so it overlaps your CV project directly. **DeepLense 3-class substructure with a ResNet** is the GSoC entry test, with baselines near AUC 0.98 ([arXiv:2512.06642](https://arxiv.org/abs/2512.06642)). **HTRU2 pulsar classification** has only 8 features and 17,898 rows, and the notes describe it as small for DL and heavily imbalanced ([UCI](https://archive.ics.uci.edu/dataset/372/htru2)). **The Kaggle SETI "E.T. Signal Search"** is spectrogram image classification with a public leaderboard since 2021, and its first release was withdrawn over a data leak ([arXiv:2412.05786](https://arxiv.org/pdf/2412.05786)). The notes also flag the **Kaggle "Kepler labelled time series" CSV**, **SDSS17 star/galaxy/quasar tabular data** (gradient boosting already solves it) and **plain PLAsTiCC replications** as overdone. That is the researchers' inference from how saturated the literature is, not a sourced ranking. Finally, avoid **SPEED+ spacecraft pose (16.9 GB)** and **full AI4Mars (17.8 GB)**. They exceed a sensible data budget and are pure CV ([Zenodo SPEED+](https://zenodo.org/record/5588480); [Zenodo AI4Mars](https://zenodo.org/records/15995036)). Also avoid **SuryaBench**, whose native 4096×4096 SDO frames are far beyond your compute ([arXiv:2508.14107](https://arxiv.org/html/2508.14107v1)).

The common thread is that any of these *datasets* can still be used if you change the question. Examples are cross-survey domain shift, anomaly search, or physics-in-the-loop. Retraining a classifier on them is not a new question.

## Getting started: Kaggle as the engine, your CPU as the workbench

**Compute stack.** Kaggle is the strongest free option. Secondary sources put the quota at about **30 GPU-hours/week** (it floats with demand), with 12-hour sessions on one P100 or 2×T4, resetting Saturday 00:00 UTC ([gpuperhour](https://gpuperhour.com/blog/free-cloud-gpus-and-credits); [NVIDIA blog](https://developer.nvidia.com/blog/how-kaggle-makes-gpus-accessible-to-5-million-data-scientists/)). Over the 12 weeks to the deadline that is roughly 300+ GPU-hours, far more than any top-five idea needs. Two caveats: Kaggle's own docs do not state the quota size, and using both T4s needs DataParallel/DDP, although one T4 is plenty here. For burst capacity, **Colab Pay-As-You-Go** costs about $9.99 per 100 compute units, and a T4 measured at about 1.19 units/hour works out to **roughly $0.12/hour, so $10 buys about 80 T4-hours** ([McCormick](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/)). Secondary pools are **Lightning AI** (15 free credits/month, quoted as about 22 T4-hours, though a September 2026 reprice may change this) ([aicreditmart](https://aicreditmart.com/ai-credits-providers/lightning-ai-free-plan-22-gpu-hours-month-guide-2026/)) and **SageMaker Studio Lab** (4 GPU-hours per 24 h, no credit card) ([AWS](https://aws.amazon.com/pt/sagemaker/studio-lab/)). **Hugging Face ZeroGPU** gives only minutes per day, which is the wrong tool for training. It is a good fit for an interactive demo in the video ("upload a light curve, get a prediction") ([HF ZeroGPU docs](https://huggingface.co/docs/hub/spaces-zerogpu)). It is also worth asking your department whether students get HPC access.

**What your 16-core CPU can do.** No benchmark source was found, so treat these as estimates and measure early by timing one epoch on a 1k-sample subset. A 1D CNN or small transformer on sequences of about 1–2k points with under 1M parameters runs at thousands of samples per second. A 64×64 image CNN on tens of thousands of images takes about 1–3 minutes per epoch. Linear probes or MLPs on frozen foundation-model embeddings are trivial. ViT fine-tuning at full resolution is *not* CPU-viable. The most efficient split of work is to do data pipelines, baselines and small-model iteration on the CPU with `torch.set_num_threads(16)`, and send hyperparameter sweeps and final runs to Kaggle. This is also why the 1D ideas (#1, #2, #4, #5) are favoured: your hardware handles them natively.

**Data tooling, one install each.** `lightkurve` for TESS/Kepler light curves; `astroquery` for MAST, Gaia, SDSS and VizieR; NASA OMNIWeb CSVs for solar wind; `gwpy`/`gwosc` for LIGO strain; `lenstronomy` for lens simulations. The **Multimodal Universe** serves standardized subsets from 100 TB across 20+ surveys as Hugging Face datasets that stream ([arXiv:2412.02527](https://arxiv.org/pdf/2412.02527)). For a stronger-baseline option, frozen foundation-model embeddings such as **Astromer 2** for light curves (few-shot from 20 samples per class) ([arXiv:2502.02717](https://arxiv.org/abs/2502.02717v1)) or **Zoobot** for galaxies ([Zoobot](https://github.com/mwalmsley/zoobot)) give you a credible "beat the foundation model on a niche task" comparison. That is a realistic goal, because J. Wu's 2025 review concludes that astronomy foundation models have, in general, not yet produced discoveries ([Wu 2025](https://jwuphysics.github.io/blog/2025/05/foundation-models-in-astronomy)).

**Calendar built backwards from Moodle.** Week of 22 Nov: pick the idea, download a data slice, and time a CPU epoch. By about 20 Dec: data pipeline plus classical baseline (BLS, persistence/XGBoost, or matched-filter) working, because this is what makes the proposal concrete. **7 Jan 2027: submit the proposal** with the baseline number in hand and the custom architecture diagram. 7 Jan – 25 Jan: custom architecture, ablations, Kaggle sweeps. 25 Jan – 5 Feb: the "discovery"/real-data run (TESS sector scan, May 2024 storm, real lenses, Rubin alerts), error analysis, and challenges/future work. 5–14 Feb: notebook clean-up, public share, and the 10–15 minute YouTube video. That leaves a week of slack before the 14 Feb deadline.

## Conclusion

The best student astronomy projects that produced real science share a pattern: a large public archive, a model aimed at a gap the main pipelines leave, and an honest ranked candidate list at the end. A high-school student's VARnet model flagged about 1.5M variable-object candidates in NEOWISE data and became a refereed AJ paper ([NEOWISE/IPAC](https://neowise.ipac.caltech.edu/news/neowise20250411/)). An undergraduate-heavy DESI team trained a lens finder whose candidates were confirmed with Hubble ([LBNL](https://newscenter.lbl.gov/2020/05/14/seeing-the-universe-through-new-lenses/)). Your course project does not need to discover anything. Borrowing that *structure*, though, is what turns a technically correct notebook into a video people remember: train on labelled or simulated data, beat a classical baseline, then point the model at real, unexplored data and inspect what it finds.

That favours ideas where the final act happens on fresh, real data: a recent TESS sector, solar cycle 25, Euclid lenses, or this year's Rubin alerts. It also explains why the losing compute position turns out to be an advantage. Losing Colab pushes you toward 1D, physics-informed models, which are both CPU-friendly and less crowded than image classification. If you are torn, choose the TESS hunter and keep the Dst forecaster as a fallback. Both share a time-series toolchain, so a pivot in January would cost days, not weeks.
