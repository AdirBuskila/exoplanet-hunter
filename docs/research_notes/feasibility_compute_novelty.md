# Feasibility, Compute and Novelty Landscape for an Undergraduate Astronomy Deep-Learning Project (late 2026)

Context: individual student, about 2.5 months, custom architecture plus baseline comparison required, 10-15 minute video, Colab free GPU quota exhausted. Research date: 2026-11-22. Many compute quotas come from secondary blogs and change often. Check each one in the live account before relying on it.

## Free/cheap GPU options once the Colab free tier is exhausted

### Takeaway
Kaggle (about 30 GPU-hours/week, T4x2 or P100, 12 h sessions) is the strongest free backbone. Colab Pay-As-You-Go at roughly $0.12/T4-hour is the cheapest paid top-up: $10 buys about 80 T4-hours. Lightning AI (15 credits/month) and SageMaker Studio Lab (4 GPU-h/day) are useful secondary pools. Hugging Face ZeroGPU suits hosting a demo, not training.

### Cited Findings
- **Kaggle:** Secondary sources put the weekly GPU quota at about 30 h. The quota "floats" with demand, and one user reports 30-41 h/week. A September 2026 review says Kaggle's docs do not state the quota size. The docs do set 12 h max sessions for CPU/GPU and 9 h for TPU. The quota resets Saturday 00:00 UTC (per one source). Hardware is either one P100 (16 GB) or 2x T4 (32 GB combined). Linking Colab Pro/Pro+ reportedly adds 15/30 Kaggle GPU-h/week, which may be a limited-time promotion — [gpuperhour.com: Free Cloud GPUs in 2026](https://gpuperhour.com/blog/free-cloud-gpus-and-credits); [Awesome Free Compute 2026](https://amitpandeytiktok.github.io/awesome-free-compute-2026/compute.html); [NVIDIA blog on Kaggle GPUs](https://developer.nvidia.com/blog/how-kaggle-makes-gpus-accessible-to-5-million-data-scientists/)
- **Colab Pay-As-You-Go / Pro:** About $0.10 per compute unit ($9.99 for 100 units for both Pro and PAYG, per a 2026 guide). A T4 was measured at about 1.19 units/h in a table updated March 2026, roughly $0.12/h, and the author notes the rate fluctuates. An older DEV article gives 1.96 units/h (about 51 h per 100 units), likely from earlier pricing. Premium GPUs (L4/A100) burn units faster — [McCormick: Colab GPUs Features & Pricing](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/); [gpuperhour: Colab alternatives](https://gpuperhour.com/blog/google-colab-alternatives); [DEV: Is Colab Pro worth it](https://dev.to/rushichaudhari/is-google-colab-pro-really-worth-it-5531); [TensorFlow blog 2022 PAYG launch](https://blog.tensorflow.org/2022/09/colabs-pay-as-you-go-offers-more-access-to-powerful-nvidia-compute-for-machine-learning.html)
- **Colab Enterprise** (a separate GCP product) listed a T4 at $0.42/h in Iowa on 21 Sept 2026. It does not use compute units — [Colab Enterprise pricing](https://cloud.google.com/colab/pricing)
- **Lightning AI:** The free plan gives 15 credits/month (1 credit is about $1), quoted as about 22 T4-hours. Fewer hours on A10G/L40S, and interruptible machines stretch further. Credits expire monthly, and the free plan includes one Studio that restarts every 4 h. A UsagePricing entry dated 21 Sept 2026 mentions a GPU rate-card reprice and possibly a switch to a one-time grant. That claim is unconfirmed, so check lightning.ai/pricing — [aicreditmart Lightning guide](https://aicreditmart.com/ai-credits-providers/lightning-ai-free-plan-22-gpu-hours-month-guide-2026/); [UsagePricing Lightning reprice 2026-09-21](https://www.usagepricing.com/blueprint/activity/lightning-ai-2026-09-21-gpu-rate-card-reprice); [Lightning billing FAQ](https://lightning.ai/docs/platform/overview/faq/billing.md)
- **SageMaker Studio Lab:** GPU sessions are up to 4 h, capped at 4 h per 24 h. It needs no AWS account or credit card and includes 15 GB of persistent storage. No 2026 change was found — [AWS Studio Lab docs (zh-TW)](https://docs.aws.amazon.com/zh_tw/sagemaker/latest/dg/studio-lab-overview.html); [AWS Studio Lab page](https://aws.amazon.com/pt/sagemaker/studio-lab/); [DataCamp tutorial](https://www.datacamp.com/th/tutorial/sagemaker-studio-lab)
- **Hugging Face ZeroGPU:** An H200 slice (70 GB VRAM) attached dynamically to Gradio Spaces. Daily quota is 5 min free / 40 min PRO on the newer docs page, versus 3.5 / 25 min on older pages and forums. PRO users can go over quota at $1 per 10 GPU-minutes (changelog dated April 2026) — [HF ZeroGPU docs](https://huggingface.co/docs/hub/spaces-zerogpu); [HF changelog: ZeroGPU over-quota](https://api-inference.huggingface.co/changelog/zerogpu-overquota); [HF forum: PRO quota](https://discuss.huggingface.co/t/what-is-the-daily-quota-for-zerogpu-for-pro-users/133470)
- **University resources:** University HPC/GPU access for ML students is a common recommendation, for example Illinois' guide on free compute — [Illinois Answers: free computing resources](https://answers.illinois.edu/122558)

### Inferences
- A practical stack: Kaggle (30 h/week, about 300 h over 10 weeks) as the main trainer, plus $10-20 of Colab PAYG (about 80-160 T4-hours) as burst capacity, plus Lightning/Studio Lab for extra runs. That is plenty for small/medium CNNs, 1D transformers, and fine-tuning frozen foundation-model backbones. It is not enough to pretrain a foundation model.
- ZeroGPU or a CPU HF Space is a good fit for an interactive demo in the video (for example, "upload a light curve, get a prediction").
- Kaggle's 2x T4 needs DataParallel/DDP to use both GPUs. A single T4 is usually enough for small models.

### Gaps
- Paperspace/Gradient free tier status for 2026: no current source found. Historically it had a free M4000 tier, but this may have been discontinued after the DigitalOcean acquisition. Treat as unverified.
- Official Kaggle weekly quota number: not in Kaggle docs per the cited review.
- Lightning's switch to a one-time grant is unconfirmed.

## What a 16-core CPU with no GPU can realistically train

### Takeaway
No benchmark source was found. The estimates below are reasoned. A 16-core CPU is viable for 1D CNNs/small transformers on light curves or spectra (sequence length ≤ ~2k, ≤ ~1M params), for 64x64 image CNNs on tens of thousands of images, and for linear probes/MLPs on frozen foundation-model embeddings. It is not viable for ViT fine-tuning at full resolution or for training on full Galaxy10 at 256px.

### Cited Findings
- Galaxy10 DECaLS: 17,736 images, 256x256x3 (g, r, z), 10 classes, 2.54 GB HDF5 — [astroNN Galaxy10 docs](https://astronn.readthedocs.io/en/latest/galaxy10.html). Downsampling to 64px reduces compute per image about 16x.
- Zoobot offers small encoders such as ConvNeXT-Nano (15.6M params), EfficientNet-B0 and ResNet18 on the HF Hub, while larger ones "need cluster-grade GPUs (V100+)" — [Zoobot pretrained models docs](https://zoobot.readthedocs.io/en/latest/pretrained_models.html); [HF Zoobot encoders collection](https://huggingface.co/collections/mwalmsley/zoobot-encoders)

### Inferences
These are reasoned estimates, not measured benchmarks:
- A ResNet-18-scale CNN at 64x64 on a modern 16-core CPU in PyTorch probably runs at a few hundred images per second for training. One epoch over about 18k images would take about 1-3 minutes, so 50 epochs fits within an hour or two.
- A 1D CNN (around 100k-1M params) on light curves of about 1-2k points runs at thousands of samples per second. A small transformer with about 4 layers, d=128 and sequence length 512 (with patching) is feasible on CPU over hours.
- Pre-computing frozen embeddings (Zoobot/AstroCLIP/AstroPT) once on a GPU, then iterating on custom heads on the CPU, is the most efficient way to split the work.
- A quick benchmark early in the project is the way to replace these estimates: time one epoch on a 1k-sample subset.

### Gaps
- No published CPU-training throughput benchmarks were found for these model sizes. The numbers above need empirical verification.

## Data-access tools and ready-to-use ML datasets

### Takeaway
The fastest start is a single `pip install` plus a single loader call: astroNN Galaxy10 (2.5 GB, labelled), Multimodal Universe (MMU) subsets streamed from the HF Hub, or Zoobot/AstroCLIP/AstroPT checkpoints from HF. lightkurve/astroquery give raw survey access but need more preprocessing and labelling work.

### Cited Findings
- Multimodal Universe: about 100 TB (v1 listed at 98.34 TB) from more than 20 surveys, with images, spectra, light curves and hyperspectral cubes. It holds over 120M galaxy images and more than 5M spectra. Data is served from Flatiron via HTTPS/Globus, with every subset available as a standardized HF dataset that can be downloaded or streamed. It is a NeurIPS 2024 Datasets & Benchmarks paper (arXiv:2412.02527) — [arXiv 2412.02527](https://arxiv.org/pdf/2412.02527); [NERSC MMU portal](https://portal.nersc.gov/cfs/cosmo/data/mmu/); [Oxford Physics news](https://www.physics.ox.ac.uk/news/massive-dataset-accelerate-ai-research-astronomy); [Berkeley Physics news](https://physics.berkeley.edu/node/2390)
- MMU includes cross-matched subsets, for example DESI x HSC on the HF Hub — [HF desi_hsc_crossmatched](https://huggingface.co/datasets/HCVYM5w6Gn/desi_hsc_crossmatched)
- Galaxy10 DECaLS: 17,736 images, 10 classes, 2.54 GB, downloaded via Zenodo or `astroNN.datasets.load_galaxy10()` — [astroNN docs](https://astronn.readthedocs.io/en/latest/galaxy10.html)
- AstroCLIP pretrained weights and single-modal image/spectrum models are on the HF Hub under the MIT licence — [AstroCLIP GitHub](https://github.com/PolymathicAI/AstroCLIP)
- AstroPT installs with `pip install astropt` and loads via `load_astropt` from HF (`smith42/astropt_sparse`). Version compatibility matters — [PyPI astropt](https://pypi.org/project/astropt/2.0.1/); [HF Smith42/astroPT](https://huggingface.co/Smith42/astroPT)
- Zoobot loads with `FinetuneableZoobotClassifier(name='hf_hub:mwalmsley/zoobot-encoder-convnext_nano')`. The README includes a Colab notebook and a ring-galaxy finetuning example — [Zoobot GitHub](https://github.com/mwalmsley/zoobot); [Zoobot docs](https://zoobot.readthedocs.io/en/latest/pretrained_models.html)

### Inferences
- MMU's value for a student project is cross-matched multimodal pairs (image + spectrum, photometry + spectrum) that are already standardized. This makes multimodal or cross-modal projects feasible in weeks, where they would normally take months of data wrangling.
- lightkurve (TESS/Kepler light curves) and astroquery (MAST, Gaia, SDSS, VizieR) are standard. For a 2.5-month project, labels are the bottleneck, so reusing a labelled catalogue (TOI lists, Galaxy Zoo vote fractions, Gaia variability classes) is essential.

### Gaps
- Gaia DR3/DESI DR1 "ML-ready subsets" outside MMU were not separately researched. DESI DR1 was public in 2025, and Gaia DR4 is expected around December 2026, which should be verified. That would make a timely and novel angle if it lands mid-project.
- Exact sizes of individual MMU subsets were not retrieved. Check each HF dataset card.

## Astronomy foundation models 2023-2026 and how to use or beat them

### Takeaway
Many models now exist, including AstroCLIP, AstroPT, Maven, AstroM³, Zoobot, SpectraFM, FALCO and AION-1. Their scientific payoff is contested: J. Wu's 2025 review says that so far, in general, they have not produced discoveries. The obvious student recipe is to use a frozen FM embedding plus a linear or k-NN probe as the baseline. The custom architecture then wins on a specific downstream task through inductive bias (physics-aware, multimodal fusion, uncertainty-aware, or a time-series-specific design).

### Cited Findings
- Models listed in Wu's survey table include:
  - AstroCLIP (2023): images and spectra, contrastive
  - Maven (2024): photometry and spectra time series, contrastive, arXiv only
  - AstroM³ (2024): photometry, spectra and metadata
  - AstroPT (2024) and AstroPT-Euclid (2025): generative
  - FALCO (2025): Kepler time series, generative
  - SpectraFM (2024)
  - Gaia XP/RVS spectra model (2024)
  - GZ-Evo (2022)
  - Radio Galaxy Zoo and LOFAR SSL models

  — [J. Wu, Foundation Models in Astronomy (May 2025)](https://jwuphysics.github.io/blog/2025/05/foundation-models-in-astronomy)
- Wu asks whether FMs produce discoveries and answers "In general, the answer is no". He adds that most of their citations come from other model-release papers, and singles out Zoobot (about 200 science citations) as the exception — [Wu blog](https://jwuphysics.github.io/blog/2025/05/foundation-models-in-astronomy)
- AstroPT scales from about 1M to 2.1B params — [arXiv 2405.14930](https://arxiv.org/abs/2405.14930)
- AION-1 (arXiv 2510.17960, 2025) is a newer multimodal astronomy FM, and its paper describes Zoobot as built on about 100M human annotations — [arXiv 2510.17960](https://arxiv.org/html/2510.17960v1)
- Zoobot was trained on GZ-Evo (820k images, 100M+ votes). Its finetuned models need few labels, "either one... or several hundred", and beat ImageNet/scratch models on ring galaxies — [Zoobot GitHub](https://github.com/mwalmsley/zoobot); [arXiv 2110.12735](https://arxiv.org/abs/2110.12735)
- General vision FMs show performance gaps on astrophysics data because of distribution shift between natural and scientific images — [arXiv 2409.11175](https://arxiv.org/html/2409.11175v3)
- ML4PS 2025 (NeurIPS, 6 Dec 2025, San Diego) featured a paper on whether foundation models "see the same sky" — [ML4PS 2025](https://ml4physicalsciences.github.io/2025)

### Inferences
- Strong project templates:
  - **Template A:** Frozen FM (Zoobot/AstroCLIP/AstroPT) plus linear probe versus a custom small architecture trained from scratch on a niche task. Example tasks: rare-class detection, regressing a physical property such as redshift or stellar mass, or a cross-survey transfer. The custom model wins on label efficiency or out-of-distribution robustness.
  - **Template B:** A custom fusion head over two frozen FM embeddings, for example AstroCLIP image plus a spectrum or light-curve encoder, compared against each single-modality probe.
  - **Template C:** A time-domain model. Light-curve FMs are fewer and less mature, which leaves more room for a custom 1D transformer or state-space model.
- "Beating" a billion-parameter FM on its own pretraining distribution is unrealistic. Beating it on a narrow, out-of-distribution or label-scarce task with a well-motivated inductive bias is realistic and makes a good story.

### Gaps
- Availability of weights for Maven, AstroM³, FALCO and SpectraFM was not verified, since Wu lists only arXiv for several of them.
- AstroLLaMA (language model on arXiv abstracts) was not researched. It is only relevant if the project is NLP-oriented.

## Clichéd vs. open/interesting directions

### Takeaway
Reviews describe most astro-DL work as computer-vision classification. The open problems the field highlights are uncertainty quantification, domain shift (simulation to real, survey to survey), simulation-based inference (SBI) and its misspecification, interpretability, anomaly detection, and showing scientific value from FMs. A project framed around one of these themes on an under-used dataset reads as more original than another accuracy number on Galaxy Zoo, Kaggle Kepler or SDSS17.

### Cited Findings
- The Dawes Review 10 (Huertas-Company and Lanusse, PASA 2023) says the majority of DL work is oriented to computer-vision tasks. It lists UQ, interpretability, data labelling and sim-to-real domain shift as open challenges — [Dawes Review 10](https://ar5iv.labs.arxiv.org/html/2210.01813)
- The ICML 2025 ML4Astro workshop topics include FMs and their impact on discovery, efficient likelihood-based and simulation-based inference, and robustness to covariate shift and misspecification — [ML4Astro ICML 2025](https://ml4astro.github.io/icml2025)
- AstroAI 2025 keynote (Huertas-Company): how FMs could alleviate SBI limitations such as model drift. A 2026 conference abstract calls misspecification the key limitation of SBI — [AstroAI keynote](https://astroai.cfa.harvard.edu/workshop/abstracts/keynote_talks/huertas-company.html); [Heidelberg 2026 abstract](https://indico.physi.uni-heidelberg.de/event/1277/contributions/4195/)
- Galaxy-morphology DL now has its own survey papers (CNNs, ViTs, GNNs, hybrids, Oct 2025), which shows how saturated the task is — [Compact survey on galaxy morphology DL](https://research.cumbria.ac.uk/en/publications/galaxy-morphology-classification-using-deep-learning-a-compact-su/)
- Hložek (2025) discusses dataset and challenge design for astro-ML benchmarks — [Cambridge IAU proceedings](https://www.cambridge.org/core/journals/proceedings-of-the-international-astronomical-union/article/how-do-we-design-data-sets-for-machine-learning-astronomy/B39BF2F786596F2A351030AB022A1E8B)

### Inferences
- **Overdone:** Galaxy10/Galaxy Zoo morphology CNNs, the Kaggle "Kepler labelled time series" CSV (small, heavily imbalanced, solved many times over), SDSS17 star/galaxy/quasar tabular data (gradient boosting already does it nearly perfectly, so DL adds little), and PLAsTiCC replications. No source explicitly lists these as clichés; this is an inference from how saturated the literature is.
- **More distinctive with limited compute:**
  1. Cross-survey domain shift, for example a model trained on SDSS/Legacy and tested on HSC or Euclid Q1, measuring and mitigating the drop.
  2. Calibrated uncertainty (conformal prediction, deep ensembles) for photometric redshifts or stellar parameters.
  3. Anomaly or rare-object search with FM embeddings plus active learning, ending in a ranked list of candidates that the student inspects.
  4. Neural posterior estimation (SBI) on a cheap simulator, for example light-curve transit or lensing toys, with a misspecification test.
  5. Multimodal fusion on MMU cross-matched pairs.
  6. TESS light-curve search for single transits or anomalies missed by pipelines.

### Gaps
- No source was found that explicitly ranks "overdone student projects". The cliché list is an inference.
- The ML4PS 2025 accepted-paper list was not mined in detail.

## Student/hobbyist projects that produced real discoveries

### Takeaway
Successful cases share four traits: a large, under-mined public archive (NEOWISE, TESS, Hubble Legacy Archive), a targeted ML method aimed at a gap the main pipelines leave (variability, single transits, anomalies), an expert mentor or science team that validates candidates, and a released catalogue or paper.

### Cited Findings
- Matteo Paz (Pasadena high-school student) was mentored by Davy Kirkpatrick at Caltech/IPAC. His VARnet model (wavelet denoising plus a Fourier-based FEFT feature) flagged about 1.5M candidate variable objects in a decade of NEOWISE data. The result was the VarWISE catalogue and a single-author paper in the Astronomical Journal. He won the $250k Regeneron Science Talent Search, and Caltech researchers use the catalogue for binary-star studies — [NEOWISE/IPAC news (Apr 2025)](https://neowise.ipac.caltech.edu/news/neowise20250411/); [Smithsonian](https://www.smithsonianmag.com/smart-news/high-school-student-discovers-1-5-million-potential-new-astronomical-objects-by-developing-an-ai-algorithm-180986429/); [R&D World](https://www.rdworldonline.com/high-school-students-ai-model-spots-1-5-million-unknown-objects-in-nasa-neowise-data/)
- Planet Hunters TESS: more than 22,000 volunteers inspected sectors 1-26 and produced 90 promising candidates, 73 of them single-transit events. PHT recovers 85% of TOIs larger than 4 Earth radii. The project found TOI-813 b, TOI-2180 b and the TOI-2319 system, targeting transits the main pipelines ignored — [arXiv 2011.13944](https://arxiv.org/abs/2011.13944)
- Berkeley Lab/DESI lens search: a neural network trained on 423 known lenses and 9,451 non-lenses found lens candidates in Legacy Survey images, which were then confirmed with HST. Students were central, including undergraduate Christopher Storfer — [LBNL News 2020](https://newscenter.lbl.gov/2020/05/14/seeing-the-universe-through-new-lenses/)
- Hubble Asteroid Hunter: citizen scientists tagged 2,354 lens candidates in archival HST images, which experts then vetted — [arXiv 2207.06997](https://arxiv.org/abs/2207.06997)
- ESA's AnomalyMatch (O'Ryan and Gómez) searched nearly 100M Hubble Legacy Archive cutouts and found hundreds of anomalies, including lenses. This was not a student project, but it shows that a semi-supervised anomaly search with FM-style embeddings works at archive scale — [NASA Science](https://science.nasa.gov/missions/hubble/ai-unlocks-hundreds-of-cosmic-anomalies-in-hubble-archive/)

### Inferences
- For a 2.5-month project, a "mini-discovery" angle is feasible: run the trained model on unlabelled survey data (TESS sectors, Legacy Survey cutouts via MMU), rank the top-N candidates and inspect them by eye. Cross-matching against SIMBAD/VizieR shows which candidates are already known. A short list of new candidates is a strong video climax.
- A mentor or vetting step and a public release are what turned these from projects into discoveries. Contacting a local astronomy faculty member could add credibility.

### Gaps
- No evidence was found on how many undergraduate course projects lead to published candidates. Zooniverse ML-integrated projects (for example Galaxy Zoo + Zoobot active learning) were not researched in depth.
