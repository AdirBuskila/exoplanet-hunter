# AI-assisted (Claude): project-wide paths and default settings.
"""Central configuration. Every script and notebook reads its defaults from here."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW_DIR = DATA / "raw"                 # lightkurve download cache (FITS, deleted after conversion by default)
LC_DIR = DATA / "processed" / "lc"     # one compact .npz per (TIC, sector)
CATALOG_DIR = DATA / "catalogs"
RESULTS_DIR = ROOT / "results"

for _d in (RAW_DIR, LC_DIR, CATALOG_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

BTJD_OFFSET = 2457000.0                # TESS time = BJD - 2457000


@dataclass
class PipelineConfig:
    """Settings that define what one training example looks like.

    Defaults: 2-minute data binned x5 to a 10-minute cadence, 1024-point windows (about 7.1 days).
    Long-period planets have transits of roughly 3-15 hours, i.e. 18-90 points at this cadence.
    """
    cadence_min: float = 10.0          # cadence after binning, minutes
    window: int = 1024                 # points the model sees
    pad: int = 144                     # extra points each side (1 day) so detrending has context
    stride: int = 256                  # step between window starts when indexing light curves
    detrend_window_days: float = 2.0   # running-median width; must stay well above the transit duration
    max_nan_frac: float = 0.05         # skip windows with more missing points than this
    max_gap_points: int = 6            # gaps up to 1 hour are interpolated; longer ones split the data
    clip_sigma: float = 5.0            # clip upward outliers (flares, cosmic rays); dips are never clipped

    # Injection ranges (see inject.sample_transit_params)
    p_inject: float = 0.5              # fraction of training windows that get a synthetic transit
    rp_range: tuple = (0.02, 0.15)     # planet/star radius ratio, log-uniform
    period_range: tuple = (20.0, 400.0)  # days, log-uniform; only sets the transit duration
    rho_star_range: tuple = (0.3, 10.0)  # stellar density in solar units, log-uniform
    b_max: float = 0.9                 # impact parameter, uniform in [0, b_max]
    # Per-star injection (used when the dataset gets a star table with TIC radius and mass)
    rp_earth_range: tuple = (0.8, 12.0)      # planet radius in Earth radii, log-uniform
    max_rp_rs: float = 0.3                   # never inject a planet bigger than this fraction of the star
    fallback_rho_range: tuple = (5.0, 40.0)  # M-dwarf density (solar units) when TIC values are missing
    fallback_rstar_range: tuple = (0.1, 0.6)  # M-dwarf radius (Rsun) when TIC values are missing

    # Training-only augmentation (InjectionDataset(augment=True)); see augment.py and the 29 Nov design
    p_flare: float = 0.3               # windows that get synthetic flares (labelled: no transit from them)
    p_spot: float = 0.3                # windows that get synthetic spot modulation
    p_flip: float = 0.5                # time reversal (skipped when a synthetic flare was added)
    # AI-assisted (Claude), 13 Dec: fraction of the NON-injected training windows whose light curve is flipped
    # upside down (as the search's false-alarm test does), labelled 'no transit'. 0 = off (all models up to
    # run 7b); > 0 teaches the detector that flipped bumps/ramps are noise (option (c) of the 10 Dec noise test).
    p_neg_invert: float = 0.0
    # AI-assisted (Claude), 16 Dec: fraction of the TRAINING transits whose length is drawn as if the star had another density
    # (solar units, log-uniform), from red dwarfs to evolved Sun-like stars. Depth still comes from the star itself. 0 = off
    # (all models up to run 17): those hardly ever saw a transit longer than 9 hours and miss such real ones.
    p_wide_rho: float = 0.0
    wide_rho_range: tuple = (0.1, 5.0)
    # AI-assisted (Claude), 24 Dec: fraction of the TRAINING windows with a transit that get a second one, at least
    # second_min_gap_d days away: half of them the same planet again, half another planet of the same star (other
    # length, 30-100% of the depth). Both are marked; the physics head still answers for the first, the deeper one.
    # 0 = off (all models up to run 20: they never saw two dips in a window and trust such dips less).
    p_second_transit: float = 0.0
    second_min_gap_d: float = 1.0
    second_depth_range: tuple = (0.3, 1.0)

    @property
    def cadence_days(self) -> float:
        return self.cadence_min / 1440.0

    @property
    def context(self) -> int:
        return self.window + 2 * self.pad
