# AI-assisted (Claude): window indexing and the PyTorch injection dataset.
"""Training data = real TESS noise + synthetic transits.

Each example is a fixed-length window cut from a real light curve. With probability p_inject a
synthetic transit is injected, so the label and the true parameters are known exactly.
Windows that overlap a transit of a catalogued TOI are never used.
"""
from pathlib import Path
import re

import numpy as np
import torch
from torch.utils.data import Dataset

from .catalog import known_transit_mask
from .config import PipelineConfig
from .download import load_npz
from .inject import inject, sample_transit_params, sample_transit_params_for_star, star_density, true_depth

MIN_RSTAR = 0.08   # Rsun; smaller TIC radii (white dwarfs, bad values) use the fallback M-dwarf ranges
from .preprocess import bin_to_grid, clean, detrend, fill_small_gaps, normalize, robust_sigma

_TIC_RE = re.compile(r"TIC(\d+)_S(\d+)")


def tic_of(path: Path) -> int:
    return int(_TIC_RE.search(Path(path).name).group(1))


def split_by_star(paths, val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 42):
    """Split light-curve files into train/val/test so that no STAR appears in two splits."""
    tics = np.array(sorted({tic_of(p) for p in paths}))
    rng = np.random.default_rng(seed)
    rng.shuffle(tics)
    n_test = int(round(len(tics) * test_frac))
    n_val = int(round(len(tics) * val_frac))
    test, val = set(tics[:n_test].tolist()), set(tics[n_test:n_test + n_val].tolist())
    out = {"train": [], "val": [], "test": []}
    for p in paths:
        t = tic_of(p)
        out["test" if t in test else "val" if t in val else "train"].append(p)
    return out


def load_binned(path: Path, cfg: PipelineConfig):
    """Load one .npz, clean it, bin to the working cadence and fill short gaps. Returns (time, flux)."""
    d = load_npz(path)
    time, flux = clean(d["time"], d["flux"], clip_sigma=cfg.clip_sigma)
    time, flux = bin_to_grid(time, flux, cfg.cadence_days)
    return time, fill_small_gaps(flux, cfg.max_gap_points)


class InjectionDataset(Dataset):
    """Windows of real light curves with on-the-fly transit injection.

    Each item is a dict:
        x       float32 [1, window]  detrended flux in units of the noise sigma
        y       float32 scalar       1 if a transit was injected
        mask    float32 [window]     1 on in-transit points
        params  float32 [7]          depth, duration (days), t0 position in [0,1], Rp/Rs, impact parameter b,
                                     star density (solar), planet radius (R_earth); zeros if y=0.
                                     The last two are 0 without a star table.
        snr     float32 scalar       expected transit signal-to-noise (0 if y=0)

    deterministic=True gives the same injection for the same index every time (validation/test).
    star_table (columns tic, radius, mass): if given, transits are sized to each star (TIC radius and
    density). Stars with missing values use cfg.fallback_* M-dwarf ranges; their number is n_fallback_stars.
    """

    def __init__(self, paths, cfg: PipelineConfig | None = None, toi_table=None, deterministic: bool = False,
                 seed: int = 0, p_inject: float | None = None, star_table=None):
        self.cfg = cfg or PipelineConfig()
        self.paths = [Path(p) for p in paths]
        self.deterministic = deterministic
        self.seed = seed
        self.epoch = 0
        self.p_inject = self.cfg.p_inject if p_inject is None else p_inject
        self._lcs: list[tuple[np.ndarray, np.ndarray]] = []
        self.index: list[tuple[int, int]] = []
        self._stars: dict[int, tuple[float, float]] | None = None
        self.n_fallback_stars = 0
        if star_table is not None:
            st = star_table.drop_duplicates("tic")
            self._stars = {}
            for r in st.itertuples():
                rho = star_density(r.mass, r.radius)
                if np.isfinite(rho) and float(r.radius) >= MIN_RSTAR:
                    self._stars[int(r.tic)] = (float(r.radius), rho)
            tics = {tic_of(p) for p in self.paths}
            self.n_fallback_stars = len(tics - set(self._stars))
        self._tics = [tic_of(p) for p in self.paths]
        self._build_index(toi_table)

    def _build_index(self, toi_table):
        cfg = self.cfg
        by_tic = None
        if toi_table is not None:
            by_tic = {tic: g for tic, g in toi_table.groupby("tic")}
        for li, path in enumerate(self.paths):
            time, flux = load_binned(path, cfg)
            self._lcs.append((time, flux.astype(np.float64)))
            if flux.size < cfg.context:
                continue
            bad = ~np.isfinite(flux)
            if by_tic is not None and tic_of(path) in by_tic:
                bad_known = known_transit_mask(time, by_tic[tic_of(path)])
            else:
                bad_known = np.zeros_like(bad)
            nan_cum = np.concatenate(([0], np.cumsum(bad)))
            known_cum = np.concatenate(([0], np.cumsum(bad_known)))
            for start in range(0, flux.size - cfg.context + 1, cfg.stride):
                end = start + cfg.context
                if (nan_cum[end] - nan_cum[start]) > cfg.max_nan_frac * cfg.context:
                    continue
                if known_cum[end] - known_cum[start] > 0:
                    continue
                self.index.append((li, start))

    def set_epoch(self, epoch: int):
        """Call once per epoch so training sees new random injections each time."""
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.index)

    def get_numpy(self, i: int) -> dict:
        cfg = self.cfg
        li, start = self.index[i]
        time, flux = self._lcs[li]
        t = time[start:start + cfg.context]
        f = flux[start:start + cfg.context].copy()
        rng = np.random.default_rng([self.seed, 0 if self.deterministic else self.epoch, i])

        lo, hi = cfg.pad, cfg.pad + cfg.window
        y, params, snr, p = 0.0, np.zeros(7, np.float32), 0.0, None
        rho_used, rp_earth = 0.0, 0.0
        in_transit = np.zeros(cfg.context, bool)
        if rng.random() < self.p_inject:
            margin = 0.05 * (t[hi - 1] - t[lo])  # keep the mid-time away from the very edge
            if self._stars is None:
                p = sample_transit_params(rng, t[lo] + margin, t[hi - 1] - margin, cfg.rp_range,
                                          cfg.period_range, cfg.rho_star_range, cfg.b_max)
            else:
                star = self._stars.get(self._tics[li])
                if star is None:   # missing TIC values: a random M dwarf
                    lu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))
                    star = (lu(*cfg.fallback_rstar_range), lu(*cfg.fallback_rho_range))
                r_star, rho_used = star
                p, rp_earth = sample_transit_params_for_star(rng, t[lo] + margin, t[hi - 1] - margin, r_star,
                                                             rho_used, cfg.rp_earth_range, cfg.period_range,
                                                             cfg.b_max, cfg.max_rp_rs)
            f, in_transit = inject(t, f, p, exp_time_days=cfg.cadence_days)
            y = 1.0

        rel = detrend(f, round(cfg.detrend_window_days / cfg.cadence_days))[lo:hi]
        x, sigma = normalize(rel)
        mask = in_transit[lo:hi]
        if p is not None:
            n_in = int((mask & np.isfinite(rel)).sum())
            depth = true_depth(t[lo:hi], p, cfg.cadence_days)   # right for grazing transits too
            snr = depth / sigma * np.sqrt(max(n_in, 0))
            t0_pos = (p.t0 - t[lo]) / (t[hi - 1] - t[lo])
            params = np.array([depth, p.duration, t0_pos, p.rp, p.b, rho_used, rp_earth], np.float32)
        return dict(x=x.astype(np.float32), y=np.float32(y), mask=mask.astype(np.float32),
                    params=params, snr=np.float32(snr), time=t[lo:hi], sigma=sigma, transit=p)

    def __getitem__(self, i: int) -> dict:
        d = self.get_numpy(i)
        return dict(x=torch.from_numpy(d["x"])[None], y=torch.tensor(d["y"]),
                    mask=torch.from_numpy(d["mask"]), params=torch.from_numpy(d["params"]),
                    snr=torch.tensor(d["snr"]))
