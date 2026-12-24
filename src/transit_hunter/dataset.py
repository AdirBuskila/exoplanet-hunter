# AI-assisted (Claude): window indexing and the PyTorch injection dataset.
"""Training data = real TESS noise + synthetic transits.

Each example is a fixed-length window cut from a real light curve. With probability p_inject a
synthetic transit is injected, so the label and the true parameters are known exactly.
Windows that overlap a transit of a catalogued TOI are never used.
"""
from dataclasses import replace
from pathlib import Path
import re

import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import point_noise, random_flares, random_spots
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


# AI-assisted (Claude), 5 Dec: cross-fitting for the whole-sector search
# (docs/superpowers/specs/2026-12-05-sector-search-design.md). The clean stars are cut into 5 folds; the
# models for fold k train on the other folds, so every clean star is later searched by models that never saw it.
FOLD_CSV_NAME = "crossfit_folds.csv"


def crossfit_folds(tics, n_folds: int = 5, seed: int = 2026) -> dict[int, int]:
    """Assign every star (TIC) to one of n_folds folds at random (fixed seed). Fold sizes differ by <= 1."""
    tics = np.array(sorted({int(t) for t in tics}))
    np.random.default_rng(seed).shuffle(tics)
    return {int(t): k for k, part in enumerate(np.array_split(tics, n_folds)) for t in part}


def crossfit_splits(paths, folds: dict[int, int], fold: int, val_frac: float = 0.15, seed: int = 42):
    """train/val/test for the model of fold `fold`: test = that fold's stars; val = val_frac of the other
    folds' stars (by star, fixed seed); train = the rest. Every path's star must be in the fold table."""
    unknown = sorted({tic_of(p) for p in paths} - set(folds))
    if unknown:
        raise ValueError(f"{len(unknown)} stars are not in the fold table (e.g. TIC {unknown[0]})")
    others = np.array(sorted({tic_of(p) for p in paths if folds[tic_of(p)] != fold}))
    np.random.default_rng(seed).shuffle(others)
    val = set(others[:int(round(len(others) * val_frac))].tolist())
    out = {"train": [], "val": [], "test": []}
    for p in paths:
        t = tic_of(p)
        out["test" if folds[t] == fold else "val" if t in val else "train"].append(p)
    return out


def write_folds(folds: dict[int, int], path: Path) -> None:
    import pandas as pd
    pd.DataFrame(sorted(folds.items()), columns=["tic", "fold"]).to_csv(path, index=False)


def file_sha256(path: Path) -> str:
    """sha256 of a file's bytes. Training records the fold table's hash; the search refuses another table."""
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_folds(path: Path) -> dict[int, int]:
    import pandas as pd
    df = pd.read_csv(path)
    return {int(t): int(f) for t, f in zip(df["tic"], df["fold"])}


def load_binned(path: Path, cfg: PipelineConfig):
    """Load one .npz, clean it, bin to the working cadence and fill short gaps. Returns (time, flux)."""
    d = load_npz(path)
    time, flux = clean(d["time"], d["flux"], clip_sigma=cfg.clip_sigma)
    time, flux = bin_to_grid(time, flux, cfg.cadence_days)
    return time, fill_small_gaps(flux, cfg.max_gap_points)


class InjectionDataset(Dataset):
    """Windows of real light curves with on-the-fly transit injection.

    Each item is a dict:
        x       float32 [2, window]  channel 0: detrended flux in units of the noise sigma (missing -> 0);
                                     channel 1: 1 where the point is real, 0 where it is missing
        y       float32 scalar       1 if a transit was injected
        mask    float32 [window]     1 on in-transit points (of both transits, if a second one was planted)
        mask_main float32 [window]   the same for the first transit only: the one the physics head describes
        params  float32 [7]          depth, duration (days), t0 position in [0,1], Rp/Rs, impact parameter b,
                                     star density (solar), planet radius (R_earth); zeros if y=0.
                                     The last two are 0 without a star table.
        snr     float32 scalar       expected transit signal-to-noise (0 if y=0)
        sigma   float32 scalar       the noise sigma used to normalize (relative flux units)
        flare   float32 scalar       1 if synthetic flares were added (augment=True only)

    augment=True (training): synthetic flares and spots as negatives, time reversal, and the SNR floor
    `snr_floor` (curriculum; injected transits below it are scaled up). get_numpy() keeps x 1-D.
    deterministic=True gives the same injection for the same index every time (validation/test).
    star_table (columns tic, radius, mass): if given, transits are sized to each star (TIC radius and
    density). Stars with missing values use cfg.fallback_* M-dwarf ranges; their number is n_fallback_stars.
    """

    def __init__(self, paths, cfg: PipelineConfig | None = None, toi_table=None, deterministic: bool = False,
                 seed: int = 0, p_inject: float | None = None, star_table=None, augment: bool = False,
                 invert_all: bool = False):
        self.cfg = cfg or PipelineConfig()
        self.augment = augment          # synthetic flares/spots + time reversal (training only)
        self.invert_all = invert_all    # AI-assisted (Claude), 13 Dec: every window flipped upside down (eval only)
        self.snr_floor = 0.0            # SNR curriculum: set by the training loop each epoch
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
        # Reading is limited by disk latency (Kaggle's input disk took up to 65 min cold for 14k files,
        # 29 Nov 2026), so read with threads; map() keeps the file order.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(16) as pool:
            loaded = list(pool.map(lambda pth: load_binned(pth, cfg), self.paths))
        for li, (path, (time, flux)) in enumerate(zip(self.paths, loaded)):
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

    def _render(self, t, f0, p, spots, flares, lo, hi, second=None):
        """f0 x transit(s) x spots + flares -> clip flare peaks like clean() -> detrend -> normalize.
        Returns rel, x, sigma, mask of the first transit, mask of the second (all False without one)."""
        cfg = self.cfg
        f, in_transit = (inject(t, f0, p, exp_time_days=cfg.cadence_days) if p is not None
                         else (f0.copy(), np.zeros(f0.size, bool)))
        in_second = np.zeros(f0.size, bool)
        if second is not None:   # AI-assisted (Claude), 24 Dec
            f, in_second = inject(t, f, second, exp_time_days=cfg.cadence_days)
        if spots is not None:
            f = f * spots
        if flares is not None:
            f = f + flares
            # clean() dropped 2-min points > clip_sigma above the median; on 10-min bins that is about
            # clip_sigma * sqrt(5) bin sigmas. Do the same to synthetic flares, then fill short gaps.
            noise = point_noise(f0)
            clip = (flares > 0) & (f > np.nanmedian(f0) + cfg.clip_sigma * np.sqrt(5) * noise)
            f[clip] = np.nan
            f = fill_small_gaps(f, cfg.max_gap_points)
        rel = detrend(f, round(cfg.detrend_window_days / cfg.cadence_days))[lo:hi]
        x, sigma = normalize(rel)
        return rel, x, sigma, in_transit[lo:hi], in_second[lo:hi]

    # AI-assisted (Claude), 24 Dec: a second transit in the same window (training only, cfg.p_second_transit)
    def _draw_second(self, rng, p, t_min: float, t_max: float):
        """(depth ratio, period, mid-time) of a second transit of the same star, never closer than second_min_gap_d."""
        cfg = self.cfg
        same = rng.random() < 0.5
        ratio = 1.0 if same else float(rng.uniform(*cfg.second_depth_range))
        period = p.period if same else float(np.exp(rng.uniform(*np.log(cfg.period_range))))
        before = max(p.t0 - cfg.second_min_gap_d - t_min, 0.0)      # allowed time left and right of the first one
        after = max(t_max - p.t0 - cfg.second_min_gap_d, 0.0)
        if before + after <= 0:
            return None
        u = rng.uniform(0, before + after)
        return ratio, period, (t_min + u if u < before else p.t0 + cfg.second_min_gap_d + u - before)

    @staticmethod
    def _second_of(p, second):
        """The second transit, sized from the first (so the SNR curriculum scales both)."""
        if p is None or second is None:
            return None
        ratio, period, t0 = second
        return replace(p, t0=t0, rp=p.rp * np.sqrt(ratio), period=period, a_rs=p.a_rs * (period / p.period) ** (2 / 3))

    def get_numpy(self, i: int) -> dict:
        cfg = self.cfg
        li, start = self.index[i]
        time, flux = self._lcs[li]
        t = time[start:start + cfg.context]
        f = flux[start:start + cfg.context].copy()
        rng = np.random.default_rng([self.seed, 0 if self.deterministic else self.epoch, i])

        lo, hi = cfg.pad, cfg.pad + cfg.window
        y, params, snr, p, second = 0.0, np.zeros(7, np.float32), 0.0, None, None
        rho_used, rp_earth = 0.0, 0.0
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
                # AI-assisted (Claude), 16 Dec: longer transits (the draw happens only when switched on)
                if self.augment and cfg.p_wide_rho > 0 and rng.random() < cfg.p_wide_rho:
                    rho_used = float(np.exp(rng.uniform(*np.log(cfg.wide_rho_range))))
                p, rp_earth = sample_transit_params_for_star(rng, t[lo] + margin, t[hi - 1] - margin, r_star,
                                                             rho_used, cfg.rp_earth_range, cfg.period_range,
                                                             cfg.b_max, cfg.max_rp_rs)
            y = 1.0
            if self.augment and cfg.p_second_transit > 0 and rng.random() < cfg.p_second_transit:
                second = self._draw_second(rng, p, t[lo] + margin, t[hi - 1] - margin)

        # Labelled negatives (training only): drawn after the transit so the transit draw is unchanged
        spots = flares = None
        if self.augment:
            noise = point_noise(f)
            if np.isfinite(noise) and noise > 0:
                if rng.random() < cfg.p_spot:
                    spots = random_spots(rng, t, noise)
                if rng.random() < cfg.p_flare:
                    flares = random_flares(rng, t, noise)
        # AI-assisted (Claude), 13 Dec: flipped light curves as labelled negatives (training) or as the eval set
        # of the false-alarm test (invert_all). Flipped around the context's median, like search.invert does for
        # a whole light curve. The draw happens only when p_neg_invert > 0, so older configs see the same windows.
        if p is None and (self.invert_all or (self.augment and cfg.p_neg_invert > 0
                                              and rng.random() < cfg.p_neg_invert)):
            f = 2.0 * np.nanmedian(f) - f

        def measure(p):
            rel, x, sigma, mask, mask2 = self._render(t, f, p, spots, flares, lo, hi, self._second_of(p, second))
            snr = 0.0
            if p is not None:
                n_in = int((mask & np.isfinite(rel)).sum())
                depth = true_depth(t[lo:hi], p, cfg.cadence_days)   # right for grazing transits too
                snr = depth / sigma * np.sqrt(max(n_in, 0))
            return rel, x, sigma, mask, mask2, snr

        rel, x, sigma, mask, mask2, snr = measure(p)
        # SNR curriculum: a transit below the current floor is made bigger (depth ~ rp^2, so rp x sqrt(ratio))
        if p is not None and self.snr_floor > 0 and 0 < snr < self.snr_floor:
            k = min(np.sqrt(self.snr_floor / snr) * 1.05, cfg.max_rp_rs / p.rp)
            if k > 1:
                p = replace(p, rp=p.rp * k)
                rp_earth *= k
                rel, x, sigma, mask, mask2, snr = measure(p)
        valid = np.isfinite(rel)
        if p is not None:
            depth = true_depth(t[lo:hi], p, cfg.cadence_days)
            t0_pos = (p.t0 - t[lo]) / (t[hi - 1] - t[lo])
            params = np.array([depth, p.duration, t0_pos, p.rp, p.b, rho_used, rp_earth], np.float32)
        if self.augment and flares is None and rng.random() < cfg.p_flip:   # a reversed flare is unphysical
            x, mask, mask2, valid = x[::-1].copy(), mask[::-1].copy(), mask2[::-1].copy(), valid[::-1].copy()
            params[2] = 1.0 - params[2] if p is not None else 0.0
        return dict(x=x.astype(np.float32), valid=valid.astype(np.float32), y=np.float32(y),
                    mask=(mask | mask2).astype(np.float32), mask_main=mask.astype(np.float32), params=params, snr=np.float32(snr), time=t[lo:hi],
                    sigma=sigma, transit=p, flare=flares is not None, spots=spots is not None)

    def __getitem__(self, i: int) -> dict:
        d = self.get_numpy(i)
        return dict(x=torch.from_numpy(np.stack([d["x"], d["valid"]])), y=torch.tensor(d["y"]),
                    mask=torch.from_numpy(d["mask"]), mask_main=torch.from_numpy(d["mask_main"]), params=torch.from_numpy(d["params"]),
                    snr=torch.tensor(d["snr"]), sigma=torch.tensor(np.float32(d["sigma"])),
                    flare=torch.tensor(float(d["flare"])))
