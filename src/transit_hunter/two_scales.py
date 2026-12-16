# AI-assisted (Claude): a second, coarser look at the same light curve, to catch transits longer than the training ones. 16 Dec 2026.
"""A 14-hour transit at one point per 20 minutes looks to the network like a 7-hour transit at one point per 10 minutes, a length it
knows from training. So the trained network can search for long transits without new training: average the points in pairs and slide the
same 1024-point window (now 14 days) over the result.

Two looks give two chances for a false alarm. For a fair comparison the total number of false-alarm windows stays the same: half of
the budget goes to each look.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .config import PipelineConfig


def coarse_config(cfg: PipelineConfig, k: int = 2) -> PipelineConfig:
    """Everything in points stays the same, everything in time gets k times longer (the detrending window too)."""
    return replace(cfg, cadence_min=cfg.cadence_min * k, detrend_window_days=cfg.detrend_window_days * k,
                   max_gap_points=max(cfg.max_gap_points // k, 1))


def rebin(time: np.ndarray, flux: np.ndarray, k: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Mean of k neighbouring points (of the finite ones; NaN if none is). Points left over at the end are dropped."""
    n = len(flux) // k
    t = np.asarray(time, float)[:n * k].reshape(n, k).mean(1)
    f = np.asarray(flux, float)[:n * k].reshape(n, k)
    ok = np.isfinite(f)
    with np.errstate(invalid="ignore", divide="ignore"):
        return t, np.where(ok.any(1), np.where(ok, f, 0.0).sum(1) / ok.sum(1), np.nan)


def budget_threshold(scores: np.ndarray, budget: float, weights: np.ndarray | None = None) -> float:
    """The smallest threshold that at most `budget` (weighted) of these noise windows lie above."""
    s = np.asarray(scores, float)
    w = np.ones(len(s)) if weights is None else np.asarray(weights, float)
    o = np.argsort(-s, kind="stable")
    above = np.cumsum(w[o])                     # weight at or above each score
    i = int(np.searchsorted(above, budget, side="right"))
    return float(s[o][i]) if i < len(s) else -np.inf


def found(fine_pos, coarse_pos, fine_noise, coarse_noise, budget: float, w_fine=None, w_coarse=None) -> dict[str, np.ndarray]:
    """Which transits are found by the fine look alone, the coarse look alone, and both with half the budget each.
    A transit without a coarse window has coarse_pos = -inf."""
    th = lambda s, b, w: budget_threshold(s, b, w)
    return {"fine": fine_pos > th(fine_noise, budget, w_fine),
            "coarse": coarse_pos > th(coarse_noise, budget, w_coarse),
            "both": (fine_pos > th(fine_noise, budget / 2, w_fine)) | (coarse_pos > th(coarse_noise, budget / 2, w_coarse))}
