# AI-assisted (Claude): are the detector's probabilities honest, and what are they worth in the real search? 16 Dec 2026.
"""A network's output p is "calibrated" if, of all windows with p = 0.8, 80% really contain a transit. Two warnings:
(1) the measured calibration error (ECE) is above zero even for a perfect model, because every bin holds only some windows;
    `ece_if_perfect` says how large it would be by luck alone;
(2) p is only honest for the mix it was trained on. Half of our training and test windows have a transit; in the real search
    it is far fewer than one in a hundred. `shift_prior` and `precision` turn the numbers into those of a rarer world.
"""
from __future__ import annotations

import numpy as np

from .metrics import ece


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(np.asarray(x, float), -60, 60)))


def ensemble_prob(logits, temperatures) -> np.ndarray:
    """Mean of the members' calibrated probabilities. logits: [models, windows]."""
    return sigmoid(np.asarray(logits, float) / np.asarray(temperatures, float)[:, None]).mean(0)


def reliability_table(p, y, n_bins: int = 10) -> list[dict]:
    """Per equal-width probability bin: number of windows, mean predicted probability, observed share with a transit."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return [dict(lo=k / n_bins, hi=(k + 1) / n_bins, n=int((b == k).sum()), predicted=float(p[b == k].mean()),
                 observed=float(y[b == k].mean())) for k in range(n_bins) if (b == k).any()]


def ece_if_perfect(p, n_sim: int = 500, seed: int = 0) -> tuple[float, float]:
    """(mean, 95th percentile) of the ECE if every probability p were exactly right (labels drawn from p)."""
    rng, p = np.random.default_rng(seed), np.asarray(p, float)
    sims = [ece(p, rng.random(p.size) < p) for _ in range(n_sim)]
    return float(np.mean(sims)), float(np.percentile(sims, 95))


def shift_prior(p, prior_new: float, prior_old: float = 0.5):
    """The same evidence in a world where transits are rarer (Bayes: the odds are multiplied by the ratio of the prior odds).
    Assumes that the transits themselves look the same in both worlds."""
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    odds = p / (1 - p) * (prior_new / (1 - prior_new)) / (prior_old / (1 - prior_old))
    return odds / (1 + odds)


def precision(tpr: float, fpr: float, prior: float) -> float:
    """Share of the alarms that are real, if a share `prior` of the windows has a transit."""
    hits, false = prior * tpr, (1 - prior) * fpr
    return hits / (hits + false) if hits + false > 0 else float("nan")
