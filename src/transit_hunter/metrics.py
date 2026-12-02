# AI-assisted (Claude): evaluation metrics and temperature scaling.
"""Metrics for window scores, per-step masks and physics parameters, plus calibration.

"Findable" = injected transits with SNR >= 7 (no published method recovers much below that; see the
29 Nov design). Metrics are reported for all injections and for the findable ones (against all empty
windows in both cases).
"""
import numpy as np
import torch

from .baseline import completeness_by_snr, recall_at_fpr, roc_auc

FINDABLE_SNR = 7.0


def ece(probs, labels, n_bins: int = 15) -> float:
    """Expected calibration error: average |confidence - accuracy| over equal-width probability bins."""
    probs, labels = np.asarray(probs, float), np.asarray(labels, float)
    bins = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    err = 0.0
    for k in range(n_bins):
        sel = bins == k
        if sel.any():
            err += sel.mean() * abs(probs[sel].mean() - labels[sel].mean())
    return float(err)


def fit_temperature(logits, labels, iters: int = 200) -> float:
    """One number T that makes sigmoid(logit / T) honest probabilities (Guo et al. 2017), fit by NLL."""
    z = torch.tensor(np.asarray(logits, np.float64))
    y = torch.tensor(np.asarray(labels, np.float64))
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=iters)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z / log_t.exp(), y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(log_t.detach().exp().item())


def dice_score(seg_prob, mask, thr: float = 0.5) -> np.ndarray:
    """Hard Dice per window (1 = the predicted in-transit points match the true ones exactly)."""
    pred = seg_prob > thr
    m = mask > 0.5
    inter = (pred & m).sum(-1)
    return 2 * inter / np.maximum(pred.sum(-1) + m.sum(-1), 1)


def window_metrics(scores, labels, snr, prefix: str = "") -> dict:
    scores, labels, snr = np.asarray(scores, float), np.asarray(labels) > 0.5, np.asarray(snr, float)
    find = ~labels | (snr >= FINDABLE_SNR)
    return {
        f"{prefix}roc_auc": roc_auc(scores, labels),
        f"{prefix}recall_at_1pct_fpr": recall_at_fpr(scores, labels, 0.01),
        f"{prefix}roc_auc_findable": roc_auc(scores[find], labels[find]),
        f"{prefix}recall_at_1pct_fpr_findable": recall_at_fpr(scores[find], labels[find], 0.01),
        f"{prefix}completeness_by_snr": completeness_by_snr(scores, labels, snr, 0.01),
    }


def param_errors(pred: dict, params: np.ndarray, snr: np.ndarray, span_days: float) -> dict:
    """Median errors of the physics head on findable injected transits."""
    sel = snr >= FINDABLE_SNR
    if not sel.any():
        return {}
    p = {k: np.asarray(v)[sel] for k, v in pred.items()}
    t = params[sel]
    return dict(
        n=int(sel.sum()),
        rp_rel_err_median=float(np.median(np.abs(p["rp"] / np.maximum(t[:, 3], 1e-4) - 1))),
        b_abs_err_median=float(np.median(np.abs(p["b"] - t[:, 4]))),
        dur_rel_err_median=float(np.median(np.abs(p["dur"] / np.maximum(t[:, 1], 1e-4) - 1))),
        t0_abs_err_hours_median=float(np.median(np.abs(p["t0"] - t[:, 2]) * span_days * 24)),
    )
