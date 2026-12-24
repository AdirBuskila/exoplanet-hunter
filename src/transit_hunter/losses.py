# AI-assisted (Claude): the training loss (window + per-step + physics terms).
"""L = BCE(window) + seg_w * [BCE(per step) + Dice(per step, windows with a transit)] + lambda_phys * L_phys

L_phys, only on windows with an injected transit:
  recon  log of the mean squared difference between the data and the redrawn transit, over the
         region around the true transit (3x its length). log() keeps very deep transits from dominating.
  param  L1 on log Rp/Rs, b, log duration, and the t0 error in units of the true duration (capped at 3).
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .model import render


@dataclass
class LossConfig:
    seg_weight: float = 1.0
    dice_weight: float = 1.0
    lambda_phys: float = 0.5
    use_recon: bool = True
    use_param: bool = True


def soft_dice(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * target).sum(-1)
    return 1 - (2 * inter + eps) / (p.sum(-1) + target.sum(-1) + eps)


def compute_loss(out: dict, batch: dict, lc: LossConfig, cadence_days: float):
    y = batch["y"]
    parts = {"window": F.binary_cross_entropy_with_logits(out["window"].float(), y)}
    pos = y > 0.5
    if out["seg"] is not None and lc.seg_weight > 0:
        seg = out["seg"].float()
        parts["seg_bce"] = F.binary_cross_entropy_with_logits(seg, batch["mask"])
        parts["dice"] = soft_dice(seg[pos], batch["mask"][pos]).mean() if pos.any() else seg.sum() * 0
    if out["phys"] is not None and lc.lambda_phys > 0 and pos.any():
        ph = {k: v[pos] for k, v in out["phys"].items()}
        prm = batch["params"][pos]          # depth, duration, t0_pos, rp, b, rho, rp_earth
        if lc.use_recon:
            x = batch["x"][pos, 0]
            xhat = render(ph, batch["sigma"][pos], x.shape[-1], cadence_days)
            main = batch.get("mask_main", batch["mask"])[pos]     # the redrawn transit is the first one only (24 Dec)
            region = F.max_pool1d(main.unsqueeze(1), kernel_size=129, stride=1, padding=64).squeeze(1)
            region = torch.maximum(region, main)
            valid = batch["x"][pos, 1]
            w = region * valid
            mse = ((x - xhat) ** 2 * w).sum(-1) / w.sum(-1).clamp_min(1)
            parts["recon"] = torch.log(mse + 0.1).mean()
        if lc.use_param:
            dur = prm[:, 1].clamp_min(1e-3)
            parts["param"] = ((ph["rp"].log() - prm[:, 3].clamp_min(1e-4).log()).abs()
                              + (ph["b"] - prm[:, 4]).abs()
                              + (ph["dur"].log() - dur.log()).abs()
                              + ((ph["t0"] - prm[:, 2]).abs() * (x_span(batch, cadence_days) / dur)).clamp(max=3)
                              ).mean()
    total = parts["window"]
    if "seg_bce" in parts:
        total = total + lc.seg_weight * (parts["seg_bce"] + lc.dice_weight * parts["dice"])
    phys = sum(parts[k] for k in ("recon", "param") if k in parts)
    if torch.is_tensor(phys):
        total = total + lc.lambda_phys * phys
    return total, {k: float(v.detach()) for k, v in parts.items()}


def x_span(batch, cadence_days):
    """Window length in days (first to last point)."""
    return (batch["x"].shape[-1] - 1) * cadence_days
