# AI-assisted (Claude): a differentiable single-transit model in PyTorch (the physics decoder's renderer).
"""Draw a transit light curve from physical parameters, differentiably and batched on the GPU.

How it works:
- The star's disk (radius 1) is cut into N thin rings. With quadratic limb darkening, a ring at radius r
  has brightness I(r) = 1 - u1 (1 - mu) - u2 (1 - mu)^2, where mu = sqrt(1 - r^2).
- The planet is a disk of radius rp (in star radii) whose centre is at distance z from the star's centre.
  The light it blocks is the sum over rings of I(ring) x (area of the planet's disk inside that ring).
  The area of overlap of two circles has a closed form, so the whole thing has gradients.
- For a single transit of a long-period planet the path across the star is almost a straight line:
  z(t) = sqrt(b^2 + (v (t - t0))^2), where the speed v is set by the total duration T14:
  the planet travels 2 sqrt((1 + rp)^2 - b^2) star radii in T14.
- An exposure of length exp_time is averaged over n_sub sub-samples (like batman's supersampling).

All parameters are tensors of shape [B]; time is [T] or [B, T] in days. Output: relative flux [B, T]
(1 outside transit).
"""
import math

import torch


def circle_overlap(R: torch.Tensor, p: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Area of the overlap of a circle of radius R (at the origin) and one of radius p at distance z.
    Broadcasts. Gradients are finite everywhere (the unsafe branches are fed clamped inputs)."""
    eps = 1e-9
    R, p, z = torch.broadcast_tensors(R, p, z)
    full = torch.pi * torch.minimum(R, p) ** 2
    none = z >= R + p
    inside = z <= (R - p).abs()
    partial = ~(none | inside)
    zs = torch.where(partial, z, torch.ones_like(z)).clamp_min(eps)
    Rs = torch.where(partial, R, torch.ones_like(R)).clamp_min(eps)
    ps = torch.where(partial, p, torch.ones_like(p)).clamp_min(eps)
    c1 = ((zs ** 2 + Rs ** 2 - ps ** 2) / (2 * zs * Rs)).clamp(-1 + 1e-7, 1 - 1e-7)
    c2 = ((zs ** 2 + ps ** 2 - Rs ** 2) / (2 * zs * ps)).clamp(-1 + 1e-7, 1 - 1e-7)
    k = ((-zs + Rs + ps) * (zs + Rs - ps) * (zs - Rs + ps) * (zs + Rs + ps)).clamp_min(eps)
    lens = Rs ** 2 * torch.acos(c1) + ps ** 2 * torch.acos(c2) - 0.5 * torch.sqrt(k)
    out = torch.where(partial, lens, torch.where(inside, full, torch.zeros_like(full)))
    return out


def _ring_edges(n_rings: int, device, dtype) -> torch.Tensor:
    """Ring edges from 0 to 1, denser near the limb where the brightness changes fastest."""
    s = torch.linspace(0, 1, n_rings + 1, device=device, dtype=dtype)
    return torch.sin(s * torch.pi / 2)


def transit_flux(t: torch.Tensor, t0: torch.Tensor, duration: torch.Tensor, rp: torch.Tensor, b: torch.Tensor,
                 u1: float | torch.Tensor = 0.4, u2: float | torch.Tensor = 0.25, exp_time: float = 0.0,
                 n_sub: int = 5, n_rings: int = 48) -> torch.Tensor:
    """Relative flux of a single transit. t: [T] or [B, T] days; t0, duration (T14, days), rp (Rp/Rs),
    b (impact parameter): [B]. Returns [B, T]."""
    B = rp.shape[0]
    dtype, device = rp.dtype, rp.device
    if t.dim() == 1:
        t = t.unsqueeze(0).expand(B, -1)
    if exp_time and n_sub > 1:
        offs = torch.linspace(-0.5, 0.5, n_sub, device=device, dtype=dtype)   # same spacing as batman
        t = t.unsqueeze(-1) + exp_time * offs                     # [B, T, S]
    else:
        t = t.unsqueeze(-1)                                       # [B, T, 1]
    col = lambda v: (v if torch.is_tensor(v) else torch.tensor(v, device=device, dtype=dtype)).reshape(-1, 1, 1)
    t0, dur, rp_, b_ = col(t0), col(duration), col(rp), col(b)
    half_chord = torch.sqrt(((1 + rp_) ** 2 - b_ ** 2).clamp_min(1e-6))
    v = 2 * half_chord / dur.clamp_min(1e-4)
    z = torch.sqrt(b_ ** 2 + (v * (t - t0)) ** 2 + 1e-12)        # [B, T, S]

    edges = _ring_edges(n_rings, device, dtype)                   # [N+1]
    r_mid = 0.5 * (edges[1:] + edges[:-1])
    mu = torch.sqrt((1 - r_mid ** 2).clamp_min(0))
    uu1, uu2 = col(u1).reshape(-1, 1), col(u2).reshape(-1, 1)     # [B or 1, 1]
    I = 1 - uu1 * (1 - mu) - uu2 * (1 - mu) ** 2                  # [B, N]
    ring_area = torch.pi * (edges[1:] ** 2 - edges[:-1] ** 2)     # [N]
    total = (I * ring_area).sum(-1)                               # [B]

    # overlap of the planet with each disk of radius edges[k]; ring k gets the difference
    A = circle_overlap(edges.view(1, 1, 1, -1), rp_.unsqueeze(-1), z.unsqueeze(-1))   # [B, T, S, N+1]
    ring_overlap = A[..., 1:] - A[..., :-1]                        # [B, T, S, N]
    blocked = (ring_overlap * I.view(I.shape[0], 1, 1, -1)).sum(-1)  # [B, T, S]
    flux = 1 - blocked / total.view(-1, 1, 1)
    return flux.mean(-1)
