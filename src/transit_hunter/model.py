# AI-assisted (Claude): the networks. Design: docs/superpowers/specs/2026-11-29-model-architecture-design.md
"""TransitUNet (our model) and AstroNetCNN (baseline).

TransitUNet, for a window of 2 channels x 1024 points (flux in noise sigmas, valid-point mask):
    encoder   stem + 4 residual conv stages, each halving the length: 1024 -> 512 -> 256 -> 128 -> 64
    middle    transformer over the 64 tokens (each about 2.7 h of data): sees the whole 7 days at once
    decoder   4 upsampling stages with skip connections back to 1024 points (U-Net)
    heads     (a) seg: transit logit per time step
              (b) window: "this window holds a transit" logit, from the seg logits + pooled tokens
              (c) physics: Rp/Rs, b, duration, t0 -> a differentiable transit model redraws the dip
Every forward returns a dict: seg [B, T] (None for the baseline), window [B], phys dict of [B] tensors.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .torch_transit import transit_flux

# Physics-head output ranges (cover the injection ranges with some room)
RP_MIN, RP_MAX = 0.003, 0.35          # Rp/Rs
DUR_MIN, DUR_MAX = 0.5 / 24, 30 / 24  # T14 in days
DT0_MAX = 0.02                        # max correction to the soft-argmax t0, as a fraction of the window
Q_MIN, Q_MAX = 0.03, 1000.0           # depth / noise of one point, with depth_in_noise (M dwarfs ~0.05-100, bright stars more)
U1, U2 = 0.4, 0.25                    # fixed limb darkening (middle of the injection ranges)


@dataclass
class ModelConfig:
    widths: tuple = (32, 48, 64, 96, 128)   # channels at lengths 1024, 512, 256, 128, 64
    kernel: int = 7
    n_layers: int = 4                      # transformer layers
    n_heads: int = 4
    dropout: float = 0.1
    topk: int = 16                         # top-k mean of the seg logits feeds the window head
    physics: bool = True                   # build the physics head
    detach_locator: bool = False           # stop physics gradients flowing into the seg logits
    # AI-assisted (Claude), 2 Dec: stop physics gradients reaching ANY shared layer (seg logits, decoder
    # features, tokens); the physics loss then trains only phys_head, so detection is untouched by it.
    detach_trunk: bool = False
    # AI-assisted (Claude), 17 Dec: the input is the light curve DIVIDED BY THE NOISE, so the network cannot know the true depth, and the
    # physics head can only guess Rp/Rs (results/physics_head_2026-12-17.md). True: the head names the depth in units of the noise
    # (which it can see) and Rp/Rs follows from the star's noise level `sigma`, given to forward().
    depth_in_noise: bool = False


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, k=7, dropout=0.0):
        super().__init__()
        self.c1 = nn.Conv1d(c_in, c_out, k, padding=k // 2, bias=False)
        self.n1 = nn.BatchNorm1d(c_out)
        self.c2 = nn.Conv1d(c_out, c_out, k, padding=k // 2, bias=False)
        self.n2 = nn.BatchNorm1d(c_out)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = F.gelu(self.n1(self.c1(x)))
        h = self.n2(self.c2(self.drop(h)))
        return F.gelu(h + self.skip(x))


class TransitUNet(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None, in_ch: int = 2, length: int = 1024):
        super().__init__()
        self.cfg = cfg = cfg or ModelConfig()
        w, k = cfg.widths, cfg.kernel
        self.stem = nn.Sequential(nn.Conv1d(in_ch, w[0], k, padding=k // 2), nn.GELU(), ResBlock(w[0], w[0], k))
        self.down = nn.ModuleList([
            nn.Sequential(nn.Conv1d(w[i], w[i + 1], 4, stride=2, padding=1), ResBlock(w[i + 1], w[i + 1], k, cfg.dropout))
            for i in range(len(w) - 1)])
        d = w[-1]
        n_tok = length // 2 ** (len(w) - 1)
        self.pos = nn.Parameter(torch.zeros(1, n_tok, d))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, 2 * d, cfg.dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        # AI-assisted (Claude), 15 Dec: n_layers = 0 = no transformer (plain U-Net), for the ablation
        self.transformer = (nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
                            if cfg.n_layers > 0 else nn.Identity())
        self.tok_norm = nn.LayerNorm(d)
        self.up = nn.ModuleList([nn.Conv1d(w[i + 1], w[i], 3, padding=1) for i in reversed(range(len(w) - 1))])
        self.up_block = nn.ModuleList([ResBlock(2 * w[i], w[i], k) for i in reversed(range(len(w) - 1))])
        self.seg_head = nn.Conv1d(w[0], 1, 1)
        self.win_head = nn.Sequential(nn.Linear(2 + 2 * d, 64), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(64, 1))
        if cfg.physics:
            self.phys_head = nn.Sequential(nn.Linear(w[0] + d, 128), nn.GELU(), nn.Linear(128, 4))

    def forward(self, x, sigma=None):
        """sigma [B]: noise of one point in relative flux; only the physics head with depth_in_noise needs it (without it: rp = NaN)."""
        h = self.stem(x)
        skips = [h]
        for blk in self.down:
            h = blk(h)
            skips.append(h)
        tok = self.tok_norm(self.transformer(h.transpose(1, 2) + self.pos))   # [B, 64, d]
        h = tok.transpose(1, 2)
        for conv, blk, skip in zip(self.up, self.up_block, reversed(skips[:-1])):
            h = conv(F.interpolate(h, size=skip.shape[-1], mode="linear", align_corners=False))
            h = blk(torch.cat([h, skip], 1))
        seg = self.seg_head(h).squeeze(1)                                      # [B, T]

        top = seg.topk(min(self.cfg.topk, seg.shape[-1]), dim=-1).values
        feats = torch.cat([top[:, :1], top.mean(-1, keepdim=True), tok.mean(1), tok.amax(1)], -1)
        out = dict(seg=seg, window=self.win_head(feats).squeeze(-1), phys=None)

        if self.cfg.physics:
            if self.cfg.detach_trunk:
                seg, h, tok = seg.detach(), h.detach(), tok.detach()   # out["seg"] above keeps its gradients
            logits = seg.detach() if self.cfg.detach_locator else seg
            wts = torch.softmax(logits.float(), -1)                            # where the dip is
            T = seg.shape[-1]
            u = (torch.arange(T, device=seg.device, dtype=torch.float32) + 0.5) / T
            t0_soft = (wts * u).sum(-1)
            f_dec = torch.einsum("bt,bct->bc", wts.to(h.dtype), h)
            w_tok = F.adaptive_avg_pool1d(wts.unsqueeze(1), tok.shape[1]).squeeze(1)
            f_tok = torch.einsum("bn,bnc->bc", (w_tok / w_tok.sum(-1, keepdim=True)).to(tok.dtype), tok)
            raw = self.phys_head(torch.cat([f_dec, f_tok], -1)).float()
            out["phys"] = dict(
                rp=self._rp(raw[:, 0], sigma),
                b=torch.sigmoid(raw[:, 1]),
                dur=DUR_MIN * (DUR_MAX / DUR_MIN) ** torch.sigmoid(raw[:, 2]),
                t0=(t0_soft + DT0_MAX * torch.tanh(raw[:, 3])).clamp(0, 1))
        return out

    def _rp(self, raw, sigma):
        if not self.cfg.depth_in_noise:
            return RP_MIN * (RP_MAX / RP_MIN) ** torch.sigmoid(raw)
        if sigma is None:
            return torch.full_like(raw, float("nan"))
        return rp_from_noise_units(raw, sigma)


def rp_from_noise_units(raw: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """AI-assisted (Claude), 17 Dec: raw output -> depth in units of the noise -> Rp/Rs = sqrt(depth). Limb darkening and grazing paths
    change the relation a little; the head learns that from b and the shape."""
    q = Q_MIN * (Q_MAX / Q_MIN) ** torch.sigmoid(raw)
    return torch.sqrt(q * sigma.float()).clamp(1e-3, 0.5)


def render(phys: dict, sigma: torch.Tensor, length: int, cadence_days: float, n_sub: int = 3,
           n_rings: int = 24) -> torch.Tensor:
    """Redraw the transit predicted by the physics head, in the model's input units (noise sigmas).
    t0 is a fraction of the window, as in the dataset's params[2] (first to last point)."""
    span = (length - 1) * cadence_days
    t = torch.arange(length, device=sigma.device, dtype=torch.float32) * cadence_days
    with torch.autocast(device_type=sigma.device.type, enabled=False):
        flux = transit_flux(t, phys["t0"].float() * span, phys["dur"].float(), phys["rp"].float(),
                            phys["b"].float(), U1, U2, exp_time=cadence_days, n_sub=n_sub, n_rings=n_rings)
    return (flux - 1.0) / sigma.float().unsqueeze(-1)


class AstroNetCNN(nn.Module):
    """Baseline: AstroNet-style 1D CNN (Shallue & Vanderburg 2018, AJ 155, 94) on the raw window.
    Five blocks of 2 convs (kernel 5) + max-pool, widths 16-256, then 4 dense layers of 512 (as in the
    paper's local-view column). Window logit only; no localisation, no physics.

    AI-assisted (Claude), 16 Dec: two OFF-by-default switches against a slow or failed start of the training. With
    PyTorch's standard starting weights the difference between two windows shrinks ~5-10x per block, to ~1e-5 at
    the output, so the network starts as a constant (loss 0.693 = coin toss) and leaves that state only by luck.
    init="he": He starting weights (He et al. 2015), which keep the size of the signal through ReLU layers.
    norm=True: batch normalization after every convolution, which rescales the signal at every layer."""

    def __init__(self, in_ch: int = 2, length: int = 1024, widths=(16, 32, 64, 128, 256), dense: int = 512,
                 dropout: float = 0.2, init: str = "default", norm: bool = False):
        super().__init__()
        if init not in ("default", "he"):
            raise ValueError(f"unknown init {init!r}")

        def conv(a, b):
            return [nn.Conv1d(a, b, 5, padding=2), *([nn.BatchNorm1d(b)] if norm else []), nn.ReLU()]

        layers, c = [], in_ch
        for wd in widths:
            layers += [*conv(c, wd), *conv(wd, wd), nn.MaxPool1d(5, stride=2, padding=2)]
            c = wd
        self.conv = nn.Sequential(*layers)
        n = c * math.ceil(length / 2 ** len(widths))
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(n, dense), nn.ReLU(), nn.Dropout(dropout),
                                nn.Linear(dense, dense), nn.ReLU(), nn.Dropout(dropout),
                                nn.Linear(dense, dense), nn.ReLU(), nn.Linear(dense, 1))
        if init == "he":
            hidden = [m for m in self.modules() if isinstance(m, (nn.Conv1d, nn.Linear))][:-1]   # not the output layer
            for m in hidden:
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x, sigma=None):      # sigma: same call as TransitUNet, not used
        return dict(seg=None, window=self.fc(self.conv(x)).squeeze(-1), phys=None)


def build_model(name: str, **kw) -> nn.Module:
    if name == "unet":
        return TransitUNet(ModelConfig(**kw))
    if name == "astronet":
        return AstroNetCNN(**kw)
    raise ValueError(f"unknown model {name!r}")


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
