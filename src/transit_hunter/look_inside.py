# AI-assisted (Claude): follow one window through TransitUNet, step by step, for explaining the network. 17 Dec 2026.
"""Shapes after every stage, the attention weights of the transformer, and how much of the attention looks far away from the dip.
Nothing here is used for training or searching."""
import numpy as np
import torch

from .model import TransitUNet, n_params, render

BLUE, INK, SOFT, GREY = "#2a78d6", "#0b0b0b", "#52514e", "#b9b8b2"


@torch.no_grad()
def stages(model: TransitUNet, x: torch.Tensor) -> list[tuple[str, tuple, int]]:
    """(stage, output shape without the batch, trainable parameters) in the order the data passes them."""
    parts = [("encoder start", model.stem)]
    parts += [(f"encoder step {i + 1}", m) for i, m in enumerate(model.down)]
    parts += [("transformer", model.transformer)]
    parts += [(f"decoder step {i + 1}", m) for i, m in enumerate(model.up_block)]
    parts += [("output: transit at each point", model.seg_head), ("output: transit in the window", model.win_head)]
    if model.cfg.physics:
        parts += [("output: physics head", model.phys_head)]
    shapes, hooks = {}, []
    for name, m in parts:
        hooks.append(m.register_forward_hook(lambda _m, _i, out, name=name: shapes.__setitem__(name, tuple(out.shape[1:]))))
    was = model.training
    try:
        model.eval()(x)
    finally:
        for h in hooks:
            h.remove()
        model.train(was)
    # a decoder step also owns its small convolution after the upsampling
    extra = {f"decoder step {i + 1}": n_params(m) for i, m in enumerate(model.up)}
    return [(name, shapes[name], n_params(m) + extra.get(name, 0)) for name, m in parts]


@torch.no_grad()
def encoder_maps(model: TransitUNet, x: torch.Tensor) -> list[torch.Tensor]:
    """The encoder's output at every length, [B, channels, length]."""
    h = model.stem(x)
    out = [h]
    for blk in model.down:
        h = blk(h)
        out.append(h)
    return out


@torch.no_grad()
def attention(model: TransitUNet, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(weights [B, layers, tokens, tokens], tokens after the last layer). Row i = where token i looks; a row sums to 1. Mean over
    the heads. The network must be in eval mode. Same steps as nn.TransformerEncoderLayer with norm_first=True."""
    if model.training or model.cfg.n_layers == 0:
        raise ValueError("needs a network with a transformer, in eval mode")
    h = encoder_maps(model, x)[-1].transpose(1, 2) + model.pos
    weights = []
    for layer in model.transformer.layers:
        z = layer.norm1(h)
        a, w = layer.self_attn(z, z, z, need_weights=True, average_attn_weights=True)
        h = h + a
        h = h + layer.linear2(layer.activation(layer.linear1(layer.norm2(h))))
        weights.append(w)
    return torch.stack(weights, 1), h


def far_share(weights: np.ndarray, centre: np.ndarray, length: int, per_hour: float, hours: float) -> tuple[np.ndarray, np.ndarray]:
    """weights [B, layers, tokens, tokens]; centre [B]: index of the dip in the window. Returns the share of the dip token's attention on
    tokens whose middle is more than `hours` from the dip, [B, layers], and the share an even spread would give, [B]."""
    n = weights.shape[-1]
    size = length / n
    mid = (np.arange(n) + 0.5) * size
    far = np.abs(mid[None] - centre[:, None]) > hours * per_hour
    row = weights[np.arange(len(centre)), :, np.minimum((centre // size).astype(int), n - 1)]
    return (row * far[:, None]).sum(-1), far.mean(-1)


def plot_steps(net: TransitUNet, x: np.ndarray, sigma: float, cfg, t0: float):
    """One window [2, length] at every step of the network. sigma: noise of one point; t0: middle of the dip as a share of the window.
    Returns the figure and the network's output."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    one = torch.from_numpy(x[None])
    with torch.no_grad():
        noise = torch.tensor([sigma], dtype=torch.float32)
        out = net(one, noise)   # AI-assisted (Claude), 21 Dec: a depth_in_noise head needs the noise level, else its size is NaN
        redraw = render(out["phys"], noise, x.shape[-1], cfg.cadence_days)[0].numpy()
    maps = [m[0].numpy() for m in encoder_maps(net, one)]
    weights, prob = attention(net, one)[0][0].numpy(), torch.sigmoid(out["seg"][0]).numpy()
    centre = round(t0 * (x.shape[-1] - 1))
    t = (np.arange(x.shape[-1]) - centre) * cfg.cadence_days
    span, flux = (t[0], t[-1]), np.where(x[1] > 0, x[0], np.nan)
    blues = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#9ec5f4", BLUE, "#0d366b"])
    fig, ax = plt.subplots(6, 1, figsize=(9.2, 11.6), dpi=150, gridspec_kw=dict(height_ratios=[1.5, 1.3, 1.3, 1.1, 1.1, 1.5]))
    ax[0].plot(t, flux, ".", ms=2.5, color=SOFT)
    ax[0].set_title("1. What goes in: 7 days of light, one point every 10 minutes, in units of the noise", loc="left")
    ax[0].set_ylabel("brightness")
    for a, m, name in ((ax[1], maps[0], "2. Encoder, first stage: 32 channels, still 1,024 points. Each row is one learned pattern detector"),
                       (ax[2], maps[-1], "3. Encoder, last stage: 128 channels, only 64 pieces of 2.7 hours")):
        z = np.abs(m - np.median(m, -1, keepdims=True))
        z = z / (z.max(-1, keepdims=True) + 1e-9)
        a.imshow(z, aspect="auto", cmap=blues, extent=(*span, len(z), 0), interpolation="nearest")
        a.set_title(name, loc="left")
        a.set_ylabel("channel")
    tok = min(int(centre // (x.shape[-1] / weights.shape[-1])), weights.shape[-1] - 1)
    ax[3].imshow(weights[:, tok] / weights[:, tok].max(-1, keepdims=True), aspect="auto", cmap=blues,
                 extent=(*span, len(weights) + 0.5, 0.5), interpolation="nearest")
    ax[3].set_yticks(range(1, len(weights) + 1))
    ax[3].set_title("4. Transformer: where the piece with the dip looks, in each of the 4 layers (dark = more)", loc="left")
    ax[3].set_ylabel("layer")
    ax[4].plot(t, prob, color=BLUE, lw=2)
    ax[4].set_ylim(-0.03, 1.03)
    ax[4].set_title("5. Decoder, what comes out: how sure the network is of a transit at each point", loc="left")
    ax[4].set_ylabel("score")
    near = np.abs(t) < 0.5
    ax[5].plot(t[near] * 24, flux[near], ".", ms=5, color=GREY, label="light curve")
    ax[5].plot(t[near] * 24, redraw[near], color=BLUE, lw=2, label="drawn by the physics head")
    ax[5].legend(frameon=False, fontsize=8.5, labelcolor=SOFT, loc="lower right")
    ax[5].set_title("6. Physics head, 24 hours around the dip: the dip it draws from its four numbers", loc="left")
    ax[5].set_ylabel("brightness")
    ax[5].set_xlabel("hours from the middle of the dip", color=SOFT)
    for a in ax[:5]:
        a.set_xlim(*span)
    ax[4].set_xlabel("days from the middle of the dip", color=SOFT)
    for a in ax:
        a.title.set_size(10)
        a.title.set_color(INK)
        a.yaxis.label.set_color(SOFT)
        a.tick_params(colors=SOFT, labelsize=8, length=0)
        for s in a.spines.values():
            s.set_visible(False)
    for a in (ax[0], ax[4], ax[5]):
        a.grid(axis="y", color="#e6e6e6", lw=0.8)
    fig.tight_layout()
    return fig, out
