# AI-assisted (Claude): follow one window through TransitUNet, step by step, for explaining the network. 17 Dec 2026.
"""Shapes after every stage, the attention weights of the transformer, and how much of the attention looks far away from the dip.
Nothing here is used for training or searching."""
import numpy as np
import torch

from .model import TransitUNet, n_params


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
