# AI-assisted (Claude): pictures and numbers for docs/MODEL_EXPLAINED.md: one window on its way through TransitUNet. 17 Dec 2026.
"""Takes unseen test windows (standard split) with artificial transits and the five finally trained networks (run 11).
Writes a figure of one clear dip at every step, the table of layers, and where the transformer looks from the place of the dip.
Attention is a description of the network, not a proof of what it uses; the proof is the shuffling test (script 41).

Usage (CPU, ~5 min):
    python scripts/46_look_inside.py --fig docs/img/look_inside.png --json results/look_inside_<date>.json
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from transit_hunter.look_inside import attention, encoder_maps, far_share, stages
from transit_hunter.metrics import FINDABLE_SNR

_spec = importlib.util.spec_from_file_location("context_use_script", Path(__file__).with_name("41_context_use.py"))
_ctx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ctx)
BLUE, INK, SOFT, GREY = "#2a78d6", "#0b0b0b", "#52514e", "#b9b8b2"


def choose(y, snr, par, valid, centre, per_hour) -> int:
    """The example: the first complete window with a medium-clear dip (signal-to-noise 10-14) of 3-6 hours near the middle, without
    missing points within 8 hours of it. The last rule was added after the first picture: there a gap hid half of the dip. An illustration,
    not a typical case."""
    half = int(8 * per_hour)
    whole = np.array([valid[i, max(0, c - half):c + half].all() for i, c in enumerate(centre)])
    ok = (whole & (y > 0.5) & (snr > 10) & (snr < 14) & (par[:, 1] > 3 / 24) & (par[:, 1] < 6 / 24)
          & (np.abs(par[:, 2] - 0.5) < 0.2) & (valid.mean(-1) > 0.97))
    return int(np.flatnonzero(ok)[0])


def figure(path, x, mask, maps, weights, prob, redraw, centre, per_hour):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    blues = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#9ec5f4", BLUE, "#0d366b"])
    t = (np.arange(x.shape[-1]) - centre) / per_hour / 24
    span = (t[0], t[-1])
    fig, ax = plt.subplots(6, 1, figsize=(9.2, 11.6), dpi=150, gridspec_kw=dict(height_ratios=[1.5, 1.3, 1.3, 1.1, 1.1, 1.5]))
    ax[0].plot(t, np.where(x[1] > 0, x[0], np.nan), ".", ms=2.5, color=SOFT)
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
    ax[5].plot(t[near] * 24, np.where(x[1] > 0, x[0], np.nan)[near], ".", ms=5, color=GREY, label="light curve")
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
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")


def main(argv=None):
    import torch

    from transit_hunter.config import PipelineConfig
    from transit_hunter.model import n_params, render
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", default="docs/img/look_inside.png")
    ap.add_argument("--json", required=True)
    a = ap.parse_args(argv)
    cfg = PipelineConfig()
    x, y, snr, mask, par, sigma, tic, centre, per_hour = _ctx.test_windows()
    i = choose(y, snr, par, x[:, 1], centre, per_hour)
    clear = np.flatnonzero((y > 0.5) & (snr >= FINDABLE_SNR))
    empty = np.flatnonzero(y < 0.5)[:len(clear)]
    far, res = {"clear dips": [], "empty windows": []}, {}
    for k, (_, net) in enumerate(_ctx.models("unet_inv")):
        for name, idx in (("clear dips", clear), ("empty windows", empty)):
            got = [far_share(attention(net, torch.from_numpy(x[c]))[0].numpy(), centre[c], x.shape[-1], per_hour, 12)
                   for c in np.array_split(idx, max(1, len(idx) // 128))]
            far[name].append(np.concatenate([g[0] for g in got]).mean(0))
            res[f"even spread, {name}"] = float(np.concatenate([g[1] for g in got]).mean())
        if k == 0:
            one = torch.from_numpy(x[i:i + 1])
            with torch.no_grad():
                out = net(one)
                redraw = render(out["phys"], torch.tensor(sigma[i:i + 1]), x.shape[-1], cfg.cadence_days)[0].numpy()
            res["stages"] = [(n, list(s), p) for n, s, p in stages(net, one)]
            res["parameters"] = n_params(net)
            res["example"] = dict(snr=float(snr[i]), hours=float(par[i, 1] * 24), hours_head=float(out["phys"]["dur"][0] * 24),
                                  depth_true=float(par[i, 3] ** 2), depth_head=float(out["phys"]["rp"][0] ** 2),
                                  t0_error_min=float((out["phys"]["t0"][0] - par[i, 2]) * (cfg.window - 1) * cfg.cadence_min),
                                  window_score=float(torch.sigmoid(out["window"][0])))
            figure(a.fig, x[i], mask[i], [m[0].numpy() for m in encoder_maps(net, one)], attention(net, one)[0][0].numpy(),
                   torch.sigmoid(out["seg"][0]).numpy(), redraw, centre[i], per_hour)
    for name, v in far.items():
        v = np.array(v)                                      # [networks, layers]
        res[f"attention farther than 12 h, {name}"] = dict(mean=v.mean(0).tolist(), low=v.min(0).tolist(), high=v.max(0).tolist())
    res["n"] = dict(clear=len(clear), empty=len(empty))
    Path(a.json).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
