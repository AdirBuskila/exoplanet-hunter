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

from transit_hunter.look_inside import attention, far_share, plot_steps, stages
from transit_hunter.metrics import FINDABLE_SNR

_spec = importlib.util.spec_from_file_location("context_use_script", Path(__file__).with_name("41_context_use.py"))
_ctx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ctx)


def choose(y, snr, par, valid, centre, per_hour) -> int:
    """The example: the first complete window with a medium-clear dip (signal-to-noise 10-14) of 3-6 hours near the middle, without
    missing points within 8 hours of it. The last rule was added after the first picture: there a gap hid half of the dip. An illustration,
    not a typical case."""
    half = int(8 * per_hour)
    whole = np.array([valid[i, max(0, c - half):c + half].all() for i, c in enumerate(centre)])
    ok = (whole & (y > 0.5) & (snr > 10) & (snr < 14) & (par[:, 1] > 3 / 24) & (par[:, 1] < 6 / 24)
          & (np.abs(par[:, 2] - 0.5) < 0.2) & (valid.mean(-1) > 0.97))
    return int(np.flatnonzero(ok)[0])


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    import torch

    from transit_hunter.config import PipelineConfig
    from transit_hunter.model import n_params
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
            fig, out = plot_steps(net, x[i], float(sigma[i]), cfg, par[i, 2])
            Path(a.fig).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(a.fig, facecolor="white")
            res["stages"] = [(n, list(s), p) for n, s, p in stages(net, one)]
            res["parameters"] = n_params(net)
            res["example"] = dict(snr=float(snr[i]), hours=float(par[i, 1] * 24), hours_head=float(out["phys"]["dur"][0] * 24),
                                  depth_true=float(par[i, 3] ** 2), depth_head=float(out["phys"]["rp"][0] ** 2),
                                  t0_error_min=float((out["phys"]["t0"][0] - par[i, 2]) * (cfg.window - 1) * cfg.cadence_min),
                                  window_score=float(torch.sigmoid(out["window"][0])))
    for name, v in far.items():
        v = np.array(v)                                      # [networks, layers]
        res[f"attention farther than 12 h, {name}"] = dict(mean=v.mean(0).tolist(), low=v.min(0).tolist(), high=v.max(0).tolist())
    res["n"] = dict(clear=len(clear), empty=len(empty))
    Path(a.json).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
