# AI-assisted (Claude): picks the two light curves shown on the poster and runs the trained network on one of them. 23 Dec 2026.
"""Writes poster/example.json (no star names of our own sample in it).
  repeating  TOI-672, a published planet: many transits in one TESS sector
  single     a clean M dwarf of the TEST split with one artificial transit put in, cleaned by our pipeline, and the score of TransitUNet
             at every point (network of run 11 that never trained on this star)

Usage (only on Adir's PC, about 1 minute; needs the light curves and the trained network):
    python poster/collect_example.py
"""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from transit_hunter.config import LC_DIR, PipelineConfig
from transit_hunter.dataset import load_binned, split_by_star
from transit_hunter.inject import R_EARTH_PER_RSUN, A_RS_EARTH, TransitParams, inject, star_density, true_depth
from transit_hunter.model import build_model
from transit_hunter.preprocess import detrend, normalize
from transit_hunter.targets import clean_paths, load_targets

HERE = Path(__file__).parent
CFG = PipelineConfig()
WIN = round(CFG.detrend_window_days / CFG.cadence_days)
RUN = Path("results/kaggle/2026-12-15/outputs/unet_detloc_inv_s0/model.pt")
r = lambda a, n=3: [None if not np.isfinite(v) else round(float(v), n) for v in a]

t, f = load_binned(LC_DIR / "TIC151825527_S100_SPOC.npz", CFG)
out = {"note": "AI-assisted (Claude). Written by poster/collect_example.py.",
       "repeating": dict(name="TOI-672 b", days=r(t - t[0]), ppt=r(1e3 * detrend(f, WIN)))}

targets = load_targets()
paths = clean_paths(sorted(p for p in LC_DIR.glob("TIC*_SPOC.npz") if ".tmp" not in p.name), targets)
stars = targets.drop_duplicates("tic").set_index("tic")
best = None
for p in split_by_star(paths, seed=42)["test"]:
    tic = int(p.name[3:].split("_")[0])
    s = stars.loc[tic]
    if not (10.5 < s.tmag < 12.5) or not np.isfinite(star_density(s.mass, s.radius)):
        continue
    t, f = load_binned(p, CFG)
    rel = detrend(f, WIN)
    sig = normalize(rel)[1]
    z = rel / sig
    if np.isfinite(z).mean() < 0.86 or np.nanmin(z) < -4.5:
        continue
    slow = np.nanstd(pd.Series(z).rolling(18, min_periods=9).mean())      # quiet star: little noise on 3-hour scale
    if best is None or slow < best[0]:
        best = (slow, p, t, f, s, sig)
slow, p, t, f, s, sig = best
rho, period = star_density(s.mass, s.radius), 60.0
rp = 2.6 * R_EARTH_PER_RSUN / s.radius
ok = np.isfinite(f)
for frac in np.arange(0.62, 0.40, -0.01):                                  # a place without missing points for 12 hours around it
    c = int(frac * len(t))
    if ok[c - 72:c + 72].all():
        break
par = TransitParams(t0=float(t[c]), rp=float(rp), a_rs=float(A_RS_EARTH * period ** (2 / 3) * rho ** (1 / 3)), b=0.2, period=period, u1=0.3, u2=0.3)
f2, mask = inject(t, f, par, exp_time_days=CFG.cadence_days)
rel = detrend(f2, WIN)
lo = c - round(0.25 * CFG.window)
w = slice(lo, lo + CFG.window)
x, sigma = normalize(rel[w])
one = np.stack([x, np.isfinite(rel[w])]).astype(np.float32)
ck = torch.load(RUN, map_location="cpu")
net = build_model(ck["model"], **ck["model_kw"])
net.load_state_dict(ck["state_dict"])
with torch.no_grad():
    y = net.eval()(torch.from_numpy(one[None]))
snr = true_depth(t, par, CFG.cadence_days) / sigma * np.sqrt(mask[w].sum())
out["single"] = dict(days=r(t - t[0]), ppt=r(1e3 * rel), ppt_before=r(1e3 * detrend(f, WIN)), window=[lo, lo + CFG.window], transit=[int(np.flatnonzero(mask)[0]), int(np.flatnonzero(mask)[-1])],
                     score=r(torch.sigmoid(y["seg"][0]).numpy()), window_score=float(torch.sigmoid(y["window"][0])), snr=float(snr),
                     radius_earth=2.6, period_days=period, hours=24 * par.duration, depth_ppt=1e3 * true_depth(t, par, CFG.cadence_days))
(HERE / "example.json").write_text(json.dumps(out))
print({k: v for k, v in out["single"].items() if np.isscalar(v)}, "radius star", s.radius, "span", t[-1] - t[0])
