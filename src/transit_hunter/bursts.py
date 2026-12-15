# AI-assisted (Claude), 15 Dec 2026: do many stars dip at the same moment? Then it is the spacecraft, not planets.
"""Planets of different stars know nothing about each other, so their transits fall at unrelated times. Scattered light
(from the Earth or the Moon), pointing jitter and the minutes before a data gap hit many stars of a sector at once.

For each event: count the OTHER stars of the sector that also have an event (score >= MIN_SCORE, the weak ones too: they
show the effect best) at its mid-time, and compare with that sector's usual number, the median over the times at
which at least one star has an event. Events on known planets and eclipsing binaries are left out of the count.
Flag `many_stars_at_once`: at least `min_stars` others AND at least `ratio` times the usual number.

Cost for real planets: a planet transit that happens to fall in a burst is lost. A transit can come at any time, so
the cost is the share of events with random times that get flagged (injected planets), not zero.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

BURST_FLAG = "many_stars_at_once"
MIN_SCORE = 0.5


@dataclass
class BurstThresholds:
    """Claude's starting values (to be reviewed by Adir)."""
    ratio: float = 4.0      # this many times the sector's usual number of stars ...
    min_stars: int = 10     # ... and at least this many other stars


def _clean(ev: pd.DataFrame, min_score: float) -> pd.DataFrame:
    keep = ev["score"] >= min_score
    for c in ("known_toi", "is_eb"):
        if c in ev:
            keep &= ~ev[c].fillna(False).astype(bool)
    return ev[keep]


def burst_table(events: pd.DataFrame, all_events: pd.DataFrame, min_score: float = MIN_SCORE,
                step_d: float = 1 / 48) -> pd.DataFrame:
    """Per row of `events` (tic, sector, t_mid): sim_stars (other stars with an event at t_mid), sim_usual (the
    sector's median number) and sim_ratio. all_events: every event of the same search run (tic, sector, t_start,
    t_end, score); use the flipped run's own events for flipped events."""
    pool = _clean(all_events, min_score)
    out = pd.DataFrame(dict(sim_stars=0, sim_usual=np.nan, sim_ratio=np.nan), index=events.index)
    for sector, g in pool.groupby("sector"):
        rows = events.index[events["sector"] == sector]
        if not len(rows):
            continue
        a, b, tic = g["t_start"].to_numpy(), g["t_end"].to_numpy(), g["tic"].to_numpy()
        grid = np.arange(a.min(), b.max() + step_d, step_d)
        n = np.array([len(np.unique(tic[(a <= t) & (b >= t)])) for t in grid])
        usual = float(np.median(n[n > 0]))
        for i in rows:
            t = events.at[i, "t_mid"]
            others = tic[(a <= t) & (b >= t) & (tic != events.at[i, "tic"])]
            k = len(np.unique(others))
            out.loc[i] = [k, usual, k / usual]
    return out


def add_burst_flag(events: pd.DataFrame, all_events: pd.DataFrame, th: BurstThresholds = BurstThresholds()):
    """events + sim_* columns, `many_stars_at_once` appended to `flags`, and `passed` updated."""
    sim = burst_table(events, all_events)
    out = events.drop(columns=[c for c in sim if c in events]).join(sim)
    hit = (out["sim_stars"] >= th.min_stars) & (out["sim_ratio"] >= th.ratio)
    flags = out["flags"].fillna("") if "flags" in out else pd.Series("", index=out.index)
    out["flags"] = [f"{f};{BURST_FLAG}".strip(";") if h and BURST_FLAG not in f.split(";") else f
                    for f, h in zip(flags, hit)]
    if "passed" in out:
        out["passed"] = out["passed"].astype(bool) & ~hit
    return out
