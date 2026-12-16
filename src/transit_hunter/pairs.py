# AI-assisted (Claude), 16 Dec 2026: two weaker dips that match each other.
"""A planet that crossed its star twice leaves two dips of the same depth and length. Each may be too weak for the score cut, but two that
match are rarer than one. This module finds such pairs, also when the two dips come from different searches (sectors 89-98 and
99-108). Noise makes matching pairs as well: the same search on flipped light curves says how many.

The limits were fixed before looking at the vetted result (docs/AUTO_DECISIONS.md, 16 Dec).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_SCORE, DEPTH_RATIO, DUR_FRAC, MIN_GAP_D, MAX_EVENTS = 0.7, 1.25, 0.2, 1.0, 4


def matching_pairs(events: pd.DataFrame, depth_ratio: float = DEPTH_RATIO, dur_frac: float = DUR_FRAC,
                   min_gap_d: float = MIN_GAP_D, max_events: int = MAX_EVENTS) -> pd.DataFrame:
    """Every pair of events of one star with depths within a factor depth_ratio, durations within dur_frac (of the longer one)
    and mid-times more than min_gap_d apart. A star with more than max_events events is variable or a short-period
    system, not a rare transit, and is skipped. Columns: tic, a, b (index labels of events, a earlier), gap_d, min_score."""
    rows = []
    for tic, g in events[events["depth"] > 0].groupby("tic"):
        if not 2 <= len(g) <= max_events:
            continue
        g = g.sort_values("t_mid")
        d, w, t, s = (g[c].to_numpy(float) for c in ("depth", "duration_h", "t_mid", "score"))
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                if (t[j] - t[i] > min_gap_d and max(d[i], d[j]) <= depth_ratio * min(d[i], d[j])
                        and abs(w[i] - w[j]) <= dur_frac * max(w[i], w[j])):
                    rows.append(dict(tic=int(tic), a=g.index[i], b=g.index[j], gap_d=t[j] - t[i], min_score=min(s[i], s[j])))
    return pd.DataFrame(rows, columns=["tic", "a", "b", "gap_d", "min_score"])


def passing_pairs(pairs: pd.DataFrame, passed: pd.Series) -> pd.DataFrame:
    """The pairs whose two events both passed the checks (passed: True / False by event label)."""
    ok = passed.astype(bool)
    return pairs[[bool(ok.get(a, False) and ok.get(b, False)) for a, b in zip(pairs["a"], pairs["b"])]]


def star_counts(pairs: pd.DataFrame, cut: float) -> dict:
    """Stars with a pair; `new` = stars where no single dip of the pair reaches the score cut of the search (needs max_score)."""
    if pairs.empty:
        return dict(stars=0, new=0)
    best = pairs.groupby("tic")["max_score"].max()
    return dict(stars=int(best.size), new=int((best < cut).sum()))
