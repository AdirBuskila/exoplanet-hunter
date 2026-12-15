# AI-assisted (Claude): compare groups of training runs (several seeds each) on the test split. Daily task, 15 Dec 2026.
"""Usage:
    python scripts/26_compare_runs.py --group "detloc=results/kaggle/2026-12-02/outputs/unet_detloc_s*"
                                      --group "no transformer=results/kaggle/<date>/outputs/unet_detloc_notrans_s*" ...

The first group is the reference. For every metric: the mean over seeds (lowest-highest), the difference from the
reference and Welch's t-test p-value (a two-sample test that allows different spreads). With ~5 seeds and several
metrics, read p between 0.01 and 0.05 as "maybe". Prints Markdown.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = {"findable R@1%": ("recall_at_1pct_fpr_findable",), "R@1% (all)": ("recall_at_1pct_fpr",),
           "findable AUC": ("roc_auc_findable",), "ECE": ("ece",), "Dice (findable)": ("dice_findable",),
           "Rp/Rs error": ("param_errors", "rp_rel_err_median"), "b error": ("param_errors", "b_abs_err_median"),
           "duration error": ("param_errors", "dur_rel_err_median"),
           "t0 error (h)": ("param_errors", "t0_abs_err_hours_median")}


def load_group(pattern: str) -> pd.DataFrame:
    """One row per finished run (folders with metrics.json), one column per metric of the test split."""
    rows = []
    for d in sorted(glob.glob(pattern)):
        f = Path(d) / "metrics.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text())
        row = dict(run=Path(d).name, n_params=m.get("n_params"), epochs=m.get("epochs_run"))
        for name, path in METRICS.items():
            v = m["test"]
            for k in path:
                v = v.get(k) if isinstance(v, dict) else None
            row[name] = np.nan if v is None else float(v)
        rows.append(row)
    return pd.DataFrame(rows)


def compare(groups: dict) -> pd.DataFrame:
    from scipy.stats import ttest_ind
    ref_name, ref = next(iter(groups.items()))
    out = []
    for name, g in groups.items():
        for m in METRICS:
            x, r = g[m].dropna().to_numpy(), ref[m].dropna().to_numpy()
            if not len(x):
                continue
            p = np.nan
            if name != ref_name and len(x) > 1 and len(r) > 1:
                p = float(ttest_ind(x, r, equal_var=False).pvalue)
            out.append(dict(group=name, metric=m, n=len(x), mean=x.mean(), lo=x.min(), hi=x.max(),
                            diff=x.mean() - r.mean() if len(r) else np.nan, p=p))
    return pd.DataFrame(out)


def markdown(table: pd.DataFrame) -> str:
    names = list(table["group"].unique())
    lines = ["| metric | " + " | ".join(f"{n} (n={int(table.loc[table['group'] == n, 'n'].max())})" for n in names) + " |",
             "|---" * (len(names) + 1) + "|"]
    for m in table["metric"].unique():
        cells = []
        for n in names:
            r = table[(table["group"] == n) & (table["metric"] == m)]
            if not len(r):
                cells.append("-")
                continue
            r = r.iloc[0]
            s = f"{r['mean']:.3f} ({r['lo']:.3f}-{r['hi']:.3f})"
            cells.append(s + (f", {r['diff']:+.3f}, p = {r['p']:.2g}" if np.isfinite(r["p"]) else ""))
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", required=True, help="name=glob of run folders; the first is the reference")
    a = ap.parse_args(argv)
    groups = {}
    for g in a.group:
        name, pattern = g.split("=", 1)
        groups[name] = load_group(pattern)
        if not len(groups[name]):
            raise SystemExit(f"no finished run matches {pattern}")
    print(markdown(compare(groups)))


if __name__ == "__main__":
    main()
