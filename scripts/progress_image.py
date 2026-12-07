# AI-assisted (Claude), 7 Dec: draw the project road map (docs/progress.yaml) as one image for the daily email.
"""Usage:  python scripts/progress_image.py [--date YYYY-MM-DD] [--stages docs/progress.yaml] [--out PATH]

Writes results/daily/<date>_progress.png: one box per stage, top to bottom, green = done, orange = happening
now ("you are here"), grey = still to do, with a legend. Run by the daily task at the end of each run.
"""
import argparse
import sys
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import yaml

ROOT = Path(__file__).resolve().parents[1]
BG = "#161616"
STYLE = {   # status -> (fill, edge, title colour, detail colour, title suffix)
    "done": ("#0b5345", "#1e9e7a", "#a8f0d4", "#6fd3b0", " — done"),
    "now": ("#6b3a0a", "#f0a030", "#ffd27a", "#f5b040", " — you are here"),
    "todo": ("#474743", "#8a8a85", "#e6e6e0", "#b5b5ae", ""),
}
LEGEND = (("done", "Done"), ("now", "Happening now"), ("todo", "Still to do"))


def load_stages(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    stages = data.get("stages") or []
    bad = [s.get("title") for s in stages if s.get("status") not in STYLE]
    if not stages or bad:
        raise ValueError(f"every stage needs status done/now/todo; bad: {bad}")
    if sum(s["status"] == "now" for s in stages) > 1:
        raise ValueError("at most one stage can be 'now'")
    return data


def draw(data: dict, out: Path, when: str) -> Path:
    stages = data["stages"]
    n = len(stages)
    box_h, gap, legend_h, head_h = 1.0, 0.45, 0.9, 0.9
    height = head_h + n * box_h + (n - 1) * gap + legend_h
    fig = plt.figure(figsize=(10, height * 1.05), dpi=110)
    ax = fig.add_axes([0, 0, 1, 1])
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, height)
    ax.axis("off")

    ax.text(5, height - 0.45, f"{data.get('title', 'Progress')}  ·  {when}", ha="center", va="center",
            color="#d0d0ca", fontsize=13)
    y = height - head_h
    for i, s in enumerate(stages):
        fill, edge, tcol, dcol, suffix = STYLE[s["status"]]
        top = y - i * (box_h + gap)
        ax.add_patch(FancyBboxPatch((0.3, top - box_h), 9.4, box_h, boxstyle="round,pad=0,rounding_size=0.12",
                                    facecolor=fill, edgecolor=edge, linewidth=2.2 if s["status"] == "now" else 1.2))
        ax.text(5, top - 0.36, f"{i + 1}. {s['title']}{suffix}", ha="center", va="center", color=tcol,
                fontsize=15, fontweight="bold")
        ax.text(5, top - 0.72, str(s.get("detail", "")), ha="center", va="center", color=dcol, fontsize=12)
        if i < n - 1:
            ax.annotate("", xy=(5, top - box_h - gap + 0.03), xytext=(5, top - box_h - 0.03),
                        arrowprops=dict(arrowstyle="->", color="#9a9a95", lw=1.5))
    for j, (key, label) in enumerate(LEGEND):
        x = 1.6 + j * 2.8
        fill, edge = STYLE[key][:2]
        ax.add_patch(FancyBboxPatch((x, 0.33), 0.28, 0.28, boxstyle="round,pad=0,rounding_size=0.05",
                                    facecolor=fill, edgecolor=edge, linewidth=1.2))
        ax.text(x + 0.45, 0.47, label, va="center", color="#d0d0ca", fontsize=12)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=date.today().isoformat())
    ap.add_argument("--stages", type=Path, default=ROOT / "docs" / "progress.yaml")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    out = a.out or ROOT / "results" / "daily" / f"{a.date}_progress.png"
    print(draw(load_stages(a.stages), out, a.date))
    return 0


if __name__ == "__main__":
    sys.exit(main())
