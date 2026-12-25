"""Fig. 2: mean |error| (YOLOv9) per requested count, prompt alone vs Method M, on CoCoCount and D2D-style Small.

    python scripts/plot_per_count.py .        # the argument is the report folder

Bars: 95% bootstrap interval over prompts (all seeds of a prompt stay together).
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
BASE, OURS = "#6f6f6f", "#257de0"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .6, "pdf.fonttype": 42})
rng = np.random.default_rng(0)


def interval(g):
    p = g.groupby("prompt").e.agg(["sum", "count"]).to_numpy(float)
    s = p[rng.integers(0, len(p), (4000, len(p)))].sum(1)
    return np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])


fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.68), sharey=True)
for ax, (bench, title) in zip(axes, [("cococount", "CoCoCount"), ("d2d_small", "D2D-style Small")]):
    for row, col, lab, mk, dx in [("baseline", BASE, "Prompt alone", "o", -.09), ("sampler", OURS, "Method M", "s", .09)]:
        d = pd.read_csv(root / "data" / f"{bench}_{row}_yolo.csv")
        if bench == "cococount":  # 39 of the 200 CoCoCount prompts are repeats; count each prompt once
            d = d.drop_duplicates(["prompt", "seed"])
        d["e"] = (d.counted - d.target).abs()
        m = d.groupby("target").e.mean()
        lo, hi = np.array([interval(g) for _, g in d.groupby("target")]).T
        ax.errorbar(m.index + dx, m, yerr=[m - lo, hi - m], color=col, lw=1.3, elinewidth=.8, marker=mk, ms=3.6,
                    mec="white", mew=.5, label=lab)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("requested count $n$", labelpad=2)
    ax.grid(axis="y", color="#e5e5e5", lw=.6)
    ax.set_axisbelow(True)
    ax.set_xticks(sorted(d.target.unique()))
    ax.set_ylim(0, 6.9)
    ax.tick_params(length=2, width=.6, pad=2)
axes[0].set_ylabel("mean |error| (YOLOv9)", labelpad=3)
axes[0].legend(frameon=False, fontsize=8, loc="upper left", handlelength=1.6, borderaxespad=0)
fig.tight_layout(pad=.3, w_pad=.8)
fig.savefig(root / "figures" / "per_count_error.pdf")
