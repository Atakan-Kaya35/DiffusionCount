"""Per-count mean |error| (YOLOv9) for prompt alone vs Method M on CoCoCount and D2D-style Small."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

root = Path(sys.argv[1])
BASE, OURS = "#8a8a8a", "#257de0"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75), sharey=True)
for ax, (bench, title) in zip(axes, [("cococount", "CoCoCount"), ("d2d_small", "D2D-style Small")]):
    for row, col, lab, mk in [("baseline", BASE, "prompt alone", "o"), ("sampler", OURS, "Method M", "s")]:
        d = pd.read_csv(root / "data" / f"{bench}_{row}_yolo.csv")
        if bench == "cococount":  # 39 of the 200 CoCoCount prompts are repeats; count each prompt once
            d = d.drop_duplicates(["prompt", "seed"])
        g = (d.counted - d.target).abs().groupby(d.target).mean()
        ax.plot(g.index, g.values, color=col, lw=1.5, marker=mk, ms=3.5, label=lab)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("requested count $n$")
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_xticks(sorted(d.target.unique()))
    ax.tick_params(length=2)
axes[0].set_ylabel("mean $|$error$|$ (YOLOv9)")
axes[0].legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(root / "figures" / "per_count_error.pdf")
fig.savefig(root / "figures" / "per_count_error.png", dpi=200)
