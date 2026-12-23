"""Per-count mean |error| (YOLOv9, distinct images) on CoCoCount and D2D-style Small."""
import csv
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1])
BASE, OURS = "#8a8a8a", "#257de0"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75), sharey=True)
for ax, (bench, title) in zip(axes, [("cococount", "CoCoCount"), ("d2d_small", "D2D-style Small")]):
    for row, col, lab, mk in [("baseline", BASE, "prompt alone", "o"), ("sampler", OURS, "Method M", "s")]:
        d = {(r["prompt"], r["seed"]): (int(r["target"]), abs(int(r["counted"]) - int(r["target"])))
             for r in csv.DictReader(open(root / "data" / f"{bench}_{row}_yolo.csv", encoding="utf-8"))}
        ns = sorted({t for t, _ in d.values()})
        ax.plot(ns, [np.mean([e for t, e in d.values() if t == n]) for n in ns], color=col, lw=1.5, marker=mk, ms=3.5, label=lab)
    if bench == "cococount":
        g = json.loads((root / "data/distinct_stats.json").read_text())["rows"]["check16"]["mae_by_n"]
        ax.plot([int(k) for k in g], list(g.values()), color="#c2571a", lw=1.5, marker="^", ms=3.5,
                label="count check, $K$=16")
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("requested count $n$")
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_xticks(ns)
    ax.tick_params(length=2)
axes[0].set_ylabel("mean $|$error$|$ (YOLOv9)")
axes[0].legend(frameon=False, fontsize=6.5, loc="upper left")
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(root / "figures" / "per_count_error.pdf")
fig.savefig(root / "figures" / "per_count_error.png", dpi=200)
