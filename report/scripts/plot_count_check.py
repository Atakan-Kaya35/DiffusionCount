"""Budget figure (exact accuracy and error against time) from report/data/distinct_stats.json and the run records."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
rows = json.loads((root / "data/distinct_stats.json").read_text())["rows"]
recs = [json.loads(x) for x in open(Path(sys.argv[1]) / "records.jsonl", encoding="utf-8")]
Ks = [1, 2, 4, 8, 16]
sec = [np.mean([r["cands"][:k][-1]["t"] for r in recs]) for k in Ks]
CHECK, M = "#c2571a", "#257de0"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75))
for ax, key, title in zip(axes, ("exact", "mae"), ("exact accuracy (%)", "mean |error|")):
    y = [rows[f"check{k}"][key] for k in Ks]
    ci = np.array([rows[f"check{k}"][key + "_ci"] for k in Ks]).T
    ax.fill_between(sec, *ci, color=CHECK, alpha=0.15, lw=0)
    ax.plot(sec, y, color=CHECK, lw=1.5, marker="o", ms=3.5)
    for k, a, b in zip(Ks, sec, y):
        ax.annotate(f"$K$={k}" if k == 1 else str(k), (a, b), xytext=(3, -9 if key == "exact" else 5),
                    textcoords="offset points", fontsize=6.5, color=CHECK)
    ax.plot(0.11, rows["method_m"][key], color=M, marker="s", ms=4.5, ls="", label="Method M")
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("seconds per image")
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_xlim(0, 3.5)
    ax.tick_params(length=2)
axes[0].set_ylim(25, 75)
axes[0].legend(frameon=False, fontsize=6.5, loc="lower right", handletextpad=0.2)
axes[1].set_ylim(0, 2.4)
fig.tight_layout(pad=0.3, w_pad=0.8)
fig.savefig(root / "figures/budget.pdf")
fig.savefig(root / "figures/budget.png", dpi=200)
print([round(x, 2) for x in sec])
