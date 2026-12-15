"""Diversity at a fixed target: 3 held-out seeds side by side, per arm.

    python scripts/diversity_figure.py red_cross 4,7 --multi k4r --out path.png
"""
import argparse, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = r"C:/Users/atakan/Documents/School/CS485/DiffusionCount/runs/specmain"
ap = argparse.ArgumentParser(); ap.add_argument("cell"); ap.add_argument("targets")
ap.add_argument("--multi", default="k4r"); ap.add_argument("--out", default=None); a = ap.parse_args()
d = f"{OUT}/{a.cell}"; ns = [int(x) for x in a.targets.split(",")]
th = dict(np.load(f"{d}/thumbs.npz")); th.update(np.load(f"{d}/thumbs_multi_{a.multi}.npz"))
rows = json.load(open(f"{d}/eval.json")) + json.load(open(f"{d}/eval_multi_{a.multi}.json"))
arms = [("prompt", "prompt only"), ("dphi85", "Δφ, one reference"), (f"{a.multi}_85", "Δφ, routed refs")]
fig, ax = plt.subplots(len(arms), 3 * len(ns), figsize=(2.0 * 3 * len(ns), 2.2 * len(arms)))
for i, (arm, label) in enumerate(arms):
    cnt = {(r["seed"], r["target"]): int(r["owl"]) for r in rows if r["arm"] == arm}
    div = next(r["div"] for r in rows if r["arm"] == arm)
    for k, n in enumerate(ns):
        for s in range(3):
            x = ax[i, 3 * k + s]; x.imshow(th[f"{arm}_s{s}"][n - 1]); x.set_xticks([]); x.set_yticks([])
            c = cnt[(s, n)]; x.set_xlabel(f"counted {c}", fontsize=8, color="black" if c == n else "red")
            if i == 0: x.set_title(f"ask {n}, seed {s}", fontsize=9)
    ax[i, 0].set_ylabel(f"{label}\ndiversity {div:.1f}", fontsize=9)
fig.suptitle(f"{a.cell.replace('_', '/')}: same request, three held-out seeds. Do the pictures differ?", fontsize=11)
plt.tight_layout(); out = a.out or f"{OUT}/diversity_{a.cell}.png"; plt.savefig(out, dpi=80); print("wrote", out)
