"""Figure + table for spec_main.py: per cell, one held-out seed, arms as rows, asked 1..10 as columns.

    python scripts/spec_main_figure.py [--seed 0] [--out path.png]
"""
import argparse, glob, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = r"C:/Users/atakan/Documents/School/CS485/DiffusionCount/runs/specmain"
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=f"{OUT}/specmain_grid.png")
ap.add_argument("--fig-cells", default="", help="comma list like red_cross,blue_star; default all")
ap.add_argument("--arms", default="", help="comma list of arms to draw; default all")
ap.add_argument("--multi", default="", help="comma list of spec_multi tags to load too"); args = ap.parse_args()
MT = [t for t in args.multi.split(",") if t]
T = list(range(1, 11))

cells = sorted(d for d in glob.glob(f"{OUT}/*/") if os.path.exists(f"{d}/eval.json"))
allrows = []
for d in cells:
    allrows += json.load(open(f"{d}/eval.json"))
arms = list(dict.fromkeys(r["arm"] for r in allrows))

def stats(sel):
    e = np.array([abs(r["owl"] - r["target"]) for r in sel]); ec = np.array([abs(r["col"] - r["target"]) for r in sel])
    return e.mean(), ec.mean(), np.mean([r["owl"] == r["target"] for r in sel]), np.mean([abs(r["owl"] - r["target"]) <= 1 for r in sel]), \
        np.mean([r["owl"] - r["target"] for r in sel]), sel[0].get("div", np.nan) if sel else np.nan

print(f"{'cell':>15} {'arm':>8} {'MAEowl':>7} {'MAEcol':>7} {'exact':>6} {'within1':>7} {'bias':>6} {'div':>6}")
for d in cells:
    name = os.path.basename(d.rstrip("/\\")).replace("_", "/")
    rr = json.load(open(f"{d}/eval.json"))
    for a in arms:
        sel = [r for r in rr if r["arm"] == a]
        if sel:
            m, mc, ex, w1, b, dv = stats(sel)
            print(f"{name:>15} {a:>8} {m:7.2f} {mc:7.2f} {ex:6.2f} {w1:7.2f} {b:+6.2f} {dv:6.1f}")
for a in arms:
    sel = [r for r in allrows if r["arm"] == a]
    m, mc, ex, w1, b, _ = stats(sel)
    dv = np.mean(list({(r["color"], r["shape"]): r["div"] for r in sel}.values()))
    print(f"{'POOLED':>15} {a:>8} {m:7.2f} {mc:7.2f} {ex:6.2f} {w1:7.2f} {b:+6.2f} {dv:6.1f}")
print("  constant-predictor bar over 1..10: MAE 2.50")

fc = [d for d in cells if not args.fig_cells or os.path.basename(d.rstrip("/\\")) in args.fig_cells.split(",")]
fa = args.arms.split(",") if args.arms else arms
nrow = len(fc) * len(fa)
fig, ax = plt.subplots(nrow, 10, figsize=(16, 1.75 * nrow))
ax = np.atleast_2d(ax)
for ci, d in enumerate(fc):
    name = os.path.basename(d.rstrip("/\\")).replace("_", "/")
    th = dict(np.load(f"{d}/thumbs.npz")); rr = json.load(open(f"{d}/eval.json"))
    for t in MT:
        th.update(np.load(f"{d}/thumbs_multi_{t}.npz")); rr += json.load(open(f"{d}/eval_multi_{t}.json"))
    for ai, a in enumerate(fa):
        i = ci * len(fa) + ai
        sel = [r for r in rr if r["arm"] == a]
        mae = np.mean([abs(r["owl"] - r["target"]) for r in sel])
        cnt = {r["target"]: r["owl"] for r in sel if r["seed"] == args.seed}
        for j, n in enumerate(T):
            ax[i, j].imshow(th[f"{a}_s{args.seed}"][j]); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            k = int(cnt[n]); ax[i, j].set_xlabel(f"counted {k}", fontsize=8, color="black" if k == n else "red")
            if i == 0: ax[i, j].set_title(f"ask {n}", fontsize=9)
        ax[i, 0].set_ylabel(f"{name}\n{a}\nMAE {mae:.2f}", fontsize=8, rotation=0, ha="right", va="center")
fig.suptitle(f"True count in the prompt, counts 1-10. Held-out seed {args.seed}. Red label = miss.", fontsize=11)
plt.tight_layout(); plt.savefig(args.out, dpi=80); print("wrote", args.out)
