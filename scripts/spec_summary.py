"""Pooled summary across cells for the spec-main arms and any multi-reference tags.

    python scripts/spec_summary.py k4r k6r_p128
Diversity is reported as a ratio to the prompt-only arm of the same cell. Cells missing an arm
are skipped for that arm, and the cell count is printed so partial runs are not mistaken for full.
"""
import glob, json, os, sys
import numpy as np

OUT = r"C:/Users/atakan/Documents/School/CS485/DiffusionCount/runs/specmain"
tags = sys.argv[1:]
by = {}
for d in sorted(glob.glob(f"{OUT}/*_*/")):
    if not os.path.exists(f"{d}/eval.json"): continue
    rows = json.load(open(f"{d}/eval.json"))
    for t in tags:
        f = f"{d}/eval_multi_{t}.json"
        if os.path.exists(f): rows += [dict(r, arm=f"sel_{t}" if r["arm"].startswith("sel") else r["arm"]) for r in json.load(open(f))]
    by[os.path.basename(d.rstrip("/\\"))] = rows
arms = list(dict.fromkeys(r["arm"] for rr in by.values() for r in rr))
print(f"{'arm':>14} {'cells':>5} {'MAE':>6} {'MAEcol':>6} {'exact':>6} {'±1':>5} {'div/prompt':>10}")
for a in arms:
    cells = [c for c, rr in by.items() if any(r["arm"] == a for r in rr)]
    sel = [r for c in cells for r in by[c] if r["arm"] == a]
    dr = np.mean([next(r["div"] for r in by[c] if r["arm"] == a) / next(r["div"] for r in by[c] if r["arm"] == "prompt") for c in cells])
    print(f"{a:>14} {len(cells):5d} {np.mean([abs(r['owl'] - r['target']) for r in sel]):6.2f} "
          f"{np.mean([abs(r['col'] - r['target']) for r in sel]):6.2f} {np.mean([r['owl'] == r['target'] for r in sel]):6.2f} "
          f"{np.mean([abs(r['owl'] - r['target']) <= 1 for r in sel]):5.2f} {dr:10.2f}")
