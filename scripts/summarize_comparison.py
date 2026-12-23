"""Table of re-run baselines vs Method M on CoCoCount (YOLOv9 counts), from scripts/compare_methods.py outputs.

    python scripts/summarize_comparison.py runs/compare/bon runs/compare/d2d ...   # writes report/data/comparison.*

Accuracy and errors weight every one of the 200 benchmark items (as in the main table). Paired tests use distinct
(prompt, seed) images only, because CoCoCount repeats prompts and shared seeds make the repeats identical images.
Best-of-N folders expand into one row per N; the pick uses OWLv2 counts only, never YOLOv9.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "report/data"


def reference(name):
    rows = list(csv.DictReader(open(DATA / f"cococount_{name}_yolo.csv", encoding="utf-8")))
    return {(r["prompt"], int(r["seed"])): int(r["counted"]) for r in rows}


def items():
    rows = csv.DictReader(open(DATA / "cococount_baseline_yolo.csv", encoding="utf-8"))
    return [(r["prompt"], int(r["target"])) for r in rows if r["seed"] == "0"]


def variants(folder):
    """{row name: {(prompt, seed): (yolo count, seconds or None, generated images)}}"""
    folder = Path(folder)
    yolo = json.loads((folder / "yolo.json").read_text())
    recs = [json.loads(x) for x in open(folder / "records.jsonl", encoding="utf-8")]
    out = {}
    for r in recs:
        key = (r["prompt"], r["seed"])
        if "cands" not in r:
            out.setdefault(folder.name, {})[key] = (yolo[r["file"]], r.get("t"), r.get("iters", 1))
            continue
        for n in (1, 2, 4, 8, 16):
            c = r["cands"][:n]
            pick = min(c, key=lambda x: (abs(x["owl"] - r["target"]), x["k"]))
            out.setdefault(f"{folder.name} N={n}", {})[key] = (yolo[pick["file"]], c[-1]["t"], len(c))
    return out


def stats(counts, seeds, its):
    acc, err, high = [], [], []
    for s in seeds:
        d = np.array([counts[(p, s)] - t for p, t in its])
        t = np.array([t for _, t in its])
        acc.append(100 * np.mean(d == 0))
        err.append(d)
        high.append(np.abs(d[t >= 7]))
    d = np.concatenate(err)
    return {"exact": np.mean(acc), "std": np.std(acc), "mae": np.abs(d).mean(), "bias": d.mean(),
            "mae_hi": np.concatenate(high).mean()}


def paired(a, b, seeds, its):
    """b relative to a on distinct images: fixed, broken, p(exact), p(|error|)."""
    keys = [(p, t, s) for p, t in dict(its).items() for s in seeds]
    ea = np.array([abs(a[(p, s)] - t) for p, t, s in keys])
    eb = np.array([abs(b[(p, s)] - t) for p, t, s in keys])
    fixed, broken = int(((ea > 0) & (eb == 0)).sum()), int(((ea == 0) & (eb > 0)).sum())
    pe = binomtest(fixed, fixed + broken).pvalue if fixed + broken else 1.0
    pw = wilcoxon(ea, eb).pvalue if (ea != eb).any() else 1.0
    return {"n_unique": len(keys), "fixed": fixed, "broken": broken, "p_exact": pe, "p_err": pw}


def main(folders):
    its, base, meth = items(), reference("baseline"), reference("sampler")
    rows = []

    def add(name, counts, secs=None, gens=None):
        seeds = [s for s in range(4) if all((p, s) in counts for p, _ in its)]
        if not seeds:
            print(f"skip {name}: no complete seed yet")
            return
        row = {"row": name, "seeds": len(seeds), **stats(counts, seeds, its), "sec": secs, "images": gens,
               "vs_prompt": paired(base, counts, seeds, its), "vs_method_m": paired(meth, counts, seeds, its),
               "prompt_same_seeds": stats(base, seeds, its)["exact"],
               "method_m_same_seeds": stats(meth, seeds, its)["exact"]}
        rows.append(row)
        v = row["vs_method_m"]
        print(f"{name:22s} seeds {len(seeds)}  exact {row['exact']:5.1f} ±{row['std']:4.1f}  MAE {row['mae']:5.2f}  "
              f"bias {row['bias']:+5.2f}  MAE>=7 {row['mae_hi']:5.2f}  s/img {secs or float('nan'):6.2f}  "
              f"gens {gens or 1:6.2f} | vs M: {v['fixed']}/{v['broken']} p={v['p_exact']:.2g}, err p={v['p_err']:.2g}")

    add("prompt alone", base)
    add("Method M", meth)
    for f in folders:
        for name, d in variants(f).items():
            secs = [x[1] for x in d.values() if x[1] is not None]
            add(name, {k: x[0] for k, x in d.items()}, float(np.mean(secs)) if secs else None,
                float(np.mean([x[2] for x in d.values()])))
    (DATA / "comparison.json").write_text(json.dumps(rows, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1:])
